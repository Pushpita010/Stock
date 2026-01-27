from flask import Flask, jsonify, render_template, request
import pickle
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import os

app = Flask(__name__)

class NumpyLSTM:
    def __init__(self, weights_path):
        # Load weights from numpy file
        weights = np.load(weights_path)

        # LSTM Layer 1 weights
        self.W1 = weights['lstm_1_kernel']
        self.U1 = weights['lstm_1_recurrent']
        self.b1 = weights['lstm_1_bias']

        # LSTM Layer 2 weights
        self.W2 = weights['lstm_2_kernel']
        self.U2 = weights['lstm_2_recurrent']
        self.b2 = weights['lstm_2_bias']

        # Dense layer weights
        self.Wd = weights['dense_kernel']
        self.bd = weights['dense_bias']

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    @staticmethod
    def tanh(x):
        return np.tanh(np.clip(x, -500, 500))

    def lstm_step(self, x, h_prev, c_prev, W, U, b):
        """Single LSTM step"""
        z = np.dot(x, W) + np.dot(h_prev, U) + b

        # Split into gates (i, f, c, o)
        i = self.sigmoid(z[:, :50])
        f = self.sigmoid(z[:, 50:100])
        c_tilde = self.tanh(z[:, 100:150])
        o = self.sigmoid(z[:, 150:200])

        c = f * c_prev + i * c_tilde
        h = o * self.tanh(c)

        return h, c

    def predict(self, X):
        batch_size = X.shape[0]
        time_steps = X.shape[1]
        predictions = []

        for batch_idx in range(batch_size):
            # LSTM layer 1
            h1 = np.zeros((1, 50))
            c1 = np.zeros((1, 50))

            for t in range(time_steps):
                x_t = X[batch_idx:batch_idx+1, t:t+1, :].reshape(1, -1)
                h1, c1 = self.lstm_step(x_t, h1, c1, self.W1, self.U1, self.b1)

            # LSTM layer 2
            h2 = np.zeros((1, 50))
            c2 = np.zeros((1, 50))
            h2, c2 = self.lstm_step(h1, h2, c2, self.W2, self.U2, self.b2)

            # Dense layer
            output = np.dot(h2, self.Wd) + self.bd
            predictions.append(output[0])

        return np.array(predictions)


# Global variables to store models and data
lr_model = None
lstm_model = None
scaler = None
data = None
prices = None
train_size = None


def load_models():
    """Load pre-trained models"""
    global lr_model, lstm_model, scaler

    # Check if models exist
    lr_path = "model/lr_model.pkl"
    # NumPy weights (no TensorFlow!)
    lstm_weights_path = "model/lstm_weights.npz"
    scaler_path = "model/scaler.pkl"

    if os.path.exists(lr_path):
        lr_model = pickle.load(open(lr_path, "rb"))

    if os.path.exists(lstm_weights_path):
        # Load LSTM using pure NumPy implementation
        lstm_model = NumpyLSTM(lstm_weights_path)

    if os.path.exists(scaler_path):
        scaler = pickle.load(open(scaler_path, "rb"))


def load_data(symbol="AAPL"):
    """Load and preprocess stock data"""
    global data, prices, train_size, scaler

    data = yf.download(symbol, start="2015-01-01",
                       end="2026-01-20", progress=False)

    # Fill missing values
    data = data.ffill().bfill()
    prices = data[['Close']]
    train_size = int(len(prices) * 0.8)

    return data, prices


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/data")
def get_data():
    if data is None:
        load_data()

    response_data = {
        "dates": data.index.strftime("%Y-%m-%d").tolist(),
        "prices": data['Close'].values.tolist(),
        "train_size": train_size
    }
    return jsonify(response_data)


@app.route("/api/predictions")
def get_predictions():
    global lr_model, lstm_model, scaler, prices, data

    # Get symbol from query parameter
    symbol = request.args.get("symbol", "AAPL")

    # Load data for the selected symbol
    load_data(symbol)
    if lr_model is None or lstm_model is None or scaler is None:
        load_models()

    if lr_model is None or lstm_model is None or scaler is None:
        return jsonify({"error": "Models not loaded. Please train the models first."}), 400

    # Prepare data
    test_start = train_size
    X_test = np.arange(test_start, len(prices)).reshape(-1, 1)
    y_test = prices.values[test_start:]

    # Linear Regression predictions
    lr_predictions = lr_model.predict(X_test)

    # Neural Network predictions (using LSTM via pickled predictor wrapper)
    time_steps = 60
    test_scaled = scaler.transform(prices.values[test_start-time_steps:])

    X_test_lstm = []
    for i in range(time_steps, len(test_scaled)):
        X_test_lstm.append(test_scaled[i-time_steps:i])
    X_test_lstm = np.array(X_test_lstm)

    # Reshape for LSTM (samples, time_steps, features)
    X_test_lstm_reshaped = X_test_lstm.reshape(
        (X_test_lstm.shape[0], X_test_lstm.shape[1], 1))
    lstm_predictions = lstm_model.predict(X_test_lstm_reshaped)
    lstm_predictions = scaler.inverse_transform(lstm_predictions)

    # Calculate metrics
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    lr_mse = mean_squared_error(y_test, lr_predictions)

    # Ensure LSTM predictions and test data have matching lengths
    min_len = min(len(y_test) - time_steps, len(lstm_predictions))
    y_test_lstm = y_test[time_steps:time_steps + min_len]
    lstm_pred_trimmed = lstm_predictions[:min_len]

    lstm_mse = mean_squared_error(y_test_lstm, lstm_pred_trimmed)

    lr_mae = mean_absolute_error(y_test, lr_predictions)
    lstm_mae = mean_absolute_error(y_test_lstm, lstm_pred_trimmed)

    response = {
        "dates": data.index[test_start:test_start+len(y_test)].strftime("%Y-%m-%d").tolist(),
        "actual": y_test.flatten().tolist(),
        "lr_predictions": lr_predictions.flatten().tolist(),
        "lstm_predictions": lstm_predictions.flatten().tolist(),
        "metrics": {
            "lr_mse": float(lr_mse),
            "lstm_mse": float(lstm_mse),
            "lr_mae": float(lr_mae),
            "lstm_mae": float(lstm_mae)
        }
    }

    return jsonify(response)


@app.route("/api/train")
def train_models():
    import subprocess
    import sys

    result = {
        "status": "Models training started",
        "message": "Please run the Stock.ipynb notebook to train and save models"
    }
    return jsonify(result)


if __name__ == "__main__":
    load_models()
    app.run(debug=True, port=5000)
