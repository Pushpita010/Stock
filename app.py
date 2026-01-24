from flask import Flask, jsonify
import pickle
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load models
lr_model = pickle.load(open("model/lr_model.pkl", "rb"))
lstm_model = load_model("model/lstm_model.h5")
scaler = pickle.load(open("model/scaler.pkl", "rb"))


@app.route("/predict")
def predict():
    # Example: return last LSTM prediction
    prediction = float(lstm_model.predict(np.random.rand(1, 60, 1))[0][0])
    return jsonify({"predicted_price": prediction})


if __name__ == "__main__":
    app.run(debug=True)
