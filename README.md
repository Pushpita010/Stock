# Stock Price Prediction - Experiment 3

## Project Objective

Implement stock price prediction using Linear Regression and LSTM (Long Short-Term Memory) neural networks, comparing their accuracy and effectiveness for time-series forecasting.

## Project Overview

### Architecture

```
1. Data Collection (yfinance)
   ↓
2. Data Preprocessing (scaling, normalization, train/test split)
   ↓
3. Model Training:
   - Linear Regression (baseline)
   - LSTM Neural Network (deep learning)
   ↓
4. Model Evaluation (MSE, MAE metrics)
   ↓
5. Flask Backend API
   ↓
6. Interactive Web Frontend
```

## Features

### 1. Data Collection

- Historical stock data for AAPL (2015-2024)
- Retrieved using yfinance API
- Closing price analysis

### 2. Preprocessing

- **Missing Value Handling**: Forward fill and backward fill
- **Normalization**: MinMaxScaler (0-1 range)
- **Data Split**: 80% training, 20% testing
- **Temporal Sequences**: 60-day windows for LSTM

### 3. Models

#### Linear Regression

- Baseline prediction model
- Maps time index to stock price
- Fast inference, low computational cost
- Captures linear trends

#### LSTM Neural Network

- 2 LSTM layers with 50 units each
- Dense output layer
- Trained for 20 epochs with batch size 32
- Better captures non-linear patterns and temporal dependencies

### 4. Performance Metrics

- **MSE (Mean Squared Error)**: Average squared differences
- **MAE (Mean Absolute Error)**: Average absolute differences

### 5. Backend (Flask)

- `/api/data`: Historical stock data
- `/api/predictions`: Model predictions with metrics
- `/`: Web interface

### 6. Frontend

- Interactive chart using Chart.js
- Real-time metric display
- Responsive design
- Comparison visualization

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models

Open and run the Jupyter notebook:

```
model/Stock.ipynb
```

This will:

- Download AAPL stock data
- Preprocess and normalize data
- Train both models
- Save models and scaler to `model/` directory

**Files Generated:**

- `model/lr_model.pkl`: Linear Regression model
- `model/lstm_model.h5`: LSTM neural network
- `model/scaler.pkl`: MinMaxScaler for inverse transformation

## Usage

### 1. Train Models

```bash
# Run Jupyter notebook cells in sequence
jupyter notebook model/Stock.ipynb
```

### 2. Start Flask Server

```bash
python app.py
```

Server runs at: `http://localhost:5000`

### 3. Access Web Interface

- Open browser and navigate to `http://localhost:5000`
- Click "Load Data & Predictions" button
- View predictions and model comparison metrics

## Project Structure

```
Experiment - 3/
├── app.py                      # Flask application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── model/
│   ├── Stock.ipynb            # Jupyter notebook with full workflow
│   ├── lr_model.pkl           # Saved Linear Regression model
│   ├── lstm_model.h5          # Saved LSTM model
│   └── scaler.pkl             # Saved MinMaxScaler
├── templates/
│   └── index.html             # Web interface
└── static/
    ├── css/
    │   └── style.css          # Styling
    └── js/
        └── script.js          # Frontend logic
```

## Model Comparison

### Linear Regression

- **Pros**: Fast, interpretable, low memory
- **Cons**: Assumes linear relationship
- **Use Case**: Baseline comparison

### LSTM

- **Pros**: Captures temporal patterns, non-linear relationships
- **Cons**: Slower training, more parameters
- **Use Case**: Complex time-series data

## Key Steps in the Workflow

### Step 1: Data Collection & Preprocessing (`Stock.ipynb`)

```python
data = yf.download("AAPL", start="2015-01-01", end="2024-01-01")
data = data.fillna(method="ffill").fillna(method="bfill")
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train)
```

### Step 2: Linear Regression Training

```python
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_test)
```

### Step 3: LSTM Training

```python
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(60, 1)),
    LSTM(50),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X_train_lstm, y_train_lstm, epochs=20, batch_size=32)
```

### Step 4: Model Evaluation

```python
lr_mse = mean_squared_error(y_test, lr_predictions)
lstm_mse = mean_squared_error(y_test, lstm_predictions)
```

### Step 5: Web Deployment

Flask API serves predictions to frontend with Chart.js visualization

## Results Expected

### Typical Performance (AAPL 2015-2024)

- **Linear Regression MSE**: ~500-1000
- **LSTM MSE**: ~100-300
- LSTM generally outperforms for stock prices due to temporal patterns

### Visualizations

- Line chart comparing actual vs predicted prices
- Separate traces for Linear Regression and LSTM
- Performance metrics displayed side-by-side

## Troubleshooting

### Models Not Found

**Issue**: "Models not loaded" error
**Solution**: Run the Jupyter notebook first to train and save models

### Data Download Issues

**Issue**: yfinance download fails
**Solution**: Check internet connection, ensure yfinance is latest version

### Port Already in Use

**Issue**: "Address already in use" error
**Solution**: Change port in `app.py` or kill process using port 5000

## Future Enhancements

1. Add more stocks for comparison
2. Implement additional models (XGBoost, Prophet)
3. Add sliding window predictions
4. Real-time data updates
5. Model parameter tuning interface
6. Export predictions to CSV

## References

- [yfinance Documentation](https://github.com/ranaroussi/yfinance)
- [TensorFlow LSTM](https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM)
- [scikit-learn Linear Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)

## Author

AD Lab - Experiment 3 - Stock Price Prediction

## License

MIT License
