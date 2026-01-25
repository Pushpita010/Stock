let chart = null;

document.getElementById("loadDataBtn").addEventListener("click", async () => {
  const loadingDiv = document.getElementById("loading");
  const btn = document.getElementById("loadDataBtn");
  const symbolSelect = document.getElementById("symbolSelect");
  const symbol = symbolSelect.value;

  btn.disabled = true;
  loadingDiv.style.display = "block";

  try {
    // Load data and predictions with selected symbol
    const response = await fetch(`/api/predictions?symbol=${symbol}`);
    const data = await response.json();

    if (data.error) {
      alert(data.error);
      btn.disabled = false;
      loadingDiv.style.display = "none";
      return;
    }

    // Update metrics
    updateMetrics(data.metrics);

    // Create chart
    createChart(data);

    btn.textContent = "Refresh Predictions";
    loadingDiv.style.display = "none";
    btn.disabled = false;
  } catch (error) {
    console.error("Error loading data:", error);
    alert(
      "Error loading predictions. Make sure to run the Jupyter notebook first.",
    );
    btn.disabled = false;
    loadingDiv.style.display = "none";
  }
});

function updateMetrics(metrics) {
  document.getElementById("lr-mse").textContent = metrics.lr_mse.toFixed(4);
  document.getElementById("lr-mae").textContent = metrics.lr_mae.toFixed(4);
  document.getElementById("lstm-mse").textContent = metrics.lstm_mse.toFixed(4);
  document.getElementById("lstm-mae").textContent = metrics.lstm_mae.toFixed(4);
}

function createChart(data) {
  const ctx = document.getElementById("priceChart").getContext("2d");

  // Destroy existing chart if it exists
  if (chart) {
    chart.destroy();
  }

  chart = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.dates,
      datasets: [
        {
          label: "Actual Price",
          data: data.actual,
          borderColor: "#2E7D32",
          backgroundColor: "rgba(46, 125, 50, 0.1)",
          borderWidth: 2,
          tension: 0.4,
          fill: true,
          pointRadius: 1,
          pointHoverRadius: 4,
        },
        {
          label: "Linear Regression Prediction",
          data: data.lr_predictions,
          borderColor: "#1976D2",
          backgroundColor: "rgba(25, 118, 210, 0.1)",
          borderWidth: 2,
          tension: 0.4,
          fill: false,
          pointRadius: 1,
          pointHoverRadius: 4,
        },
        {
          label: "LSTM Prediction",
          data: data.lstm_predictions,
          borderColor: "#D32F2F",
          backgroundColor: "rgba(211, 47, 47, 0.1)",
          borderWidth: 2,
          tension: 0.4,
          fill: false,
          pointRadius: 1,
          pointHoverRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      plugins: {
        legend: {
          display: true,
          position: "top",
          labels: {
            boxWidth: 12,
            padding: 15,
            font: { size: 12, weight: "bold" },
          },
        },
        title: {
          display: true,
          text: "AAPL Stock Price: Actual vs Predicted Values (Test Set)",
          font: { size: 14, weight: "bold" },
        },
      },
      scales: {
        y: {
          title: {
            display: true,
            text: "Price (USD)",
          },
          beginAtZero: false,
        },
        x: {
          title: {
            display: true,
            text: "Date",
          },
          ticks: {
            maxTicksLimit: 20,
          },
        },
      },
    },
  });
}

// Load on page load
document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("loadDataBtn").textContent =
    "Load Data & Predictions";
});
