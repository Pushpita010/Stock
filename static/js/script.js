let chart = null;

// Theme Toggling
const themeToggle = document.getElementById("themeToggle");
const body = document.body;

themeToggle.addEventListener("click", () => {
  if (body.classList.contains("theme-light")) {
    body.classList.replace("theme-light", "theme-dark");
    localStorage.setItem("theme", "dark");
  } else {
    body.classList.replace("theme-dark", "theme-light");
    localStorage.setItem("theme", "light");
  }
  // Re-render chart if theme changes to update grid/text colors
  if (chart) {
    const data = chart.data.datasets;
    const labels = chart.data.labels;
    createChart({
      dates: labels,
      actual: data[0].data,
      lr_predictions: data[1].data,
      lstm_predictions: data[2].data,
    });
  }
});

// Load saved theme
const savedTheme = localStorage.getItem("theme");
if (savedTheme === "dark") {
  body.classList.replace("theme-light", "theme-dark");
}

document.getElementById("loadDataBtn").addEventListener("click", async () => {
  const loadingDiv = document.getElementById("loading");
  const btn = document.getElementById("loadDataBtn");
  const symbolSelect = document.getElementById("symbolSelect");
  const chartBadge = document.getElementById("chartBadge");
  const symbol = symbolSelect.value;

  btn.disabled = true;
  loadingDiv.style.display = "flex";

  try {
    const response = await fetch(`/api/predictions?symbol=${symbol}`);
    const data = await response.json();

    if (data.error) {
      alert(data.error);
      btn.disabled = false;
      loadingDiv.style.display = "none";
      return;
    }

    updateMetrics(data.metrics);
    chartBadge.textContent = symbol;
    createChart(data);

    btn.querySelector("span").textContent = "Refresh Forecast";
    loadingDiv.style.display = "none";
    btn.disabled = false;
  } catch (error) {
    console.error("Error loading data:", error);
    alert("System offline or models not found. Ensure backend is running.");
    btn.disabled = false;
    loadingDiv.style.display = "none";
  }
});

function updateMetrics(metrics) {
  const animateValue = (id, val) => {
    const el = document.getElementById(id);
    const start = 0;
    const duration = 1000;
    let startTime = null;

    const step = (timestamp) => {
      if (!startTime) startTime = timestamp;
      const progress = Math.min((timestamp - startTime) / duration, 1);
      el.textContent = (progress * val).toFixed(4);
      if (progress < 1) window.requestAnimationFrame(step);
    };
    window.requestAnimationFrame(step);
  };

  animateValue("lr-mse", metrics.lr_mse);
  animateValue("lr-mae", metrics.lr_mae);
  animateValue("lstm-mse", metrics.lstm_mse);
  animateValue("lstm-mae", metrics.lstm_mae);
}

function createChart(data) {
  const ctx = document.getElementById("priceChart").getContext("2d");
  const isDark = body.classList.contains("theme-dark");
  const textColor = isDark ? "#94a3b8" : "#64748b";
  const gridColor = isDark
    ? "rgba(255, 255, 255, 0.05)"
    : "rgba(0, 0, 0, 0.05)";

  if (chart) chart.destroy();

  chart = new Chart(ctx, {
    type: "line",
    data: {
      labels: data.dates,
      datasets: [
        {
          label: "Actual Market Price",
          data: data.actual,
          borderColor: "#10b981",
          backgroundColor: "rgba(16, 185, 129, 0.05)",
          borderWidth: 3,
          tension: 0.3,
          fill: true,
          pointRadius: 0,
          pointHoverRadius: 6,
        },
        {
          label: "Linear Regression",
          data: data.lr_predictions,
          borderColor: "#3b82f6",
          borderDash: [5, 5],
          borderWidth: 2,
          tension: 0,
          pointRadius: 0,
        },
        {
          label: "LSTM Prediction",
          data: data.lstm_predictions,
          borderColor: "#f43f5e",
          borderWidth: 3,
          tension: 0.4,
          pointRadius: 0,
          pointHoverRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { intersect: false, mode: "index" },
      plugins: {
        legend: {
          position: "top",
          align: "end",
          labels: {
            color: textColor,
            font: { family: "Inter", weight: "600" },
            usePointStyle: true,
          },
        },
        tooltip: {
          backgroundColor: isDark ? "#1e293b" : "#fff",
          titleColor: isDark ? "#f8fafc" : "#0f172a",
          bodyColor: isDark ? "#f8fafc" : "#0f172a",
          borderColor: isDark ? "#334155" : "#e2e8f0",
          borderWidth: 1,
          padding: 12,
          cornerRadius: 8,
          bodySpacing: 8,
          titleFont: { size: 14, weight: "bold" },
        },
      },
      scales: {
        y: {
          grid: { color: gridColor },
          ticks: { color: textColor, font: { family: "IBM Plex Mono" } },
        },
        x: {
          grid: { display: false },
          ticks: {
            color: textColor,
            maxTicksLimit: 12,
            font: { family: "IBM Plex Mono" },
          },
        },
      },
    },
  });
}
