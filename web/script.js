// Chart.js configuration
Chart.defaults.color = '#9ca3af';
Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.1)';
Chart.defaults.font.family = "'Inter', system-ui, sans-serif";

let charts = {};
let updateInterval = null;
let connectionStatus = 'disconnected';

// Initialize charts
function initCharts() {
  // Waveform Comparison Chart - Input vs Output
  const waveCtx = document.getElementById('waveformChart').getContext('2d');
  charts.waveform = new Chart(waveCtx, {
    type: 'line',
    data: {
      labels: Array(200).fill(''),
      datasets: [
        {
          label: 'Input Waveform',
          data: Array(200).fill(0),
          borderColor: '#3b82f6',
          backgroundColor: 'rgba(59, 130, 246, 0.1)',
          borderWidth: 2,
          fill: false,
          tension: 0.4,
          pointRadius: 0
        },
        {
          label: 'Output Waveform',
          data: Array(200).fill(0),
          borderColor: '#22d3ee',
          backgroundColor: 'rgba(34, 211, 238, 0.1)',
          borderWidth: 2,
          fill: false,
          tension: 0.4,
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 0 },
      scales: {
        x: { display: false },
        y: {
          min: -1,
          max: 1,
          grid: { color: 'rgba(255, 255, 255, 0.05)' }
        }
      },
      plugins: {
        legend: {
          display: true,
          position: 'top',
          labels: { color: '#9ca3af', usePointStyle: true }
        }
      }
    }
  });

  // Spectrum Chart - All Processing Stages
  const specCtx = document.getElementById('spectrumChart').getContext('2d');
  charts.spectrum = new Chart(specCtx, {
    type: 'line',
    data: {
      labels: Array(128).fill(''),
      datasets: [
        {
          label: 'Input',
          data: Array(128).fill(0),
          borderColor: '#3b82f6',
          backgroundColor: 'rgba(59, 130, 246, 0.2)',
          borderWidth: 2,
          fill: true,
          tension: 0.4,
          pointRadius: 0
        },
        {
          label: 'After Noise Reduction',
          data: Array(128).fill(0),
          borderColor: '#10b981',
          backgroundColor: 'rgba(16, 185, 129, 0.2)',
          borderWidth: 2,
          fill: true,
          tension: 0.4,
          pointRadius: 0
        },
        {
          label: 'After AGC',
          data: Array(128).fill(0),
          borderColor: '#f59e0b',
          backgroundColor: 'rgba(245, 158, 11, 0.2)',
          borderWidth: 2,
          fill: true,
          tension: 0.4,
          pointRadius: 0
        },
        {
          label: 'Output (Final)',
          data: Array(128).fill(0),
          borderColor: '#22d3ee',
          backgroundColor: 'rgba(34, 211, 238, 0.2)',
          borderWidth: 2,
          fill: true,
          tension: 0.4,
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 0 },
      scales: {
        x: { display: false },
        y: {
          beginAtZero: true,
          grid: { color: 'rgba(255, 255, 255, 0.05)' }
        }
      },
      plugins: {
        legend: {
          display: true,
          position: 'top',
          labels: { color: '#9ca3af', usePointStyle: true }
        }
      }
    }
  });

  // RMS Chart - Processing Pipeline
  const rmsCtx = document.getElementById('rmsChart').getContext('2d');
  const rmsDataSize = 100;
  charts.rms = new Chart(rmsCtx, {
    type: 'line',
    data: {
      labels: Array(rmsDataSize).fill(''),
      datasets: [
        {
          label: 'Input RMS',
          data: Array(rmsDataSize).fill(0),
          borderColor: '#3b82f6',
          backgroundColor: 'rgba(59, 130, 246, 0.1)',
          borderWidth: 2,
          fill: true,
          tension: 0.4,
          pointRadius: 0
        },
        {
          label: 'After Noise Reduction',
          data: Array(rmsDataSize).fill(0),
          borderColor: '#10b981',
          backgroundColor: 'rgba(16, 185, 129, 0.1)',
          borderWidth: 2,
          fill: true,
          tension: 0.4,
          pointRadius: 0
        },
        {
          label: 'After AGC',
          data: Array(rmsDataSize).fill(0),
          borderColor: '#f59e0b',
          backgroundColor: 'rgba(245, 158, 11, 0.1)',
          borderWidth: 2,
          fill: true,
          tension: 0.4,
          pointRadius: 0
        },
        {
          label: 'Output RMS',
          data: Array(rmsDataSize).fill(0),
          borderColor: '#22d3ee',
          backgroundColor: 'rgba(34, 211, 238, 0.1)',
          borderWidth: 2,
          fill: true,
          tension: 0.4,
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 0 },
      scales: {
        x: { display: false },
        y: {
          beginAtZero: true,
          grid: { color: 'rgba(255, 255, 255, 0.05)' }
        }
      },
      plugins: {
        legend: {
          display: true,
          position: 'top',
          labels: { color: '#9ca3af', usePointStyle: true }
        }
      }
    }
  });

  // EQ Chart
  const eqCtx = document.getElementById('eqChart').getContext('2d');
  charts.eq = new Chart(eqCtx, {
    type: 'bar',
    data: {
      labels: ['Low', 'Mid-Low', 'Mid-High', 'High'],
      datasets: [{
        label: 'Gain (dB)',
        data: [0, 0, 0, 0],
        backgroundColor: [
          'rgba(34, 211, 238, 0.7)',
          'rgba(59, 130, 246, 0.7)',
          'rgba(139, 92, 246, 0.7)',
          'rgba(236, 72, 153, 0.7)'
        ],
        borderColor: [
          '#22d3ee',
          '#3b82f6',
          '#8b5cf6',
          '#ec4899'
        ],
        borderWidth: 2
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 200 },
      scales: {
        y: {
          grid: { color: 'rgba(255, 255, 255, 0.05)' },
          ticks: { callback: (v) => v + ' dB' }
        }
      },
      plugins: { legend: { display: false } }
    }
  });
}

// Update metrics display
function updateMetrics(data) {
  // Update metric cards
  document.getElementById('inputRms').textContent = data.input_rms.toFixed(3);
  document.getElementById('denoisedRms').textContent = (data.denoised_rms || 0).toFixed(3);
  document.getElementById('agcRms').textContent = (data.agc_rms || 0).toFixed(3);
  document.getElementById('outputRms').textContent = data.output_rms.toFixed(3);
  document.getElementById('agcGain').textContent = data.agc_gain.toFixed(2) + 'x';
  document.getElementById('speechProb').textContent = (data.speech_prob * 100).toFixed(1) + '%';

  // Update progress bars
  document.getElementById('inputRmsBar').style.width = Math.min(100, (data.input_rms / 0.1) * 100) + '%';
  document.getElementById('denoisedRmsBar').style.width = Math.min(100, ((data.denoised_rms || 0) / 0.1) * 100) + '%';
  document.getElementById('agcRmsBar').style.width = Math.min(100, ((data.agc_rms || 0) / 0.1) * 100) + '%';
  document.getElementById('outputRmsBar').style.width = Math.min(100, (data.output_rms / 0.1) * 100) + '%';
  document.getElementById('agcGainBar').style.width = Math.min(100, ((data.agc_gain - 0.5) / 2.5) * 100) + '%';
  document.getElementById('speechProbBar').style.width = (data.speech_prob * 100) + '%';

  // Update waveform chart - Input vs Output
  if (data.input_waveform && data.input_waveform.length > 0) {
    charts.waveform.data.datasets[0].data = data.input_waveform;
  }
  if (data.output_waveform && data.output_waveform.length > 0) {
    charts.waveform.data.datasets[1].data = data.output_waveform;
  }
  charts.waveform.update('none');

  // Update spectrum chart - All processing stages
  if (data.input_spectrum && data.input_spectrum.length > 0) {
    charts.spectrum.data.datasets[0].data = data.input_spectrum;
  }
  if (data.denoised_spectrum && data.denoised_spectrum.length > 0) {
    charts.spectrum.data.datasets[1].data = data.denoised_spectrum;
  }
  if (data.agc_spectrum && data.agc_spectrum.length > 0) {
    charts.spectrum.data.datasets[2].data = data.agc_spectrum;
  }
  if (data.output_spectrum && data.output_spectrum.length > 0) {
    charts.spectrum.data.datasets[3].data = data.output_spectrum;
  }
  charts.spectrum.update('none');

  // Update RMS history
  if (charts.rms) {
    charts.rms.data.datasets[0].data.shift();
    charts.rms.data.datasets[0].data.push(data.input_rms);
    charts.rms.data.datasets[1].data.shift();
    charts.rms.data.datasets[1].data.push(data.denoised_rms || 0);
    charts.rms.data.datasets[2].data.shift();
    charts.rms.data.datasets[2].data.push(data.agc_rms || 0);
    charts.rms.data.datasets[3].data.shift();
    charts.rms.data.datasets[3].data.push(data.output_rms);
    charts.rms.update('none');
  }

  // Update EQ chart
  if (data.eq_gains) {
    charts.eq.data.datasets[0].data = data.eq_gains;
    charts.eq.update();
  }
}

// Fetch metrics from API
async function fetchMetrics() {
  try {
    const response = await fetch('/api/metrics');
    if (!response.ok) throw new Error('Failed to fetch');
    const data = await response.json();
    updateMetrics(data);
    setConnectionStatus('connected');
  } catch (error) {
    setConnectionStatus('disconnected');
    console.error('Error fetching metrics:', error);
  }
}

function setConnectionStatus(status) {
  if (status === connectionStatus) return;
  connectionStatus = status;
  const badge = document.getElementById('connectionStatus');
  badge.className = 'status-badge ' + status;
  badge.textContent = status === 'connected' ? 'Connected' : 'Disconnected';
}

// Initialize
function init() {
  initCharts();
  updateInterval = setInterval(fetchMetrics, 50); // Update every 50ms
  fetchMetrics(); // Initial fetch
}

document.addEventListener('DOMContentLoaded', init);
