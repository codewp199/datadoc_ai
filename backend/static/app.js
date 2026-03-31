const form = document.getElementById('analyzeForm');
const emptyState = document.getElementById('emptyState');
const loadingState = document.getElementById('loadingState');
const results = document.getElementById('results');
const loadSampleBtn = document.getElementById('loadSampleBtn');

function setVisibility({ loading = false, showResults = false }) {
  emptyState.classList.toggle('hidden', loading || showResults);
  loadingState.classList.toggle('hidden', !loading);
  results.classList.toggle('hidden', !showResults);
}

loadSampleBtn.addEventListener('click', () => {
  alert('Use the bundled sample file from the downloaded project folder: data/sample_customer_churn.csv');
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();

  const formData = new FormData(form);
  const fileInput = document.getElementById('file');
  if (!fileInput.files.length) {
    alert('Please select a CSV file.');
    return;
  }

  setVisibility({ loading: true, showResults: false });

  try {
    const response = await fetch('/api/analyze', {
      method: 'POST',
      body: formData,
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || 'Analysis failed.');
    }

    renderResults(data);
    setVisibility({ loading: false, showResults: true });
  } catch (error) {
    setVisibility({ loading: false, showResults: false });
    alert(error.message || 'Something went wrong while analyzing the dataset.');
  }
});

function renderResults(data) {
  document.getElementById('healthScore').textContent = `${data.summary.dataset_health_score}/100`;
  document.getElementById('problemType').textContent = capitalize(data.summary.problem_type);
  document.getElementById('shapeText').textContent = `${data.profile.rows} × ${data.profile.columns}`;
  document.getElementById('executiveSummary').textContent = data.summary.executive_summary;

  renderFindings(data.findings || []);
  renderModels(data.recommended_models || []);
  renderProfile(data.profile || {});
  renderBenchmark(data.benchmark);
}

function renderFindings(findings) {
  const container = document.getElementById('findingsList');
  if (!findings.length) {
    container.innerHTML = `<div class="finding-card"><div class="finding-top"><strong>No major blockers found</strong><span class="badge low">Low</span></div><p>The dataset looks clean enough for an initial modeling cycle.</p></div>`;
    return;
  }

  container.innerHTML = findings.map(f => `
    <div class="finding-card">
      <div class="finding-top">
        <strong>${escapeHtml(f.title)}</strong>
        <span class="badge ${escapeHtml(f.severity)}">${escapeHtml(f.severity)}</span>
      </div>
      <p><strong>Why it matters:</strong> ${escapeHtml(f.summary)}</p>
      <p><strong>Evidence:</strong> ${escapeHtml(f.evidence)}</p>
      <p><strong>Fix:</strong> ${escapeHtml(f.recommendation)}</p>
    </div>
  `).join('');
}

function renderModels(models) {
  const container = document.getElementById('modelList');
  container.innerHTML = models.map(model => `
    <div class="model-card">
      <strong>${escapeHtml(model.model)}</strong>
      <p><strong>Why:</strong> ${escapeHtml(model.why)}</p>
      <p><strong>Best for:</strong> ${escapeHtml(model.best_for)}</p>
    </div>
  `).join('') || `<div class="model-card"><strong>No recommendation yet</strong><p>Provide a target column for smarter recommendations.</p></div>`;
}

function renderProfile(profile) {
  const container = document.getElementById('profileGrid');
  const items = [
    ['Rows', profile.rows],
    ['Columns', profile.columns],
    ['Features', profile.feature_count],
    ['Numeric features', profile.numeric_features],
    ['Categorical features', profile.categorical_features],
    ['Missing cells', profile.missing_cells],
    ['Duplicate rows', profile.duplicate_rows],
    ['Target', profile.target || 'Not provided'],
  ];

  container.innerHTML = items.map(([label, value]) => `
    <div class="profile-item">
      <span>${escapeHtml(String(label))}</span>
      <strong>${escapeHtml(String(value))}</strong>
    </div>
  `).join('');
}

function renderBenchmark(benchmark) {
  const scoreContainer = document.getElementById('benchmarkScores');
  const signalContainer = document.getElementById('featureSignals');

  if (!benchmark) {
    scoreContainer.innerHTML = `<div class="score-card"><strong>No benchmark run</strong><p>Provide a valid target column with enough labeled rows to run internal baselines.</p></div>`;
    signalContainer.innerHTML = `<div class="signal-card"><strong>No feature signals</strong><p>Feature importances are shown after benchmark training succeeds.</p></div>`;
    return;
  }

  scoreContainer.innerHTML = (benchmark.benchmark_scores || []).map(score => {
    const metrics = Object.entries(score)
      .filter(([key]) => key !== 'model')
      .map(([key, value]) => `<p><strong>${escapeHtml(key.toUpperCase())}:</strong> ${escapeHtml(String(value))}</p>`)
      .join('');
    return `<div class="score-card"><strong>${escapeHtml(score.model)}</strong>${metrics}</div>`;
  }).join('');

  signalContainer.innerHTML = (benchmark.top_feature_signals || []).map(signal => `
    <div class="signal-card">
      <strong>${escapeHtml(signal.feature)}</strong>
      <p>Permutation importance: ${escapeHtml(String(signal.importance))}</p>
    </div>
  `).join('') || `<div class="signal-card"><strong>No feature signals</strong><p>Feature signals were not available for this run.</p></div>`;
}

function capitalize(value) {
  if (!value) return '--';
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function escapeHtml(value) {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;');
}
