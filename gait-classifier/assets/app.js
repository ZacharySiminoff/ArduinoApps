const ui = new WebUI({ path: '/socket.io', transports: ['polling', 'websocket'], autoConnect: true });

const $ = id => document.getElementById(id);
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const LABELS = ['still', 'walk', 'run', 'bike'];
const pct = v => `${Math.round(v * 100)}%`;

// ---------- connection ----------

ui.on_connect(() => {
  $('conn').textContent = 'connected';
  $('conn').classList.remove('bad');
});
ui.on_disconnect(() => {
  $('conn').textContent = 'disconnected';
  $('conn').classList.add('bad');
});

ui.on_message('rate', d => {
  $('rate').textContent = d.imu_address === 0 ? '· IMU NOT FOUND, check wiring' : `· ${d.hz.toFixed(1)} Hz`;
});

// ---------- live prediction ----------

function renderVotes(el, votes) {
  el.innerHTML = LABELS.map(l => `
    <div class="vote">
      <span>${l}</span>
      <div class="track"><div class="fill" style="width:${pct(votes[l] || 0)};background:${css('--' + l)}"></div></div>
      <span>${pct(votes[l] || 0)}</span>
    </div>`).join('');
}

ui.on_message('prediction', p => {
  for (const m of ['model1', 'model2']) {
    $(`${m === 'model1' ? 'm1' : 'm2'}-label`).textContent = p[m].label;
    $(`${m === 'model1' ? 'm1' : 'm2'}-label`).style.color = css('--' + p[m].label);
    renderVotes($(`${m === 'model1' ? 'm1' : 'm2'}-votes`), p[m].votes);
  }
  $('m1-axis').textContent = p.axis;
  $('peak').textContent = p.peak.toFixed(2);
});

// ---------- live plots ----------

const PLOT_POINTS = 250; // 10 s at 25 Hz
const history = [];

ui.on_message('samples', batch => {
  history.push(...batch);
  if (history.length > PLOT_POINTS) history.splice(0, history.length - PLOT_POINTS);
});

function drawPlot(canvas, offset) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!history.length) return;

  let max = 0;
  for (const s of history) for (let i = 0; i < 3; i++) max = Math.max(max, Math.abs(s[offset + i]));
  max = Math.max(max * 1.1, offset === 0 ? 2 : 100);

  const y = v => h / 2 - (v / max) * (h / 2 - 4);
  ctx.strokeStyle = css('--line');
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  ctx.fillStyle = css('--muted');
  ctx.font = '11px system-ui';
  ctx.fillText(`±${max.toFixed(offset === 0 ? 1 : 0)}`, 4, 12);

  ['--x', '--y', '--z'].forEach((color, i) => {
    ctx.strokeStyle = css(color);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    history.forEach((s, j) => {
      const x = (j / (PLOT_POINTS - 1)) * w;
      j ? ctx.lineTo(x, y(s[offset + i])) : ctx.moveTo(x, y(s[offset + i]));
    });
    ctx.stroke();
  });
}

(function frame() {
  drawPlot($('acc'), 0);
  drawPlot($('gyro'), 3);
  requestAnimationFrame(frame);
})();

// ---------- recording ----------

$('record-buttons').innerHTML = LABELS.map(l => `
  <button data-label="${l}" style="background:${css('--' + l)}">
    Record ${l}<span class="count" id="count-${l}"></span>
  </button>`).join('');

$('record-buttons').addEventListener('click', e => {
  const btn = e.target.closest('button');
  if (!btn) return;
  ui.send_message('start_recording', {
    label: btn.dataset.label,
    seconds: Number($('seconds').value),
    countdown: Number($('countdown').value),
  });
});
$('cancel').onclick = () => ui.send_message('cancel_recording');

function renderRecording(rec) {
  const busy = rec.state !== 'idle';
  const gait = busy && rec.kind === 'gait';
  $('rec-status').classList.toggle('hidden', !gait);
  document.querySelectorAll('#record-buttons button, #record-steps, #start-walk, #start-step-test, #start-dist-test')
    .forEach(b => (b.disabled = busy));
  renderOverlay(rec);
  if (!gait) return;
  if (rec.state === 'countdown') {
    $('rec-text').textContent = `Get ready to ${rec.label}… starting in ${Math.ceil(rec.seconds_left)} s`;
    $('rec-bar').style.width = '0';
  } else if (rec.state === 'recording') {
    const left = Math.ceil(rec.seconds * (1 - rec.progress));
    $('rec-text').textContent = `Recording ${rec.label}: ${left} s left`;
    $('rec-bar').style.width = pct(rec.progress);
  }
}

// ---------- model accuracy ----------

function confusionTable(cm) {
  const head = `<tr><th>true ↓ / pred →</th>${LABELS.map(l => `<th>${l}</th>`).join('')}</tr>`;
  const rows = cm.map((row, i) => {
    const total = row.reduce((a, b) => a + b, 0) || 1;
    return `<tr><th>${LABELS[i]}</th>${row.map((v, j) => {
      const alpha = v / total;
      const color = i === j ? `rgba(42,157,143,${alpha})` : `rgba(229,56,59,${alpha})`;
      return `<td style="background:${color}">${v}</td>`;
    }).join('')}</tr>`;
  }).join('');
  return `<table class="cm">${head}${rows}</table>`;
}

function renderModel(m) {
  $('untrained').classList.toggle('hidden', m.trained);
  if (document.activeElement !== $('k')) $('k').value = m.k;
  $('axis').value = m.axis_setting;
  if (!m.trained) {
    $('accuracy').innerHTML = '<p class="hint">Not trained yet.</p>';
    return;
  }
  const axisAcc = Object.entries(m.model1.axis_accuracy).map(([a, v]) => `${a}: ${pct(v)}`).join(' · ');
  const peaks = Object.entries(m.peak_by_label)
    .map(([l, s]) => `${l}: ${s.min.toFixed(1)}–${s.max.toFixed(1)} g (median ${s.median.toFixed(1)})`).join('<br>');
  $('accuracy').innerHTML = `
    <div class="acc-grid">
      <div>
        <div class="model-name">Model 1 · peak ${m.axis} accel only</div>
        <div class="acc-value">${pct(m.model1.accuracy)}</div>
        <div class="small">per axis: ${axisAcc}</div>
        ${confusionTable(m.model1.confusion)}
        <div class="small" style="margin-top:6px">Peak |a<sub>${m.axis}</sub>| per window:<br>${peaks}</div>
      </div>
      <div>
        <div class="model-name">Model 2 · all IMU outputs</div>
        <div class="acc-value">${pct(m.model2.accuracy)}</div>
        <div class="small">34 features: mean / std / min / max of 6 channels, |a| and |ω| stats, dominant frequencies</div>
        ${confusionTable(m.model2.confusion)}
      </div>
    </div>`;
}

$('apply').onclick = () => ui.send_message('settings', { k: Number($('k').value), axis: $('axis').value });

// ---------- recordings list ----------

function renderRecordings(list) {
  for (const l of LABELS) {
    const recs = list.filter(r => r.label === l);
    const secs = recs.reduce((a, r) => a + r.seconds, 0);
    $(`count-${l}`).textContent = `${recs.length} rec · ${Math.round(secs)} s`;
  }
  if (!list.length) {
    $('recordings').innerHTML = '<p class="hint">No recordings yet.</p>';
    return;
  }
  $('recordings').innerHTML = `<table class="rec-list">${list.map(r => `
    <tr>
      <td><span class="tag" style="background:${css('--' + r.label)}">${r.label}</span></td>
      <td>${r.name}</td>
      <td>${r.seconds} s</td>
      <td><a href="api/download/${r.name}">csv</a><button class="secondary" data-name="${r.name}">delete</button></td>
    </tr>`).join('')}</table>`;
}

$('recordings').addEventListener('click', e => {
  const name = e.target.dataset.name;
  if (name && confirm(`Delete ${name}?`)) ui.send_message('delete_recording', { name });
});


// ---------- steps & distance ----------

const YD = 0.9144;
const TAPPED = ['steps', 'step_test'];
const OPEN_ENDED = ['steps', 'step_test', 'distance', 'distance_test'];
let overlayKind = null;
let overlayState = null;
let localTaps = 0;
const signed = (v, digits = 1) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(digits)}`;
const signedPct = v => `${signed(v * 100)}%`;
const when = name => {   // "steptest_20261104-153012.csv" -> "11/04 15:30"
  const m = name.match(/_\d{4}(\d{2})(\d{2})-(\d{2})(\d{2})/);
  return m ? `${m[1]}/${m[2]} ${m[3]}:${m[4]}` : name;
};
const metersText = m => `${m.toFixed(1)} m (${(m / YD).toFixed(1)} yd)`;

function renderOverlay(rec) {
  const open = rec.state !== 'idle' && OPEN_ENDED.includes(rec.kind);
  $('overlay').classList.toggle('hidden', !open);
  if (!open) { overlayKind = null; return; }
  if (rec.state === 'recording' && overlayState !== 'recording') localTaps = 0;
  overlayKind = rec.kind;
  overlayState = rec.state;
  const test = rec.kind.endsWith('_test');
  const pad = $('tap-pad');
  const mins = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
  pad.classList.toggle('stop', !TAPPED.includes(rec.kind));
  $('overlay-live').textContent = '';
  if (TAPPED.includes(rec.kind)) {
    $('overlay-stop').classList.remove('hidden');
    $('overlay-stop').textContent = test ? 'Finish test' : 'Stop & save';
    if (rec.state === 'countdown') {
      $('overlay-title').textContent = `Start walking in ${Math.ceil(rec.seconds_left)}…`;
      $('tap-count').textContent = '–';
      $('tap-hint').textContent = 'get ready';
    } else {
      $('overlay-title').textContent = `${test ? 'Step test' : 'Recording'} · ${mins(rec.elapsed)}`;
      $('tap-count').textContent = localTaps;
      $('tap-hint').textContent = 'tap every time the sensor foot lands';
      $('overlay-live').textContent = `you: ${localTaps * 2} steps` +
        (test && rec.model_steps != null ? ` · model: ${Math.round(rec.model_steps)} steps (≈1 s behind)` : '');
    }
  } else {
    $('overlay-stop').classList.add('hidden');
    $('overlay-title').textContent = `${test ? 'Distance test' : 'Walking'} ${metersText(rec.meters)} · ${mins(rec.elapsed)}`;
    $('tap-count').textContent = 'STOP';
    $('tap-hint').textContent = 'tap as you cross the finish line';
    if (test && rec.model_meters != null) $('overlay-live').textContent = `model so far: ${rec.model_meters.toFixed(1)} m`;
  }
}

// pointerdown fires the moment a finger touches the screen (click waits for release)
$('tap-pad').addEventListener('pointerdown', e => {
  e.preventDefault();
  if (TAPPED.includes(overlayKind) && overlayState === 'recording') {
    ui.send_message('step_tap');
    localTaps += 1;
    $('tap-count').textContent = localTaps;
    if (navigator.vibrate) navigator.vibrate(15);
  } else if (overlayKind === 'distance' || overlayKind === 'distance_test') {
    ui.send_message('stop_recording');
  }
});
$('overlay-stop').onclick = () => ui.send_message('stop_recording');
$('overlay-cancel').onclick = () => { if (confirm('Discard this recording?')) ui.send_message('cancel_recording'); };

$('record-steps').onclick = () => ui.send_message('start_step_recording', { test: false });
$('start-step-test').onclick = () => ui.send_message('start_step_recording', { test: true });
$('train-steps').onclick = () => ui.send_message('train_steps');
$('reset-steps').onclick = () => ui.send_message('reset_steps');
$('start-walk').onclick = () => {
  const value = Number($('walk-distance').value);
  const meters = $('walk-unit').value === 'yd' ? value * YD : value;
  ui.send_message('start_distance_walk', { meters, test: false });
};
$('start-dist-test').onclick = () => {
  const value = Number($('test-distance').value);
  const meters = $('test-unit').value === 'yd' ? value * YD : value;
  ui.send_message('start_distance_walk', { meters, test: true });
};

ui.on_message('steps', d => {
  $('step-total').textContent = Math.round(d.total);
  $('step-cadence').textContent = Math.round(d.cadence);
  if (d.calibrated) {
    $('step-distance').textContent = `${d.meters.toFixed(1)} m`;
    $('step-distance-yd').textContent = `${(d.meters / YD).toFixed(1)} yd · ${d.step_length.toFixed(2)} m per step now`;
  } else {
    $('step-distance').textContent = '–';
    $('step-distance-yd').textContent = 'do a measured walk to enable';
  }
});

function renderTraining(t) {
  const busy = t.state === 'training';
  $('train-status').classList.toggle('hidden', t.state === 'idle');
  $('train-steps').disabled = busy;
  if (busy) {
    $('train-text').textContent = `Training on the board… ${pct(t.progress || 0)}` +
      (t.loss != null ? ` · loss ${t.loss.toFixed(3)}` : '');
    $('train-bar').style.width = pct(t.progress || 0);
  } else if (t.state === 'error') {
    $('train-text').textContent = `Training failed: ${t.error}`;
    $('train-bar').style.width = '0';
  }
}
ui.on_message('step_training', renderTraining);

function renderSteps(st) {
  $('steps-unavailable').classList.toggle('hidden', st.available);
  $('record-steps').disabled ||= !st.available;
  renderTraining(st.training);

  const m = st.model;
  $('step-hint').textContent = m ? '' : 'Not trained yet: record some tapped walking, then press Train.';
  if (m) {
    const e = v => (v == null ? '–' : `${(v * 100).toFixed(1)}%`);
    const f = v => (v == null ? '–' : v.toFixed(1));
    $('step-model').innerHTML = `
      <div class="small" style="margin-top:10px">Tested on the held-out last 20% of each recording
        (${m.held_out_steps} tapped steps; trained on ${m.train_steps} steps in ${m.train_seconds} s):</div>
      <span class="metric"><b>${e(m.net_error)}</b><span class="small">neural net count error</span></span>
      <span class="metric"><b>${e(m.baseline_error)}</b><span class="small">peak-detector count error</span></span>
      <span class="metric"><b>${f(m.net_false_per_min)}</b><span class="small">net false steps/min (still + bike)</span></span>
      <span class="metric"><b>${f(m.baseline_false_per_min)}</b><span class="small">peak-detector false steps/min</span></span>`;
  } else {
    $('step-model').innerHTML = '';
  }

  const totalTaps = st.recordings.reduce((a, r) => a + r.taps, 0);
  const totalSecs = st.recordings.reduce((a, r) => a + r.seconds, 0);
  $('step-recordings').innerHTML = st.recordings.length ? `
    <div class="small" style="margin-top:10px">${st.recordings.length} tapped walks · ${totalTaps * 2} steps · ${(totalSecs / 60).toFixed(1)} min</div>
    <table class="tbl">${st.recordings.map(r => `
      <tr><td>${r.name}</td><td>${r.seconds} s</td><td>${r.taps} taps = ${r.taps * 2} steps</td>
      <td><a href="api/download/${r.name}">csv</a><button class="secondary" data-name="${r.name}">delete</button></td></tr>`).join('')}
    </table>` : '';

  const c = st.calibration;
  if (!c.calibrated) {
    $('calibration').innerHTML = st.walks.length && !m
      ? '<p class="hint">Train the step counter to use these walks.</p>' : '';
  } else if (c.fit === 'linear') {
    $('calibration').innerHTML = `<p class="small">Step length = ${c.a.toFixed(3)} + ${c.b.toFixed(3)} × cadence (steps/s):
      ${(c.a + c.b * 1.5).toFixed(2)} m at 90 steps/min, ${(c.a + c.b * 2).toFixed(2)} m at 120 steps/min.</p>`;
  } else {
    $('calibration').innerHTML = `<p class="small">Step length: <b>${c.a.toFixed(2)} m</b> (${(c.a / YD * 36).toFixed(1)} in).
      Add walks at a different pace to adjust for speed.</p>`;
  }
  $('walks').innerHTML = st.walks.length ? `
    <table class="tbl"><tr><th>distance</th><th>time</th><th>steps</th><th>step length</th><th>pace</th><th></th></tr>
    ${st.walks.map(w => `
      <tr><td>${w.meters.toFixed(1)} m</td><td>${w.seconds} s</td>
      <td>${w.steps == null ? '–' : Math.round(w.steps)}</td>
      <td>${w.step_length == null ? '–' : w.step_length.toFixed(2) + ' m'}</td>
      <td>${w.cadence == null ? '–' : Math.round(w.cadence * 60) + '/min'}</td>
      <td><button class="secondary" data-name="${w.name}">delete</button></td></tr>`).join('')}
    </table>` : '';

  $('start-step-test').disabled ||= !m;
  $('start-dist-test').disabled ||= !c.calibrated;
  renderTests(st.tests, m, c.calibrated);
}

// ---------- test runs ----------

function ciText(s, fmt) {
  if (!s.ci95) return 'do at least 2 runs for a confidence interval';
  return `95% confidence interval for the average: ${fmt(s.ci95[0])} to ${fmt(s.ci95[1])}`;
}

function renderTests(t, model, calibrated) {
  const s = t.steps_summary;
  let html = model ? '' : '<p class="hint">Train the step counter first.</p>';
  if (s) {
    const seg = s.segments;
    html += `<div class="summary">
      <span class="metric"><b>${signedPct(s.overall_pct)}</b><span class="small">overall error (${Math.round(s.predicted)} counted / ${s.true} tapped)</span></span>
      <span class="metric"><b>${s.pct.sd == null ? '–' : '±' + (s.pct.sd * 100).toFixed(1) + '%'}</b><span class="small">spread between runs (SD)</span></span>
      ${seg ? `<span class="metric"><b>±${(seg.sd ?? Math.abs(seg.mean)).toFixed(1)}</b><span class="small">steps per 10 s (SD)</span></span>` : ''}
      ${s.baseline_pct != null ? `<span class="metric"><b>${signedPct(s.baseline_pct)}</b><span class="small">peak detector on the same runs</span></span>` : ''}
      <p class="small">${s.runs} run${s.runs > 1 ? 's' : ''}. Average error per run ${signedPct(s.pct.mean)}; ${ciText(s.pct, signedPct)}.
        ${seg && seg.sd != null ? `In any 10-second stretch the count is off by ${signed(seg.mean)} steps on average, and 95% of stretches are within ±${(1.96 * seg.sd).toFixed(1)} steps.` : ''}
        Negative means the model missed steps; positive means it counted extra.</p>
    </div>`;
  }
  if (t.steps.length) {
    html += `<table class="tbl"><tr><th>test</th><th>time</th><th>tapped</th><th>model</th><th>error</th><th></th></tr>
      ${t.steps.map(r => `<tr><td>${when(r.name)}</td><td>${r.seconds} s</td><td>${r.true}</td>
        <td>${Math.round(r.predicted)}</td><td>${r.error_pct == null ? '–' : signedPct(r.error_pct)}</td>
        <td><a href="api/download/${r.name}">csv</a><button class="secondary" data-name="${r.name}">delete</button></td></tr>`).join('')}
    </table>`;
  }
  $('step-tests').innerHTML = html;

  const d = t.distance_summary;
  html = calibrated ? '' : '<p class="hint">Do a measured walk in step 2 first.</p>';
  if (d) {
    html += `<div class="summary">
      <span class="metric"><b>${(d.abs_pct * 100).toFixed(1)}%</b><span class="small">average size of error</span></span>
      <span class="metric"><b>${signedPct(d.pct.mean)}</b><span class="small">average error (bias)</span></span>
      <span class="metric"><b>${d.pct.sd == null ? '–' : '±' + (d.pct.sd * 100).toFixed(1) + '%'}</b><span class="small">spread between runs (SD)</span></span>
      <p class="small">${d.runs} run${d.runs > 1 ? 's' : ''}. ${ciText(d.pct, signedPct)}.
        In metres: average ${signed(d.meters.mean)} m, ${ciText(d.meters, v => signed(v) + ' m')}.</p>
    </div>`;
  }
  if (t.distance.length) {
    html += `<table class="tbl"><tr><th>actual</th><th>estimated</th><th>error</th><th>time</th><th></th></tr>
      ${t.distance.map(r => `<tr><td>${metersText(r.meters)}</td><td>${metersText(r.predicted)}</td>
        <td>${signed(r.error)} m (${signedPct(r.error_pct)})</td><td>${r.seconds} s</td>
        <td><button class="secondary" data-name="${r.name}">delete</button></td></tr>`).join('')}
    </table>`;
  }
  $('dist-tests').innerHTML = html;
}

ui.on_message('test_result', r => {
  if (r.kind === 'steps') {
    $('result-title').textContent = 'Step test result';
    $('result-error').textContent = r.error_pct == null ? '–' : signedPct(r.error_pct);
    $('result-body').innerHTML = `You tapped ${r.true / 2} × 2 = <b>${r.true}</b> steps<br>
      The model counted <b>${Math.round(r.predicted)}</b> (${signed(r.error)} steps)<br>` +
      (r.baseline != null ? `The peak detector counted ${r.baseline}<br>` : '') + `${r.seconds} s of walking`;
  } else {
    $('result-title').textContent = 'Distance test result';
    $('result-error').textContent = signedPct(r.error_pct);
    $('result-body').innerHTML = `Actual: <b>${metersText(r.meters)}</b><br>
      Estimated: <b>${metersText(r.predicted)}</b><br>
      Error: ${signed(r.error)} m · ${Math.round(r.steps)} steps in ${r.seconds} s`;
  }
  $('result').classList.remove('hidden');
});
$('result-done').onclick = () => $('result').classList.add('hidden');

for (const id of ['step-recordings', 'walks', 'step-tests', 'dist-tests']) {
  $(id).addEventListener('click', e => {
    const name = e.target.dataset.name;
    if (name && confirm(`Delete ${name}?`)) ui.send_message('delete_recording', { name });
  });
}

// ---------- status ----------

ui.on_message('status', s => {
  renderRecording(s.recording);
  renderSteps(s.steps);
  renderModel(s.model);
  renderRecordings(s.recordings);
});
