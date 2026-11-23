const ui = new WebUI({ path: '/socket.io', transports: ['polling', 'websocket'], autoConnect: true });
const $ = id => document.getElementById(id);
const pct = v => (v == null ? '–' : `${Math.round(v * 100)}%`);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------- the six instructions ----------

const ARROW = '<path d="M12 3 4 11h5v10h6V11h5z"/>';
const CMD = {
  forward: { text: 'Forward', say: 'Go forward', svg: ARROW },
  left: { text: 'Turn left', say: 'Turn left', svg: `<g transform="rotate(-90 12 12)">${ARROW}</g>` },
  right: { text: 'Turn right', say: 'Turn right', svg: `<g transform="rotate(90 12 12)">${ARROW}</g>` },
  up: { text: 'Upstairs', say: 'Go up the stairs',
        svg: '<path d="M2 21h5v-4h4v-4h4V9h4V5h3v16H2z"/><path d="M3 12 9 6M5 6h4v4" fill="none" stroke="currentColor" stroke-width="2"/>' },
  down: { text: 'Downstairs', say: 'Go down the stairs',
          svg: '<path d="M22 21h-5v-4h-4v-4H9V9H5V5H2v16h20z"/><path d="M21 12 15 6M15 10V6h4" fill="none" stroke="currentColor" stroke-width="2"/>' },
  arrive: { text: 'Arrived', say: 'You have arrived', svg: '<path d="M5 22V3h2v1h12l-3 4.5 3 4.5H7v9z"/>' },
};
const icon = cmd => `<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">${CMD[cmd].svg}</svg>`;
const color = cmd => `var(--c-${cmd})`;

let status = null;
let live = null;
let ending = null;   // what the run screen was doing when it closed: 'saved' | null
const TURN_SHOW_MS = 3000;   // a turn stays on screen this long, then it goes back to what you're doing
let seen = 0;                // how many of the guide's instructions have been announced
let flash = null;            // { cmd, until }: a turn being shown
let names = { start: 'Burden', end: 'Nolop' };
let lastHeard = Date.now();  // last message from the board during a run

// While a run is open: send the phone's clock (so the board can place late taps at the
// right moment) and warn when the board has gone quiet (connection stalling).
setInterval(() => {
  if (!live) return;
  ui.send_message('route_clock', { t: Date.now() });
  const quiet = (Date.now() - lastHeard) / 1000;
  $('run-warn').classList.toggle('hidden', quiet < 3);
  $('run-warn').textContent = `No word from the board for ${Math.round(quiet)} s; the connection is stalling. Keep tapping: taps keep their time and are sorted out when you save.`;
}, 1000);

// ---------- speech ----------

function say(text) {
  if (!$('speak').checked || !('speechSynthesis' in window)) return;
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}
function buzz() { try { navigator.vibrate && navigator.vibrate(250); } catch (e) { /* not supported */ } }
function sayCmd(cmd) {
  say(cmd === 'arrive' ? `You have arrived at ${names.end}` : CMD[cmd].say);
}

// ---------- connection ----------

ui.on_connect(() => { $('conn').textContent = 'connected'; $('conn').classList.remove('bad'); });
ui.on_disconnect(() => { $('conn').textContent = 'disconnected'; $('conn').classList.add('bad'); });

// ---------- status ----------

ui.on_message('route_status', s => {
  const wasRunning = status && status.run;
  status = s;
  names = { start: s.start, end: s.end };
  document.querySelectorAll('.from').forEach(e => { e.textContent = s.start; });
  document.querySelectorAll('.to').forEach(e => { e.textContent = s.end; });

  const trained = !!s.policy;
  $('not-ready').classList.toggle('hidden', s.step_ready);
  $('untrained').classList.toggle('hidden', trained || !s.step_ready);
  $('start-guide').disabled = !s.step_ready || !trained;
  $('start-demo').disabled = !s.step_ready;
  $('start-dagger').disabled = !s.step_ready || !trained;
  $('route-chips').innerHTML = trained ? chips(s.policy.route) : '';

  renderTraining(s.training);
  renderReport(s.policy);
  renderRuns(s.runs, s.route);

  if (s.run) {
    lastHeard = Date.now();
    live = s.run;
    renderRun();
  } else if (wasRunning) {
    closeRun();
  }
});

ui.on_message('route_live', l => {
  lastHeard = Date.now();
  if (l && l.arrived && l.mode === 'guide') {
    closeRun();
    showDone('arrive', `You've arrived at ${names.end}`, '');
    sayCmd('arrive');
    buzz();
    return;
  }
  if (!l) return;
  live = l;
  renderRun();
});

ui.on_message('route_training', renderTraining);
$('report').addEventListener('click', e => {
  if (e.target.id === 'score') { e.target.disabled = true; ui.send_message('route_train', { score: true }); }
});

function chips(route) {
  return route.map(c => `<span class="chip" style="background:${color(c)}">${icon(c)}${CMD[c].text}</span>`)
    .join('<span class="sep">›</span>');
}

function renderTraining(t) {
  const busy = t && t.state === 'training';
  $('train-status').classList.toggle('hidden', !busy && !(t && t.state === 'error'));
  if (busy) {
    $('train-text').textContent = `${t.score ? 'Training and scoring' : 'Training'} the guide… ${Math.round((t.progress || 0) * 100)}%`;
    $('train-bar').style.width = pct(t.progress || 0);
  } else if (t && t.state === 'error') {
    $('train-text').innerHTML = `<span class="warn">Training failed: ${esc(t.error)}</span>`;
    $('train-bar').style.width = '0';
  }
}

function timing(offset) {
  if (offset == null) return '–';
  if (Math.abs(offset) < 0.5) return 'on time';
  return `${Math.abs(offset).toFixed(1)} steps ${offset > 0 ? 'late' : 'early'}`;
}

function renderReport(p) {
  if (!p) { $('report').textContent = 'Not trained yet.'; return; }
  let html = `<p>Trained on <b>${p.demo_runs}</b> expert walk${p.demo_runs === 1 ? '' : 's'}`
    + ` and <b>${p.dagger_runs}</b> DAgger run${p.dagger_runs === 1 ? '' : 's'} (${p.decisions} counted steps)`
    + ` in ${p.train_seconds} s. The route has ${p.route.length} instructions.</p>`;
  if (p.ignored_runs && p.ignored_runs.length) {
    html += `<p class="warn">${p.ignored_runs.length} walk${p.ignored_runs.length === 1 ? '' : 's'} left out: the instructions tapped don't match the route (see Walks).</p>`;
  }
  if (p.scoring) {
    html += '<p>Scoring it on held-out walks… (you can already use it).</p>';
    $('report').innerHTML = html;
    return;
  }
  if (!p.folds) {
    html += p.can_score
      ? '<p>Not scored since the last change. Scoring retrains it once per walk, so it takes a minute or two and keeps the board busy: don\'t do it during a walk.</p><button id="score" class="secondary">Score it on held-out walks</button>'
      : '<p>Record a second walk to see how well it guides on a walk it hasn\'t seen.</p>';
    $('report').innerHTML = html;
    return;
  }
  const b = p.bc, t = p.timetable;
  const row = (label, f) => `<div>${label}</div><div class="v">${f(b)}</div><div class="v">${f(t)}</div>`;
  html += `<p>Each walk is held out in turn: the guide is trained on the others, then guides through the held-out walk's steps on its own and is compared with what you tapped. "Step timetable" is a baseline that switches at the step counts of your median walk, with no learning.</p>
    <div class="cmp">
      <div class="h"></div><div class="h v">Guide (learned)</div><div class="h v">Step timetable</div>
      ${row('Instructions on time (±3 steps)', s => `${s.on_time}/${s.instructions}`)}
      ${row('Average timing', s => timing(s.mean_offset))}
      ${row('Average miss (either way)', s => (s.mean_abs_offset == null ? '–' : `${s.mean_abs_offset.toFixed(1)} steps`))}
      ${row('Way off (&gt;15 steps) or never given', s => `${s.way_off}`)}
    </div>`;
  $('report').innerHTML = html;
}

function renderRuns(runs, route) {
  if (!runs.length) { $('runs').textContent = 'None yet.'; return; }
  const rows = runs.slice().reverse().map(r => {
    const when = r.name.replace(/^\w+_(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2}).*/, '$2/$3 $4:$5');
    let extra = r.kind === 'dagger' && r.agreement != null ? `<br>guide agreed with you on ${pct(r.agreement)} of steps` : '';
    if (r.max_tap_delay > 2) extra += `<br>connection stalled: taps reached the board up to ${Math.round(r.max_tap_delay)} s late (placed back at the right time)`;
    const ignored = r.used ? '' : ' <span class="tag ignored">left out</span>';
    const seq = r.used ? '' : `<div class="seq">tapped: ${r.sequence.map(c => CMD[c].text).join(' › ')}</div>`;
    const base = r.name.replace(/\.csv$/, '');
    return `<tr>
      <td><span class="tag ${r.kind}">${r.kind === 'demo' ? 'expert' : 'DAgger'}</span>${ignored} ${when}
        <br>${r.steps} steps · ${Math.round(r.seconds)} s · ${r.sequence.length} instructions${extra}${seq}</td>
      <td><a href="/api/route/download/${base}.csv">csv</a><a href="/api/route/download/${base}.json">json</a>
        <button class="secondary" data-delete="${esc(r.name)}">Delete</button></td>
    </tr>`;
  });
  $('runs').innerHTML = (route ? `<p>Route your walks agree on:</p><div class="chips">${chips(route)}</div>` : '')
    + `<table class="tbl runs-tbl">${rows.join('')}</table>`;
}

$('runs').addEventListener('click', e => {
  const name = e.target.dataset && e.target.dataset.delete;
  if (name && confirm(`Delete ${name}? The guide will retrain without it.`)) {
    ui.send_message('route_delete', { name });
  }
});

// ---------- run screen ----------

const TITLES = { demo: 'Expert walk', dagger: 'DAgger run', guide: 'Guiding' };

const isTurn = cmd => cmd === 'left' || cmd === 'right';

function start(mode) {
  // a tap is needed before phones allow speech; also says something useful
  say(mode === 'guide' ? `Guiding you to ${names.end}` : '');
  ending = null;
  seen = 0;
  flash = null;
  lastHeard = Date.now();
  ui.send_message('route_start', { mode });
}
$('start-guide').onclick = () => start('guide');
$('start-demo').onclick = () => start('demo');
$('start-dagger').onclick = () => start('dagger');

function showTurn(cmd) {
  flash = { cmd, until: Date.now() + TURN_SHOW_MS };
  setTimeout(renderRun, TURN_SHOW_MS + 50);
}

for (const b of document.querySelectorAll('#pad button')) {
  const cmd = b.dataset.cmd;
  b.innerHTML = `${icon(cmd)}<span>${cmd === 'arrive' ? `At ${esc(names.end)}` : CMD[cmd].text}</span>`;
  b.style.background = color(cmd);
  b.addEventListener('click', () => {
    if (!live) return;
    if (cmd === 'arrive') {
      if (!live.started) return;
      if (!confirm(`Arrived at ${names.end}? This saves the walk.`)) return;
      ending = 'saved';
    }
    ui.send_message('route_tap', { cmd, t: Date.now() });
    buzz();
    // show it right away instead of waiting for the board to answer
    b.classList.add('flash');
    setTimeout(() => b.classList.remove('flash'), 300);
    live.started = true;
    if (isTurn(cmd)) {
      if (live.mode === 'demo') showTurn(cmd);
    } else if (cmd !== 'arrive') {
      live.expert_doing = cmd;
    }
    renderRun();
  });
}

$('run-cancel').onclick = () => {
  if (live && live.mode !== 'guide' && live.started && !confirm('Throw this walk away?')) return;
  ending = null;
  ui.send_message('route_cancel');
};
$('run-stop').onclick = () => ui.send_message('route_stop');

function renderRun() {
  if (!live) return;
  const run = $('run');
  const demo = live.mode === 'demo';
  const expertTaps = live.mode !== 'guide';
  run.classList.remove('hidden');
  run.classList.toggle('with-pad', expertTaps);
  $('pad').classList.toggle('hidden', !expertTaps);
  $('run-stop').classList.toggle('hidden', expertTaps);
  $('run-cancel').classList.toggle('hidden', !expertTaps);
  $('run-title').textContent = TITLES[live.mode];
  const mins = Math.floor(live.elapsed / 60), secs = Math.floor(live.elapsed % 60);
  $('run-stats').textContent = live.started ? `${live.steps} steps · ${mins}:${String(secs).padStart(2, '0')}` : '';

  for (const b of document.querySelectorAll('#pad button')) {
    b.classList.toggle('selected', b.dataset.cmd === live.expert_doing);
    if (b.dataset.cmd === 'arrive') b.disabled = !live.started;
  }

  const panel = $('panel');
  if (!live.started) {
    panel.style.background = 'var(--muted)';
    $('panel-label').textContent = `Stand at ${names.start}`;
    $('panel-icon').innerHTML = '';
    $('panel-text').textContent = 'Tap the first instruction as you set off';
    $('panel-sub').textContent = 'Then tap only when the instruction changes, not on every step.';
    return;
  }

  // the guide announces each new instruction once (an expert walk shows your own taps instead)
  if (!demo && live.g > seen) {
    seen = live.g;
    if (isTurn(live.last)) showTurn(live.last);
    sayCmd(live.last);
    buzz();
  }
  const last = demo ? live.expert_last : live.last;
  const doing = demo ? live.expert_doing : live.doing;
  let shown = last === 'arrive' ? 'arrive' : doing;
  if (flash && Date.now() < flash.until) shown = flash.cmd;

  panel.style.background = shown ? color(shown) : 'var(--muted)';
  $('panel-label').textContent = demo ? 'You are showing' : live.mode === 'dagger' ? 'Guide says' : '';
  $('panel-icon').innerHTML = shown ? icon(shown) : '';
  $('panel-text').textContent = shown ? (shown === 'arrive' ? `Arrived at ${names.end}` : CMD[shown].text) : '…';
  let sub = '';
  if (demo) sub = 'Tap only when it changes. Turns: one tap at the corner.';
  else if (live.mode === 'dagger' && live.e > live.g) sub = `You said "${CMD[live.expert_last].text.toLowerCase()}"; the guide hasn't yet`;
  else if (live.mode === 'dagger' && live.g > live.e) sub = 'The guide is ahead of you';
  else if (live.mode === 'guide' && live.next) sub = `Then: ${CMD[live.next].text.toLowerCase()}`;
  $('panel-sub').textContent = sub;
}

function closeRun() {
  $('run').classList.add('hidden');
  $('run-warn').classList.add('hidden');
  if (ending === 'saved') {
    showDone('arrive', `Arrived at ${names.end}`, 'Walk saved. The guide is retraining with it now (about 20 s).');
  }
  ending = null;
  live = null;
  seen = 0;
  flash = null;
}

function showDone(cmd, title, body) {
  $('done-icon').innerHTML = icon(cmd);
  $('done-title').textContent = title;
  $('done-body').textContent = body;
  $('done').classList.remove('hidden');
}
$('done-ok').onclick = () => $('done').classList.add('hidden');
