const ui = new WebUI({ path: '/socket.io', transports: ['polling', 'websocket'], autoConnect: true });
const $ = id => document.getElementById(id);

let status = null;          // last "status" message from the board
let held = null;            // finger count whose key/button is being held
let heldBeat = null;        // timer that keeps telling the board the key is still held
let lastSaved = 0;          // photo count of the current burst, to flash on each new photo
let lastEntry = null;       // live hold progress from the last "tick"
let heatOn = false;         // "Show what the AI sees" (Grad-CAM) is on
let heatLayer = 'coarse';   // coarse ("Smooth") / medium / fine ("Detailed")
let heatAvg = null;         // heatmap averaged over the last ~0.3 s, so it doesn't flicker
let heatTarget = null;      // explain this count, or null = the top guess
let heatTimer = null;       // keeps telling the board the heatmap is still wanted

// ---------- connection ----------
ui.on_connect(() => {
  $('conn').textContent = 'connected'; $('conn').className = 'pill ok';
  if (heatOn) sendHeat();      // after a reconnect / board restart
});
ui.on_disconnect(() => { $('conn').textContent = 'disconnected'; $('conn').className = 'pill bad'; });

// ---------- tabs ----------
document.querySelectorAll('.tab').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b === btn));
  document.querySelectorAll('.tab-page').forEach(p => p.classList.toggle('hidden', p.id !== 'tab-' + btn.dataset.tab));
}));

// ---------- static pieces ----------
const probRows = [];
for (let d = 0; d <= 5; d++) {
  const row = document.createElement('div');
  row.className = 'prob';
  row.innerHTML = `<span class="prob-label">${d}</span><span class="prob-bar"><span></span></span><span class="prob-val">–</span>`;
  row.title = 'Show why the network would say ' + d;
  row.addEventListener('click', () => {
    heatTarget = heatTarget === d ? null : d;   // tap again to go back to the top guess
    heatAvg = null;
    setHeat(true);
  });
  $('probs').appendChild(row);
  probRows.push(row);

  const b = document.createElement('button');
  b.className = 'label-btn';
  b.innerHTML = `${d}<small>hold</small>`;
  b.addEventListener('pointerdown', ev => { ev.preventDefault(); b.setPointerCapture(ev.pointerId); startHold(d); });
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    b.addEventListener(name, () => stopHold(d));
  }
  b.addEventListener('contextmenu', ev => ev.preventDefault());   // long-press menu on phones
  $('label-picker').appendChild(b);
}

// ---------- live frames + predictions (several per second) ----------
ui.on_message('tick', t => {
  if (t.jpg) $('video').src = 'data:image/jpeg;base64,' + t.jpg;

  const badge = $('cam-badge');
  if (t.probs) {
    const top = t.probs.indexOf(Math.max(...t.probs));
    probRows.forEach((row, d) => {
      const p = t.probs[d];
      row.querySelector('.prob-bar span').style.width = (p * 100).toFixed(0) + '%';
      row.querySelector('.prob-val').textContent = (p * 100).toFixed(0) + '%';
      row.classList.toggle('top', d === top);
    });
    badge.textContent = `${top} finger${top === 1 ? '' : 's'} · ${(t.probs[top] * 100).toFixed(0)}%`;
    badge.classList.remove('hidden');
  } else {
    badge.classList.add('hidden');
  }

  const cd = $('countdown');
  if (t.countdown != null) {
    cd.textContent = Math.ceil(t.countdown) || '';
    cd.classList.remove('hidden');
  } else {
    cd.classList.add('hidden');
  }

  drawHeat(t.cams && t.cams[`${heatLayer}:${heatTarget === null ? 'top' : heatTarget}`], t.probs);
  lastEntry = t.entry;
  renderCode();
});

// ---------- "Show what the AI sees" (Grad-CAM heatmap) ----------
// The board sends a tiny grid (e.g. 3x5) of 0-255 values. It is averaged over
// time, drawn into a canvas that small, and the browser smoothly stretches it
// over the video.
const HEAT_FLOOR = 0.4;     // weaker than 40% of the hottest spot: not shown at all
const HEAT_W = 64, HEAT_H = 48;   // grid is smoothly interpolated up to this before the browser stretches it
const HEAT_SMOOTH = 0.25;   // share of each new frame in the running average (~0.3 s)
const HEAT_STOPS = [[0, [20, 0, 90]], [0.35, [140, 0, 160]], [0.6, [235, 50, 40]], [0.8, [255, 165, 0]], [1, [255, 255, 140]]];
const HEAT_LUT = Array.from({ length: 256 }, (_, i) => {
  const v = Math.max(0, (i / 255 - HEAT_FLOOR) / (1 - HEAT_FLOOR));
  let k = 0;
  while (k < HEAT_STOPS.length - 2 && v > HEAT_STOPS[k + 1][0]) k++;
  const [v0, c0] = HEAT_STOPS[k], [v1, c1] = HEAT_STOPS[k + 1];
  const f = (v - v0) / (v1 - v0);
  const rgb = c0.map((c, j) => Math.round(c + (c1[j] - c) * f));
  return [...rgb, Math.round(255 * 0.75 * Math.sqrt(v))];
});

function drawHeat(cam, probs) {
  const canvas = $('heat');
  if (!heatOn || !cam) { canvas.classList.add('hidden'); heatAvg = null; return; }
  if (!heatAvg || heatAvg.length !== cam.v.length) heatAvg = Float32Array.from(cam.v);
  else cam.v.forEach((v, i) => { heatAvg[i] += HEAT_SMOOTH * (v - heatAvg[i]); });
  const top = Math.max(...heatAvg) || 1;

  // Bilinear interpolation from the tiny grid (values sit at cell centres) up to
  // HEAT_W x HEAT_H. Letting the browser stretch a 5x3 canvas directly leaves a dotty pattern.
  canvas.width = HEAT_W;
  canvas.height = HEAT_H;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(HEAT_W, HEAT_H);
  const at = (r, c) => heatAvg[Math.min(cam.h - 1, Math.max(0, r)) * cam.w + Math.min(cam.w - 1, Math.max(0, c))];
  for (let y = 0; y < HEAT_H; y++) {
    const gy = (y + 0.5) / HEAT_H * cam.h - 0.5, r0 = Math.floor(gy), fy = gy - r0;
    for (let x = 0; x < HEAT_W; x++) {
      const gx = (x + 0.5) / HEAT_W * cam.w - 0.5, c0 = Math.floor(gx), fx = gx - c0;
      const v = (at(r0, c0) * (1 - fx) + at(r0, c0 + 1) * fx) * (1 - fy) +
                (at(r0 + 1, c0) * (1 - fx) + at(r0 + 1, c0 + 1) * fx) * fy;
      img.data.set(HEAT_LUT[Math.round(v / top * 255)], (y * HEAT_W + x) * 4);
    }
  }
  ctx.putImageData(img, 0, 0);
  // the less sure the network is of the answer being explained, the fainter the glow
  const sure = probs ? probs[cam.target] : 1;
  canvas.style.opacity = Math.max(0.2, Math.min(1, sure * 1.1)).toFixed(2);
  canvas.classList.remove('hidden');
  $('heat-explains').textContent = `"${cam.target} finger${cam.target === 1 ? '' : 's'}"`;
  probRows.forEach((row, d) => row.classList.toggle('explained', d === cam.target));
}

function sendHeat() {
  ui.send_message('heatmap', { layer: heatLayer, target: heatTarget });
}

function setHeat(on) {
  heatOn = on;
  clearInterval(heatTimer);
  if (on) {
    sendHeat();
    heatTimer = setInterval(sendHeat, 2000);   // stops by itself on the board if this page closes
  } else {
    ui.send_message('heatmap', { off: true });
    $('heat').classList.add('hidden');
    probRows.forEach(row => row.classList.remove('explained'));
  }
  $('btn-heat').textContent = on ? '🔥 Hide what the AI sees' : '🔥 Show what the AI sees';
  $('btn-heat').classList.toggle('primary', on);
  $('heat-options').classList.toggle('hidden', !on);
  $('heat-info').classList.toggle('hidden', !on);
  $('heat-target').value = heatTarget === null ? '' : String(heatTarget);
  document.querySelectorAll('#heat-layer button').forEach(b => b.classList.toggle('on', b.dataset.layer === heatLayer));
}

$('btn-heat').addEventListener('click', () => setHeat(!heatOn));
document.querySelectorAll('#heat-layer button').forEach(b => b.addEventListener('click', () => {
  heatLayer = b.dataset.layer;
  heatAvg = null;              // different grid size: start the average over
  setHeat(true);
}));
$('heat-target').addEventListener('change', ev => {
  heatTarget = ev.target.value === '' ? null : Number(ev.target.value);
  heatAvg = null;
  setHeat(true);
});
if (new URLSearchParams(location.search).get('heatmap') === '1') setHeat(true);

// ---------- board state (on every change) ----------
ui.on_message('status', s => {
  status = s;
  renderLock();
  renderCode();
  renderCollect();
});

function renderLock() {
  const s = status;
  const badge = $('lock-badge');
  badge.textContent = s.locked ? '🔒 Locked' : '🔓 Unlocked';
  badge.className = 'lock-badge ' + (s.locked ? 'locked' : 'unlocked');
  $('warn-model').classList.toggle('hidden', s.has_model);
  $('warn-code').classList.toggle('hidden', !s.default_code);
  $('hold-s').textContent = s.settings.hold;
  $('conf-pct').textContent = Math.round(s.settings.min_confidence * 100);
  $('code-input').disabled = $('btn-code').disabled = s.locked;
  $('code-hint').textContent = s.locked ? 'Unlock the safe to change the code.' : '3 digits, each 0–5.';

  const ev = $('event');
  ev.textContent = s.event.text;
  ev.className = 'event ' + s.event.kind;

  const m = s.model_info;
  $('model-info').textContent = m
    ? `Model on the board: trained ${m.trained} on ${m.train_images} photos. ` +
      `Tested on ${m.val_images} photos from holds it hadn't seen, it got ${(m.val_accuracy * 100).toFixed(1)}% right.`
    : 'No model on the board yet.';
}

function renderCode() {
  if (!status) return;
  const e = status.entry;
  const box = $('code-boxes');
  box.innerHTML = '';
  for (let i = 0; i < e.length; i++) {
    const cell = document.createElement('div');
    cell.className = 'code-box';
    if (i < e.digits.length) {
      cell.textContent = e.digits[i];
      cell.classList.add('done');
    } else if (e.active && i === e.digits.length) {
      cell.classList.add('current');
      if (lastEntry && lastEntry.candidate != null) {
        cell.textContent = lastEntry.candidate;
        cell.style.setProperty('--fill', (lastEntry.progress * 100).toFixed(0) + '%');
      }
    }
    box.appendChild(cell);
  }

  let help;
  if (e.active) {
    help = `Show digit ${e.digits.length + 1} of ${e.length} and hold it steady.`;
    if (lastEntry && lastEntry.blocked != null) help += ` (To enter ${lastEntry.blocked} again, drop your hand first.)`;
    if (lastEntry) help += ` ${Math.ceil(lastEntry.time_left)} s left.`;
  } else if (status.locked) {
    help = 'Press the button to enter a code.';
  } else {
    help = 'Unlocked. Press the button to lock.';
  }
  $('entry-help').textContent = help;
}

function renderCollect() {
  if (!status) return;
  const c = status.collect;
  const shooting = c.state === 'holding' || c.state === 'capturing';

  document.querySelectorAll('.label-btn').forEach((b, d) => {
    b.classList.toggle('holding', c.state === 'holding' && Number(c.label) === d);
    b.disabled = c.state === 'countdown' || c.state === 'capturing';
  });
  $('btn-start').disabled = c.state !== 'idle';
  $('btn-cancel').classList.toggle('hidden', c.state !== 'countdown' && c.state !== 'capturing');
  $('collect-state').textContent =
    c.state === 'countdown' ? `Get ready to show ${c.label}…` :
    c.state === 'capturing' ? `Photo ${c.saved} of ${c.count} (showing ${c.label})` :
    c.state === 'holding' ? `Taking photos of ${c.label}: ${c.saved} so far` :
    'Hold a key 0–5 to take photos.';

  // red "recording" label on the video, and a flash for each new photo
  const rec = $('rec-badge');
  rec.classList.toggle('hidden', !shooting);
  rec.textContent = `● ${c.label} finger${c.label === '1' ? '' : 's'} · ${c.saved}`;
  if (shooting && c.saved > lastSaved) flash();
  lastSaved = shooting ? c.saved : 0;

  const counts = status.counts;
  const max = Math.max(1, ...Object.values(counts));
  $('counts').innerHTML = Object.entries(counts).map(([d, n]) =>
    `<div class="count"><span class="prob-label">${d}</span>` +
    `<span class="prob-bar"><span style="width:${(n / max * 100).toFixed(0)}%"></span></span>` +
    `<span class="prob-val">${n}</span></div>`).join('');

  const rows = $('burst-rows');
  rows.innerHTML = '';
  if (!status.bursts.length) {
    rows.innerHTML = '<tr><td class="hint">No photos yet.</td></tr>';
  }
  for (const b of status.bursts) {
    const tr = document.createElement('tr');
    const when = b.burst.replace(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})\d*$/, '$2/$3 $4:$5:$6');
    tr.innerHTML = `<td><b>${b.label}</b> fingers</td><td>${b.count} photo${b.count === 1 ? '' : 's'}</td><td class="hint">${when}</td><td></td>`;
    const del = document.createElement('button');
    del.textContent = 'Delete';
    del.className = 'small';
    del.addEventListener('click', () => {
      if (confirm(`Delete these ${b.count} photos of ${b.label} fingers?`)) ui.send_message('delete_burst', b);
    });
    tr.lastChild.appendChild(del);
    rows.appendChild(tr);
  }
}

function flash() {
  const f = $('flash');
  f.classList.remove('on');
  void f.offsetWidth;          // restart the animation
  f.classList.add('on');
}

// ---------- hold-to-capture (keys 0-5 and the on-screen buttons) ----------
function startHold(d) {
  if (held !== null) return;
  held = d;
  ui.send_message('capture_hold', { label: d });
  // keep saying "still held" so the board stops by itself if the release gets lost
  heldBeat = setInterval(() => ui.send_message('capture_hold', { label: d }), 300);
}

function stopHold(d) {
  if (held === null || (d !== undefined && d !== held)) return;
  clearInterval(heldBeat);
  held = null;
  ui.send_message('capture_stop');
}

window.addEventListener('blur', () => stopHold());
document.addEventListener('visibilitychange', () => { if (document.hidden) stopHold(); });

// ---------- keyboard ----------
const typing = el => el && (el.tagName === 'INPUT' || el.tagName === 'SELECT' || el.tagName === 'TEXTAREA');
const collectTabShown = () => !$('tab-collect').classList.contains('hidden');

document.addEventListener('keydown', ev => {
  if (typing(ev.target) || ev.metaKey || ev.ctrlKey || ev.altKey) return;
  if (ev.key === ' ') {
    ev.preventDefault();                       // no page scroll, no "clicking" a focused button
    if (!ev.repeat) ui.send_message('button');
  } else if (/^[0-5]$/.test(ev.key) && collectTabShown()) {
    ev.preventDefault();
    if (!ev.repeat) startHold(Number(ev.key));
  }
});
document.addEventListener('keyup', ev => {
  if (ev.key === ' ' && !typing(ev.target)) ev.preventDefault();
  if (/^[0-5]$/.test(ev.key)) stopHold(Number(ev.key));
});

// ---------- actions ----------
$('btn-press').addEventListener('click', () => ui.send_message('button'));

$('code-form').addEventListener('submit', ev => {
  ev.preventDefault();
  const code = $('code-input').value.trim();
  if (!/^[0-5]{3}$/.test(code)) { alert('The code must be 3 digits, each 0 to 5.'); return; }
  ui.send_message('set_code', { code });
  $('code-input').value = '';
});

$('btn-start').addEventListener('click', () => {
  ui.send_message('collect_start', { label: Number($('timed-label').value), count: Number($('burst-size').value) || 40 });
});
$('btn-cancel').addEventListener('click', () => ui.send_message('collect_cancel'));
