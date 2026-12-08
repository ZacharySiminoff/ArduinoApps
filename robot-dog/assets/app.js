const ui = new WebUI({ path: '/socket.io', transports: ['polling', 'websocket'], autoConnect: true });
const $ = id => document.getElementById(id);

let armed = false;
let active = null;     // {l, r} of the button / key being held, or null
let timer = null;

function speed() { return Number($('speed').value) / 100; }

function send() {
  if (!active) return;
  const s = speed();
  ui.send_message('drive', { left: active.l * s, right: active.r * s });
}

function start(l, r) {
  active = { l, r };
  send();
  clearInterval(timer);
  timer = setInterval(send, 100);
}

function release() {
  active = null;
  clearInterval(timer);
  timer = null;
  ui.send_message('drive', { left: 0, right: 0 });
}

function stopAll() {
  release();
  ui.send_message('stop', {});
}

// ---------- connection ----------
ui.on_connect(() => { $('conn').textContent = 'connected'; $('conn').className = 'pill ok'; });
ui.on_disconnect(() => { $('conn').textContent = 'disconnected'; $('conn').className = 'pill bad'; release(); });

ui.on_message('status', s => {
  armed = s.armed;
  $('armed').textContent = s.stopped ? 'STOPPED (re-arm)' : armed ? 'ARMED' : 'disarmed';
  $('armed').className = 'pill ' + (armed ? 'warn' : 'bad');
  $('arm').textContent = armed ? 'Disarm motors' : 'Arm motors';
  $('mcu').textContent = s.mcu_ok ? 'MCU ok' : 'MCU ?';
  $('mcu').className = 'pill ' + (s.mcu_ok ? 'ok' : '');
  $('error').textContent = s.error || '';
  $('imu-state').textContent = 'IMU ' + s.imu;
  $('imu-state').className = 'pill ' + (s.imu_ok ? 'ok' : (s.imu === 'calibrating' ? 'warn' : 'bad'));
  if (s.yaw_deg === null) {
    $('yaw').textContent = '–'; $('rate').textContent = '–'; $('turns').textContent = '–';
  } else {
    $('yaw').textContent = s.yaw_deg.toFixed(1);
    $('rate').textContent = s.yaw_rate_dps.toFixed(1);
    $('turns').textContent = (s.yaw_deg / 360).toFixed(2);
    $('needle').style.transform = `rotate(${-s.yaw_deg}deg)`;   // CCW on screen for + yaw
  }
  $('mode').textContent = s.mode;
  $('mode').className = 'pill ' + ({ executing: 'warn', planning: 'warn', idle: 'ok', stopped: 'bad' }[s.mode] || '');
  $('mqtt').textContent = s.mqtt.connected ? 'MQTT connected' : 'MQTT offline';
  $('mqtt').className = 'pill ' + (s.mqtt.connected ? 'ok' : 'bad');
  $('cmd-topic').textContent = s.mqtt.cmd_topic;
  $('llm').textContent = 'LLM ' + s.llm + (s.vision_paused ? ' · camera paused' : '');
  $('llm').className = 'pill ' + ({ ready: 'ok', warming: 'warn', starting: 'warn' }[s.llm] || 'bad');
  $('skill-info').textContent = describeStatus(s);
  $('skill-info').className = 'skill-info ' + (s.mode === 'executing' || s.mode === 'planning' ? 'running'
    : !s.last_result ? '' : s.last_result.result === 'succeeded' ? 'good' : 'bad');
  if (document.activeElement !== $('standoff')) {
    $('standoff').value = Math.round(s.standoff * 100);
    $('standoff-val').textContent = Math.round(s.standoff * 100) + '%';
  }
  $('vision').textContent = s.vision_ok ? 'camera ok' : 'camera stale';
  $('vision').className = 'pill ' + (s.vision_ok ? 'ok' : 'bad');
  $('vision-error').textContent = s.vision_error || '';
  $('now').textContent = `setpoint: L ${s.left.toFixed(2)} R ${s.right.toFixed(2)}`;
});

// ---------- controls ----------
$('arm').addEventListener('click', () => { release(); ui.send_message('arm', { on: !armed }); });
$('imu-zero').addEventListener('click', () => ui.send_message('imu', { action: 'zero' }));
$('imu-cal').addEventListener('click', () => ui.send_message('imu', { action: 'calibrate' }));
document.querySelectorAll('.spin').forEach(btn => btn.addEventListener('click', () =>
  ui.send_message('spin', { direction: btn.dataset.dir, turns: Number(btn.dataset.turns) })));
document.querySelectorAll('.visual').forEach(btn => btn.addEventListener('click', () =>
  ui.send_message('visual', { skill: btn.dataset.skill, seconds: Number(btn.dataset.seconds || 10) })));
$('standoff').addEventListener('input', () => {
  $('standoff-val').textContent = $('standoff').value + '%';
  ui.send_message('standoff', { height: Number($('standoff').value) / 100 });
});
$('stop').addEventListener('click', stopAll);
$('speed').addEventListener('input', () => { $('speed-val').textContent = $('speed').value + '%'; });

document.querySelectorAll('.hold').forEach(btn => {
  const l = Number(btn.dataset.l), r = Number(btn.dataset.r);
  btn.addEventListener('pointerdown', e => { e.preventDefault(); btn.setPointerCapture(e.pointerId); start(l, r); });
  btn.addEventListener('pointerup', release);
  btn.addEventListener('pointercancel', release);
  btn.addEventListener('contextmenu', e => e.preventDefault());
});

const keyMap = {};
document.querySelectorAll('.hold[data-key]').forEach(btn => {
  keyMap[btn.dataset.key] = { l: Number(btn.dataset.l), r: Number(btn.dataset.r) };
});
const typing = e => e.target.closest && e.target.closest('input[type=text], input:not([type]), textarea');
document.addEventListener('keydown', e => {
  if (typing(e)) return;   // let the command box take spaces and arrow keys
  if (e.code === 'Space') { e.preventDefault(); stopAll(); return; }
  const k = keyMap[e.key];
  if (k && !e.repeat) { e.preventDefault(); start(k.l, k.r); }
});
document.addEventListener('keyup', e => { if (!typing(e) && keyMap[e.key]) release(); });
window.addEventListener('blur', release);
document.addEventListener('visibilitychange', () => { if (document.hidden) release(); });

// ---------- camera ----------
ui.on_message('vision', v => {
  if (v.jpg) $('video').src = 'data:image/jpeg;base64,' + v.jpg;
  $('vision-stats').textContent = `${v.fps} fps · detect ${v.latency_ms} ms`;
  const t = v.target;
  $('target-info').textContent = t
    ? `following person: center x ${t.cx.toFixed(2)} (0.5 = straight ahead), height ${(t.height * 100).toFixed(0)}% of frame, ${(t.conf * 100).toFixed(0)}%` + (v.ambiguous ? ' · AMBIGUOUS' : '')
    : (v.dets.some(d => d.label === 'person') ? 'person seen (not confident enough to lock)' : 'no person');
  const c = $('boxes'), img = $('video');
  c.width = img.clientWidth; c.height = img.clientHeight;
  const g = c.getContext('2d');
  g.clearRect(0, 0, c.width, c.height);
  g.font = '12px system-ui'; g.lineWidth = 2;
  for (const d of v.dets) {
    const [x1, y1, x2, y2] = d.box;
    g.strokeStyle = d.label === 'person' ? '#4a90e2' : '#999';
    g.strokeRect(x1 * c.width, y1 * c.height, (x2 - x1) * c.width, (y2 - y1) * c.height);
    g.fillStyle = g.strokeStyle;
    g.fillText(`${d.label} ${(d.conf * 100).toFixed(0)}%`, x1 * c.width + 3, y1 * c.height + 13);
  }
  if (t) {
    const [x1, y1, x2, y2] = t.box;
    g.strokeStyle = '#e8590c'; g.lineWidth = 4;
    g.strokeRect(x1 * c.width, y1 * c.height, (x2 - x1) * c.width, (y2 - y1) * c.height);
  }
});

function describeSkill(k) {
  if (!k) return 'no trick yet';
  const end = k.done ? (k.ok ? '✅ done' + (k.reason ? ` (${k.reason})` : '') : `❌ failed: ${k.reason}`) : '⏳ ' + (k.phase || 'running');
  const dur = k.duration_s != null ? ` · ${k.duration_s.toFixed(1)} s` : '';
  if (k.skill === 'spin') {
    const turned = k.turned_deg == null ? '?' : k.turned_deg.toFixed(0);
    const err = k.error_deg != null ? ` · final error ${k.error_deg.toFixed(1)}°` : '';
    return `spin ${k.direction} ×${k.turns}: ${end} · ${turned}° of ${k.target_deg.toFixed(0)}°${err}${dur}`;
  }
  const bits = [];
  if (k.turned_deg != null) bits.push(`turned ${k.turned_deg}°`);
  if (k.heading_err_deg != null) bits.push(`heading error ${k.heading_err_deg}°`);
  if (k.height != null) bits.push(`person height ${(k.height * 100).toFixed(0)}%`);
  return `${k.skill}: ${end}` + (bits.length ? ' · ' + bits.join(' · ') : '') + dur;
}

function describeStatus(s) {
  if (s.mode === 'planning') return `⏳ planning: “${s.command}”`;
  if (s.mode === 'executing') {
    const p = s.step_progress ? describeSkill(s.step_progress) : s.skill;
    return `⏳ step ${s.step}/${s.total_steps}: ${p}` + (s.command ? `  —  “${s.command}”` : '');
  }
  const r = s.last_result;
  if (!r) return 'no command yet';
  const why = r.reason ? ` (${r.reason})` : '';
  return `last command #${r.command_id}: ${r.result}${why}`;
}

// ---------- commands ----------
$('cmd-form').addEventListener('submit', e => {
  e.preventDefault();
  const text = $('cmd').value.trim();
  if (text) ui.send_message('command', { text });
  $('cmd').value = '';
});

function addEvent(ev, t) {
  const li = document.createElement('li');
  li.className = 'ev-' + ev.result;
  let extra = '';
  if (ev.plan) extra = ' ' + ev.plan.map(s => s.skill + (s.direction ? ' ' + s.direction : '') + (s.turns ? ' x' + s.turns : '') + (s.seconds ? ' ' + s.seconds + 's' : '') + (s.message ? ` "${s.message}"` : '') + (s.topic ? ' → ' + s.topic : '')).join(' → ');
  else if (ev.skill) extra = ` step ${ev.step || ev.failed_step || ''} ${ev.skill}`;
  if (ev.reason) extra += ` (${ev.reason})`;
  if (ev.planner) extra += ` [${ev.planner}${ev.llm_output ? ': ' + ev.llm_output : ''}${ev.planning_s != null ? ', ' + ev.planning_s + ' s' : ''}]`;
  if (ev.message) extra += ` — ${ev.message}`;
  li.textContent = `${t || new Date().toLocaleTimeString()} #${ev.command_id ?? ''} ${ev.result}${extra}  «${ev.command ?? ''}»`;
  $('events').prepend(li);
  while ($('events').children.length > 12) $('events').lastChild.remove();
}
ui.on_message('event', ev => addEvent(ev));
ui.on_message('history', list => { $('events').innerHTML = ''; list.slice().reverse().forEach(ev => addEvent(ev, ev.t)); });
