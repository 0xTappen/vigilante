type State = 'IDLE' | 'PAUSED' | 'AWAKE' | 'RUBBING' | 'DROWSY';
type PersonTelemetry = {
  id: number; state: 'AWAKE' | 'RUBBING' | 'DROWSY';
  ear: number | null; left_ear: number | null; right_ear: number | null;
  mar: number | null; eyes_closed: boolean; closed_duration: number;
  hand_near_eye: boolean; rubbing_detected: boolean;
  alert_count: number; blink_count: number; yawn_count: number; rub_count: number;
};
type Telemetry = {
  state: State; ear: number | null; left_ear: number | null; right_ear: number | null;
  mar: number | null; eyes_closed: boolean; rubbing_detected: boolean;
  hand_near_eye: boolean; closed_duration: number;
  alert_count: number; yawn_count: number; blink_count: number; rub_count: number; fps: number;
  show_landmarks: boolean; ear_threshold: number; mar_threshold: number;
  alarm_duration: number; rub_motion_threshold: number;
  people: PersonTelemetry[]; face_count: number; max_faces: number;
  primary_person_id: number | null;
  face_detected: boolean; landmark_count: number;
  frame_width: number; frame_height: number; error: string | null;
};

const API = 'http://127.0.0.1:8000';
const el = <T extends HTMLElement = HTMLElement>(id: string): T => {
  const found = document.getElementById(id);
  if (!found) throw new Error(`Elemen UI tidak ditemukan: ${id}`);
  return found as T;
};
const nodes = {
  app: el('app'), image: el<HTMLImageElement>('video-feed'), placeholder: el('stage-placeholder'),
  placeholderKicker: el('placeholder-kicker'), placeholderTitle: el('placeholder-title'),
  placeholderDescription: el('placeholder-description'), stageStart: el<HTMLButtonElement>('stage-start'),
  mainAction: el<HTMLButtonElement>('main-action'), testAlarm: el<HTMLButtonElement>('test-alarm'),
  muteAlarm: el<HTMLButtonElement>('mute-alarm'), resetStats: el<HTMLButtonElement>('reset-stats'),
  dangerBanner: el('danger-banner'), rubbingBanner: el('rubbing-banner'),
  faceHint: el('face-hint'), headerStatus: el('header-status'),
  headerFps: el('header-fps'), feedLabel: el('feed-label'), cameraTopLabel: el('camera-top-label'),
  frameTime: el('frame-time'), landmarkCount: el('landmark-count'), cameraResolution: el('camera-resolution'),
  statusCode: el('status-code'), statusTitle: el('status-title'), statusDetail: el('status-detail'),
  earValue: el('ear-value'), marValue: el('mar-value'), earBar: el('ear-bar'), earMarker: el('ear-marker'),
  earThresholdLabel: el('ear-threshold-label'), marCondition: el('mar-condition'),
  closureValue: el('closure-value'), closureLimit: el('closure-limit'), closureBar: el('closure-bar'),
  alertCount: el('alert-count'), yawnCount: el('yawn-count'), blinkCount: el('blink-count'),
  rubCount: el('rub-count'), eyeCondition: el('eye-condition'), handCondition: el('hand-condition'),
  peopleCount: el('people-count'), peopleList: el('people-list'), focusLabel: el('focus-label'),
  earSlider: el<HTMLInputElement>('ear-slider'), marSlider: el<HTMLInputElement>('mar-slider'),
  durationSlider: el<HTMLInputElement>('duration-slider'), rubSlider: el<HTMLInputElement>('rub-slider'),
  earOutput: el('ear-output'), marOutput: el('mar-output'),
  durationOutput: el('duration-output'), rubOutput: el('rub-output'),
  overlayToggle: el<HTMLInputElement>('overlay-toggle'),
};

let data: Telemetry = {
  state: 'IDLE', ear: null, left_ear: null, right_ear: null, mar: null,
  eyes_closed: false, rubbing_detected: false, hand_near_eye: false, closed_duration: 0,
  alert_count: 0, yawn_count: 0, blink_count: 0, rub_count: 0, fps: 0,
  show_landmarks: true, ear_threshold: 0.26, mar_threshold: 0.60,
  alarm_duration: 1.5, rub_motion_threshold: 0.55,
  people: [], face_count: 0, max_faces: 4, primary_person_id: null,
  face_detected: false, landmark_count: 0,
  frame_width: 0, frame_height: 0, error: null,
};
let connected = false;
let busy = false;
let muted = false;
let message = '';
let audioContext: AudioContext | null = null;
let oscillator: OscillatorNode | null = null;
let gain: GainNode | null = null;
let sirenTimer: number | null = null;
let testTimer: number | null = null;
let configTimer: number | null = null;
let imageAttached = false;

function unlockAudio() {
  try {
    audioContext ??= new AudioContext();
    if (audioContext.state === 'suspended') void audioContext.resume();
  } catch (error) { console.warn('Web Audio tidak tersedia:', error); }
}

function stopAlarm() {
  if (sirenTimer !== null) window.clearInterval(sirenTimer);
  sirenTimer = null;
  if (oscillator) {
    try { oscillator.stop(); } catch { /* Sudah berhenti. */ }
    oscillator.disconnect();
  }
  oscillator = null;
  gain?.disconnect();
  gain = null;
}

function startAlarm() {
  if (muted || oscillator) return;
  unlockAudio();
  if (!audioContext) return;
  oscillator = audioContext.createOscillator();
  gain = audioContext.createGain();
  oscillator.type = 'square';
  oscillator.frequency.value = 740;
  gain.gain.value = 0.055;
  oscillator.connect(gain).connect(audioContext.destination);
  oscillator.start();
  let high = false;
  sirenTimer = window.setInterval(() => {
    if (!audioContext || !oscillator || !gain) return;
    high = !high;
    oscillator.frequency.setTargetAtTime(high ? 970 : 740, audioContext.currentTime, 0.025);
    gain.gain.setTargetAtTime(high ? 0.07 : 0.035, audioContext.currentTime, 0.025);
  }, 260);
}

function attachImage(active: boolean) {
  if (active && !imageAttached) {
    nodes.image.src = `${API}/video_feed`;
    nodes.image.hidden = false;
    imageAttached = true;
  } else if (!active && imageAttached) {
    nodes.image.removeAttribute('src');
    nodes.image.hidden = true;
    imageAttached = false;
  }
}

function renderPeople(live: boolean) {
  const people = live ? data.people : [];
  nodes.peopleCount.textContent = `${people.length} / ${data.max_faces}`;
  if (!people.length) {
    const empty = document.createElement('p');
    empty.textContent = live ? 'Belum ada wajah terdeteksi.' : 'Kamera belum aktif.';
    nodes.peopleList.replaceChildren(empty);
    return;
  }
  const cards = people.map((person) => {
    const card = document.createElement('article');
    card.className = 'person-card';
    card.dataset.personState = person.state;
    const heading = document.createElement('div');
    heading.className = 'person-card-head';
    const id = document.createElement('span');
    id.textContent = `PERSON ${String(person.id).padStart(2, '0')}`;
    const status = document.createElement('span');
    status.textContent = person.state;
    heading.append(id, status);
    const metrics = document.createElement('div');
    metrics.className = 'person-card-body';
    const ear = document.createElement('span');
    ear.textContent = `EAR ${person.ear === null ? '--' : person.ear.toFixed(2)}`;
    const timer = document.createElement('span');
    timer.textContent = `${person.closed_duration.toFixed(1)}s`;
    metrics.append(ear, timer);
    const signal = document.createElement('small');
    signal.textContent = person.state === 'RUBBING' ? 'KUCEK MATA' : person.hand_near_eye ? 'TANGAN DEKAT MATA' : person.eyes_closed ? 'MATA TERTUTUP' : 'MATA TERBUKA';
    card.append(heading, metrics, signal);
    return card;
  });
  nodes.peopleList.replaceChildren(...cards);
}

function render() {
  const live = connected && (data.state === 'AWAKE' || data.state === 'DROWSY' || data.state === 'RUBBING');
  const danger = live && data.state === 'DROWSY';
  const rubbing = live && data.state === 'RUBBING';
  const state: State = connected ? data.state : 'IDLE';
  nodes.app.dataset.state = state;
  attachImage(live);
  renderPeople(live);
  if ((danger || rubbing) && !muted) startAlarm();
  else if (testTimer === null) stopAlarm();
  const labels: Record<State, [string, string, string, string]> = {
    IDLE: ['STANDBY', '00 / IDLE', 'STANDBY', 'Sistem siap untuk memulai pemantauan.'],
    PAUSED: ['PAUSED', '01 / PAUSED', 'ON PAUSE', 'Kamera mati. Statistik sesi tetap tersimpan.'],
    AWAKE: ['AWAKE', '02 / NORMAL', 'AWAKE', data.face_detected ? 'Mata terbuka. Tetap fokus dan waspada.' : 'Mencari wajah di depan kamera...'],
    RUBBING: ['EYE RUB', '03 / RUBBING', 'EYE RUB!', 'Gerakan kucek mata terdeteksi. Istirahatkan mata Anda.'],
    DROWSY: ['DROWSY', '04 / DANGER', 'DANGER!', 'Tanda kantuk terdeteksi. Segera beristirahat.'],
  };
  const [badge, code, title, detail] = labels[state];
  nodes.headerStatus.textContent = badge;
  nodes.statusCode.textContent = code;
  nodes.statusTitle.textContent = title;
  const affected = data.people.filter((person) => person.state === state).map((person) => `P${String(person.id).padStart(2, '0')}`);
  nodes.statusDetail.textContent = message || (connected ? live && data.face_count > 0 ? `${detail} ${data.face_count} orang terdeteksi.` : detail : 'Backend Python belum terhubung di 127.0.0.1:8000.');
  nodes.headerFps.textContent = live ? data.fps.toFixed(0) : '0';
  nodes.feedLabel.textContent = live ? `LIVE // ${data.face_count} / ${data.max_faces} FACES` : 'CAMERA DISCONNECTED';
  nodes.cameraTopLabel.textContent = live ? 'CAMERA // LIVE' : 'CAMERA // OFFLINE';
  nodes.frameTime.textContent = live ? `● LIVE ${new Date().toLocaleTimeString('id-ID', { hour12: false })}` : 'NO SIGNAL';
  nodes.landmarkCount.textContent = live ? `${data.face_count} FACES · ${data.landmark_count} PT` : '0 FACES';
  nodes.cameraResolution.textContent = live ? `${data.frame_width} × ${data.frame_height}` : '— × —';
  nodes.dangerBanner.hidden = !danger;
  nodes.rubbingBanner.hidden = !rubbing;
  nodes.dangerBanner.textContent = `[!] DROWSINESS DETECTED: ${affected.join(', ')} — WAKE UP!`;
  nodes.rubbingBanner.textContent = `[!] EYE RUBBING: ${affected.join(', ')} — TAKE A BREAK!`;
  nodes.faceHint.hidden = !live || data.face_detected || rubbing;
  nodes.placeholder.hidden = live;
  nodes.placeholderKicker.textContent = message ? 'SYSTEM ERROR // RETRY AVAILABLE' : state === 'PAUSED' ? 'SESSION PAUSED // CAMERA OFF' : 'SYSTEM IDLE // CAMERA STANDBY';
  nodes.placeholderTitle.textContent = message ? 'SYSTEM ERROR' : state === 'PAUSED' ? 'MONITORING PAUSED' : 'CAMERA IS OFFLINE';
  nodes.placeholderDescription.textContent = message || (state === 'PAUSED' ? 'Lanjutkan kapan saja. Statistik sesi Anda tetap tersimpan.' : 'Jalankan backend Python, lalu aktifkan kamera untuk memulai pemantauan.');
  nodes.mainAction.textContent = live ? 'Ⅱ PAUSE / IDLE' : state === 'PAUSED' ? '▶ RESUME MONITORING' : '▶ START MONITORING';
  nodes.stageStart.innerHTML = `${state === 'PAUSED' ? '▶ RESUME MONITORING' : '▶ START MONITORING'} <span>↗</span>`;
  nodes.mainAction.disabled = busy;
  nodes.stageStart.disabled = busy;
  nodes.earValue.textContent = live && data.ear !== null ? data.ear.toFixed(2) : '--.--';
  nodes.focusLabel.textContent = data.primary_person_id === null ? 'EAR ↗' : `P${String(data.primary_person_id).padStart(2, '0')} ↗`;
  nodes.marValue.textContent = live && data.mar !== null ? data.mar.toFixed(2) : '--.--';
  nodes.earBar.style.width = `${Math.min(100, Math.max(0, (data.ear ?? 0) / 0.6 * 100))}%`;
  nodes.earMarker.style.left = `${data.ear_threshold / 0.6 * 100}%`;
  nodes.earThresholdLabel.textContent = `THRESHOLD ${data.ear_threshold.toFixed(2)}`;
  nodes.marCondition.textContent = !live || data.mar === null ? 'MOUTH ACTIVITY // WAITING' : data.mar >= data.mar_threshold ? 'MOUTH ACTIVITY // OPEN' : 'MOUTH ACTIVITY // NORMAL';
  nodes.eyeCondition.textContent = !live || !data.face_detected ? 'EYES // WAITING' : data.hand_near_eye ? 'EYES // OCCLUDED' : data.eyes_closed ? 'EYES // CLOSED' : 'EYES // OPEN';
  nodes.handCondition.textContent = rubbing ? 'HAND // RUBBING' : data.hand_near_eye ? 'HAND // NEAR EYE' : 'HAND // CLEAR';
  nodes.closureValue.textContent = (live ? data.closed_duration : 0).toFixed(1);
  nodes.closureLimit.textContent = `/ ${data.alarm_duration.toFixed(1)}s LIMIT`;
  nodes.closureBar.style.width = `${Math.min(100, data.closed_duration / data.alarm_duration * 100)}%`;
  nodes.alertCount.textContent = String(data.alert_count).padStart(2, '0');
  nodes.yawnCount.textContent = String(data.yawn_count).padStart(2, '0');
  nodes.blinkCount.textContent = String(data.blink_count).padStart(2, '0');
  nodes.rubCount.textContent = String(data.rub_count).padStart(2, '0');
  nodes.muteAlarm.textContent = muted ? '◖ UNMUTE' : '◖ MUTE';
  nodes.muteAlarm.setAttribute('aria-pressed', String(muted));
}

async function post(path: string, body: Record<string, unknown>): Promise<Telemetry> {
  const response = await fetch(`${API}${path}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || `HTTP ${response.status}`);
  }
  return response.json() as Promise<Telemetry>;
}

async function control(action: 'start' | 'pause' | 'reset') {
  if (busy) return;
  busy = true;
  message = '';
  if (action === 'start') unlockAudio();
  render();
  try {
    data = await post('/control', { action });
    connected = true;
    if (action === 'pause') attachImage(false);
  } catch (error) {
    message = error instanceof Error ? error.message : 'Backend tidak merespons.';
    if (error instanceof TypeError) message = 'Backend Python tidak terhubung. Jalankan uvicorn di port 8000.';
  } finally {
    busy = false;
    render();
  }
}

nodes.mainAction.addEventListener('click', () => void control(data.state === 'AWAKE' || data.state === 'DROWSY' || data.state === 'RUBBING' ? 'pause' : 'start'));
nodes.stageStart.addEventListener('click', () => void control('start'));
nodes.resetStats.addEventListener('click', () => void control('reset'));
nodes.muteAlarm.addEventListener('click', () => {
  muted = !muted;
  if (muted) stopAlarm();
  render();
});
nodes.testAlarm.addEventListener('click', () => {
  if (muted) return;
  startAlarm();
  if (testTimer !== null) window.clearTimeout(testTimer);
  testTimer = window.setTimeout(() => {
    testTimer = null;
    if (data.state !== 'DROWSY' && data.state !== 'RUBBING') stopAlarm();
  }, 1000);
});

function sendConfig() {
  if (configTimer !== null) window.clearTimeout(configTimer);
  configTimer = window.setTimeout(async () => {
    configTimer = null;
    try {
      data = await post('/config', {
        ear_threshold: Number(nodes.earSlider.value),
        mar_threshold: Number(nodes.marSlider.value),
        alarm_duration: Number(nodes.durationSlider.value),
        rub_motion_threshold: Number(nodes.rubSlider.value),
        show_landmarks: nodes.overlayToggle.checked,
      });
      message = '';
      render();
    } catch (error) {
      message = error instanceof Error ? `Kalibrasi gagal: ${error.message}` : 'Kalibrasi gagal.';
      render();
    }
  }, 120);
}

for (const [slider, output, digits, suffix] of [
  [nodes.earSlider, nodes.earOutput, 2, ''],
  [nodes.marSlider, nodes.marOutput, 2, ''],
  [nodes.durationSlider, nodes.durationOutput, 1, 's'],
  [nodes.rubSlider, nodes.rubOutput, 2, ''],
] as const) {
  slider.addEventListener('input', () => {
    output.textContent = `${Number(slider.value).toFixed(digits)}${suffix}`;
    sendConfig();
  });
}
nodes.overlayToggle.addEventListener('change', sendConfig);

const events = new EventSource(`${API}/telemetry`);
events.onmessage = (event) => {
  const next = JSON.parse(event.data) as Telemetry;
  connected = true;
  data = next;
  if (!next.error && !message.startsWith('Kalibrasi')) message = '';
  if (next.error) message = next.error;
  render();
};
events.onerror = () => {
  connected = false;
  attachImage(false);
  stopAlarm();
  render();
};
window.addEventListener('pagehide', () => {
  events.close();
  stopAlarm();
  attachImage(false);
  // Halaman ditutup: backend menghentikan kamera tanpa menunggu browser.
  void fetch(`${API}/control`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action: 'pause' }), keepalive: true }).catch(() => {});
});
render();
