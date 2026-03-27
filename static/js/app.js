/* ═══════════════════════════════════════════════════════
   ISL Translator — Client-Side Logic  v2.0
   MediaPipe Hands + SocketIO + Sentence Builder
   ═══════════════════════════════════════════════════════ */

'use strict';

// ── SocketIO connection ───────────────────────────────────────────────────────
const socket = io({
  transports:        ['websocket'],
  reconnection:      true,
  reconnectionDelay: 1000,
  reconnectionAttempts: 10,
});

// ── DOM refs ──────────────────────────────────────────────────────────────────
const videoEl      = document.getElementById('video');
const canvasEl     = document.getElementById('canvas');
const ctx          = canvasEl.getContext('2d');
const letterChar   = document.getElementById('letter-char');
const letterBox    = document.getElementById('letter-box');
const confValue    = document.getElementById('conf-value');
const confBar      = document.getElementById('conf-bar');
const holdPct      = document.getElementById('hold-pct');
const holdBar      = document.getElementById('hold-bar');
const detectDot    = document.getElementById('detect-dot');
const detectText   = document.getElementById('detect-text');
const currentWord  = document.getElementById('current-word');
const sentenceBox  = document.getElementById('sentence-box');
const fpsBadge     = document.getElementById('fps-badge');
const camBadge     = document.getElementById('badge-cam');
const overlay      = document.getElementById('camera-overlay');
const btnCamera    = document.getElementById('btn-camera');
const connBadge    = document.getElementById('badge-conn');
const threshSlider = document.getElementById('conf-threshold');
const threshLabel  = document.getElementById('threshold-label');
const historyList  = document.getElementById('history-list');
const historyCount = document.getElementById('history-count');

// ── State ─────────────────────────────────────────────────────────────────────
let cameraRunning  = false;
let mpCamera       = null;
let mpHands        = null;

let lastLetter     = null;
let holdFrames     = 0;
const HOLD_THRESH  = 22;           // frames needed to confirm
const COOLDOWN_MS  = 1500;         // ms wait after confirming
let lastConfirmAt  = 0;

let wordLetters    = [];           // letters in current word
let sentenceWords  = [];           // confirmed words

let frameCount     = 0;
let lastFpsTime    = Date.now();

// Throttle landmark sends (max ~12/sec)
let lastSendTime   = 0;
const SEND_INTERVAL = 80;          // ms

// Dictionary for predictive text autocomplete
const ISL_DICT = ["HELLO", "HELP", "HOW", "ARE", "YOU", "THANK", "GOOD", "MORNING", "EVENING", "PLEASE", "YES", "NO", "NAME", "WHAT", "WHERE", "WHEN", "WHY", "INDIAN", "SIGN", "LANGUAGE", "PROJECT", "WATER", "FOOD", "FAMILY", "LOVE", "DEAF", "HEARING", "FRIEND", "SORRY", "TODAY", "TOMORROW"];

// Dynamic confidence threshold (from slider, default 0.65)
let confThreshold  = 0.65;
let currentLang    = 'en';

// LSTM sequence recorder
let isRecordingSeq = false;
let sequenceBuffer = [];
const MAX_SEQ_FRAMES = 60;

// Session history log
let sessionHistory = [];   // [{type, value, time}]

// ── SocketIO events ───────────────────────────────────────────────────────────
socket.on('connect', () => {
  showToast('🔗 Connected to server');
  if (connBadge) { connBadge.textContent = '🟢 Connected'; connBadge.className = 'badge badge-conn connected'; }
});
socket.on('disconnect', () => {
  showToast('🔌 Disconnected — reconnecting…', 4000);
  if (connBadge) { connBadge.textContent = '🔴 Offline'; connBadge.className = 'badge badge-conn disconnected'; }
});
socket.on('reconnect', (n) => {
  showToast(`🔗 Reconnected (attempt ${n})`);
  if (connBadge) { connBadge.textContent = '🟢 Connected'; connBadge.className = 'badge badge-conn connected'; }
});
socket.on('status', (d) => {
  if (!d.model_ready) showToast('⚠️ Model not ready — run python model/train.py', 5000);
});

socket.on('prediction', (data) => {
  if (data.error) { console.warn('Prediction error:', data.error); return; }
  updatePredictionUI(data);
  processPrediction(data.letter, data.confidence);
});

// ── MediaPipe setup ───────────────────────────────────────────────────────────
function initMediaPipe() {
  mpHands = new Hands({
    locateFile: (f) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}`
  });

  mpHands.setOptions({
    maxNumHands:            2,
    modelComplexity:        1,
    minDetectionConfidence: 0.70,
    minTrackingConfidence:  0.60,
  });

  mpHands.onResults(onHandResults);
}

// ── Camera toggle ─────────────────────────────────────────────────────────────
async function toggleCamera() {
  if (cameraRunning) {
    stopCamera();
  } else {
    await startCamera();
  }
}

async function startCamera() {
  try {
    initMediaPipe();

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' }
    });
    videoEl.srcObject = stream;
    await videoEl.play();

    videoEl.addEventListener('loadedmetadata', () => {
      canvasEl.width  = videoEl.videoWidth;
      canvasEl.height = videoEl.videoHeight;
    }, { once: true });

    mpCamera = new Camera(videoEl, {
      onFrame: async () => {
        frameCount++;
        await mpHands.send({ image: videoEl });
        updateFps();
      },
      width: 640,
      height: 480,
    });
    await mpCamera.start();

    cameraRunning = true;
    overlay.classList.add('hidden');
    btnCamera.textContent  = 'Stop Camera';
    btnCamera.classList.add('active');
    camBadge.textContent   = '📷 Camera On';
    camBadge.classList.add('active');

    showToast('📷 Camera started — show your hand!');
  } catch (err) {
    showToast(`❌ Camera error: ${err.message}`, 4000);
    console.error(err);
  }
}

function stopCamera() {
  if (mpCamera) { mpCamera.stop(); mpCamera = null; }
  if (videoEl.srcObject) {
    videoEl.srcObject.getTracks().forEach(t => t.stop());
    videoEl.srcObject = null;
  }
  cameraRunning = false;
  overlay.classList.remove('hidden');
  btnCamera.textContent = 'Start Camera';
  btnCamera.classList.remove('active');
  camBadge.textContent  = '📷 Camera Off';
  camBadge.classList.remove('active');
  detectDot.classList.remove('active');
  detectText.textContent = 'No hand detected';
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
}

// ── MediaPipe results handler ─────────────────────────────────────────────────
function onHandResults(results) {
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

  if (!results.multiHandLandmarks || results.multiHandLandmarks.length === 0) {
    detectDot.classList.remove('active');
    detectText.textContent = 'No hand detected';
    holdFrames = 0;
    updateHoldBar(0);
    return;
  }

  detectDot.classList.add('active');
  detectText.textContent = 'Hand detected ✓';

  const landmarks = results.multiHandLandmarks[0];

  // Draw hand skeleton on canvas for all hands
  results.multiHandLandmarks.forEach(lmks => {
    drawConnectors(ctx, lmks, HAND_CONNECTIONS, { color: 'rgba(99,102,241,0.7)', lineWidth: 2 });
    drawLandmarks(ctx, lmks, { color: '#06b6d4', lineWidth: 1, radius: 4 });
  });

  // ── Scale-normalised landmark extraction (Main Hand) ──
  const wrist = landmarks[0];
  const translated = landmarks.map(lm => ({
    x: lm.x - wrist.x,
    y: lm.y - wrist.y,
    z: lm.z - wrist.z,
  }));

  // 2. Scale by hand span (wrist → middle-finger MCP, landmark 9)
  const ref = translated[9];
  const span = Math.sqrt(ref.x * ref.x + ref.y * ref.y + ref.z * ref.z) || 1;

  const flat = translated.flatMap(lm => [
    lm.x / span,
    lm.y / span,
    lm.z / span,
  ]);

  // Build 126-dim array for LSTM recording
  let currentHands_126 = new Array(126).fill(0);
  flat.forEach((v, i) => currentHands_126[i] = v);

  if (results.multiHandLandmarks.length > 1) {
    const lms2 = results.multiHandLandmarks[1];
    const w2 = lms2[0];
    const ref2 = lms2[9];
    const tx2 = lms2.map(lm => ({ x: lm.x - w2.x, y: lm.y - w2.y, z: lm.z - w2.z }));
    const span2 = Math.sqrt(ref2.x * ref2.x + ref2.y * ref2.y + ref2.z * ref2.z) || 1;
    const flat2 = tx2.flatMap(lm => [ lm.x / span2, lm.y / span2, lm.z / span2 ]);
    flat2.forEach((v, i) => currentHands_126[63 + i] = v);
  }

  if (isRecordingSeq) {
    sequenceBuffer.push(currentHands_126);
    document.getElementById('btn-record').textContent = `Rec ${sequenceBuffer.length}/${MAX_SEQ_FRAMES}`;
    if (sequenceBuffer.length >= MAX_SEQ_FRAMES) {
      isRecordingSeq = false;
      document.getElementById('btn-record').textContent = '🔴 Rec Sequence';
      document.getElementById('btn-record').style.opacity = '1';
      fetch('/record_sequence', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          label: document.getElementById('record-label').value.trim() || 'UNKNOWN',
          sequence:  sequenceBuffer
        })
      }).then(r => r.json()).then(d => showToast(`💾 Saved: ${d.path}`));
    }
  }

  // Throttle sends to server for Random Forest static prediction
  const now = Date.now();
  if (now - lastSendTime >= SEND_INTERVAL) {
    socket.emit('landmarks', { landmarks: flat });
    lastSendTime = now;
  }
}

// ── Update FPS badge ──────────────────────────────────────────────────────────
function updateFps() {
  const now = Date.now();
  if (now - lastFpsTime >= 1000) {
    fpsBadge.textContent = `${frameCount} FPS`;
    frameCount  = 0;
    lastFpsTime = now;
  }
}

// ── Update prediction UI ──────────────────────────────────────────────────────
function updatePredictionUI(data) {
  const { letter, confidence, top3 } = data;
  const pct = Math.round((confidence || 0) * 100);

  letterChar.textContent = letter || '—';
  confValue.textContent  = `${pct}%`;
  confBar.style.width    = `${pct}%`;

  if (confidence > confThreshold) {
    letterBox.classList.add('active');
  } else {
    letterBox.classList.remove('active');
  }

  // Pop animation on letter change
  if (letter !== lastLetter) {
    letterBox.classList.remove('pop');
    void letterBox.offsetWidth;
    letterBox.classList.add('pop');
  }

  // Top 3
  if (top3) {
    top3.forEach((item, i) => {
      const el = document.getElementById(`alt-${i}`);
      if (!el) return;
      el.querySelector('.alt-letter').textContent = item.letter;
      el.querySelector('.alt-conf').textContent   = `${Math.round(item.conf * 100)}%`;
    });
  }

  // Highlight alphabet reference
  document.querySelectorAll('.alpha-cell').forEach(c => c.classList.remove('highlighted'));
  const cell = document.getElementById(`cell-${letter}`);
  if (cell) cell.classList.add('highlighted');
}

// ── Sentence building logic ───────────────────────────────────────────────────
function processPrediction(letter, confidence) {
  if (!letter || confidence < confThreshold) {
    holdFrames = 0;
    updateHoldBar(0);
    return;
  }

  const now        = Date.now();
  const inCooldown = (now - lastConfirmAt) < COOLDOWN_MS;

  if (letter === lastLetter && !inCooldown) {
    holdFrames++;
  } else if (letter !== lastLetter) {
    holdFrames = 1;
    lastLetter = letter;
  }

  const progress = Math.min(holdFrames / HOLD_THRESH, 1);
  updateHoldBar(progress);

  if (holdFrames >= HOLD_THRESH && !inCooldown) {
    confirmLetter(letter);
    holdFrames    = 0;
    lastConfirmAt = now;
  }
}

function confirmLetter(letter) {
  // Flash animation
  letterBox.classList.remove('confirmed');
  void letterBox.offsetWidth;
  letterBox.classList.add('confirmed');

  const ts = new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' });

  if (letter === 'SPACE') {
    confirmWord();
    addHistory('space', '⎵ SPACE', ts);
  } else if (letter === 'DEL') {
    if (wordLetters.length > 0) {
      wordLetters.pop();
    } else if (sentenceWords.length > 0) {
      sentenceWords.pop();
    }
    addHistory('del', '⌫ DEL', ts);
    showToast('⌫ Deleted');
  } else {
    wordLetters.push(letter);
    addHistory('letter', letter, ts);
    showToast(`✅ "${letter}" confirmed`);
  }

  renderSentence();
  updateWordSuggestions();
}

function confirmWord() {
  if (wordLetters.length > 0) {
    const word = wordLetters.join('');
    sentenceWords.push(word);
    wordLetters = [];
    addHistory('word', `📝 "${word}"`, new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' }));
    showToast('📝 Word added');
    renderSentence();
    updateWordSuggestions();
  }
}

function renderSentence() {
  const word = wordLetters.join('');
  currentWord.textContent = word || '_';

  const full = sentenceWords.join(' ') + (word ? ` ${word}` : '');
  const finalEnglish = full.trim() || '';
  sentenceBox.textContent = finalEnglish;
  
  if (currentLang !== 'en' && finalEnglish.length > 0) {
    const tbox = document.getElementById('trans-box');
    tbox.innerHTML = '<span class="skeleton">Translating...</span>';
    
    clearTimeout(window.transTimer);
    window.transTimer = setTimeout(() => {
      fetch('/translate', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text: finalEnglish, target: currentLang})
      }).then(r => r.json()).then(d => {
        if (d.translated) tbox.textContent = d.translated;
      }).catch(() => {
        tbox.textContent = "[Translation Error]";
      });
    }, 500);
  } else {
    document.getElementById('trans-box').textContent = '';
  }
}

// ── Session History ───────────────────────────────────────────────────────────
function addHistory(type, value, time) {
  sessionHistory.push({ type, value, time });

  const item = document.createElement('div');
  item.className = `history-item history-${type}`;
  item.innerHTML = `
    <span class="history-val">${value}</span>
    <span class="history-time">${time}</span>
  `;
  historyList.prepend(item);

  // Limit visible rows
  while (historyList.children.length > 50) {
    historyList.removeChild(historyList.lastChild);
  }
  historyCount.textContent = sessionHistory.length;
}

function clearHistory() {
  sessionHistory = [];
  historyList.innerHTML = '';
  historyCount.textContent = '0';
}

// ── Hold progress bar ─────────────────────────────────────────────────────────
function updateHoldBar(ratio) {
  const pct = Math.round(ratio * 100);
  holdBar.style.width  = `${pct}%`;
  holdPct.textContent  = `${pct}%`;
}

// ── Manual controls ───────────────────────────────────────────────────────────
function manualSpace()     { confirmWord(); }
function manualBackspace() { confirmLetter('DEL'); updateWordSuggestions(); }
function clearAll() {
  wordLetters   = [];
  sentenceWords = [];
  renderSentence();
  updateWordSuggestions();
  showToast('🗑 Cleared');
}

function speakSentence() {
  let text = '';
  if (currentLang !== 'en') {
     text = document.getElementById('trans-box').textContent;
  } else {
     text = [...sentenceWords, wordLetters.join('')].join(' ').trim();
  }
  
  if (!text) { showToast('Nothing to speak yet!'); return; }
  const utt = new SpeechSynthesisUtterance(text);
  utt.lang  = currentLang === 'en' ? 'en-IN' : currentLang + '-IN';
  utt.rate  = 0.9;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utt);
  showToast(`🔊 Speaking...`);
}

function copyToClipboard() {
  const text = [...sentenceWords, wordLetters.join('')].join(' ').trim();
  if (!text) { showToast('Nothing to copy!'); return; }
  navigator.clipboard.writeText(text).then(() => {
    showToast('📋 Copied to clipboard!');
  }).catch(() => {
    // Fallback for browsers without clipboard API
    const ta = document.createElement('textarea');
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
    showToast('📋 Copied!');
  });
}

function exportSession() {
  const text = [...sentenceWords, wordLetters.join('')].join(' ').trim();
  if (!text && sessionHistory.length === 0) {
    showToast('Nothing to export!'); return;
  }
  
  const { jsPDF } = window.jspdf;
  const doc = new jsPDF();
  
  // Header
  doc.setFillColor(4, 6, 15);
  doc.rect(0, 0, 210, 30, 'F');
  doc.setTextColor(255, 255, 255);
  doc.setFontSize(20);
  doc.text("ISL Translator Report", 14, 20);
  
  // Metadata
  doc.setTextColor(100, 116, 139);
  doc.setFontSize(10);
  doc.text(`Generated on: ${new Date().toLocaleString()}`, 14, 40);
  
  // Final Sentence
  doc.setTextColor(30, 41, 59);
  doc.setFontSize(14);
  doc.text("Final Translated Sentence", 14, 55);
  doc.setFontSize(12);
  doc.setTextColor(99, 102, 241);
  const splitText = doc.splitTextToSize(text || '(No sentence built)', 180);
  doc.text(splitText, 14, 65);
  
  // History Table
  let currentY = 65 + (splitText.length * 7) + 10;
  
  if (sessionHistory.length > 0) {
    const tableData = sessionHistory.map((h, i) => [i + 1, h.time, h.type.toUpperCase(), h.value]);
    doc.autoTable({
      startY: currentY,
      head: [['#', 'Time', 'Event Type', 'Value']],
      body: tableData,
      theme: 'grid',
      headStyles: { fillColor: [99, 102, 241], textColor: 255 },
      styles: { fontSize: 10, cellPadding: 3, font: 'helvetica' },
      alternateRowStyles: { fillColor: [248, 250, 252] }
    });
  }
  
  doc.save(`isl-session-${Date.now()}.pdf`);
  showToast('💾 PDF exported!');
}

function updateWordSuggestions() {
  const container = document.getElementById('word-suggestions');
  if (!container) return;
  
  const current = wordLetters.join('');
  container.innerHTML = '';
  
  if (!current) {
    container.style.display = 'none';
    return;
  }
  
  // Find words starting with current letters
  const matches = ISL_DICT.filter(w => w.startsWith(current) && w !== current).slice(0, 4);
  
  if (matches.length > 0) {
    container.style.display = 'flex';
    matches.forEach(m => {
      const btn = document.createElement('button');
      btn.className = 'btn-suggestion';
      // Highlight prefix
      btn.innerHTML = `<span style="color:var(--cyan)">${current}</span><span>${m.slice(current.length)}</span>`;
      btn.onclick = () => {
        wordLetters = m.split('');
        addHistory('autocomplete', `✨ ${m}`, new Date().toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit' }));
        confirmWord();
        updateWordSuggestions(); // Hide after completing
      };
      container.appendChild(btn);
    });
  } else {
    container.style.display = 'none';
  }
}

function toggleRef() {
  const grid = document.getElementById('alphabet-grid');
  const btn  = document.querySelector('.btn-toggle-ref');
  if (grid.style.display === 'none') {
    grid.style.display = '';
    btn.textContent    = 'Hide';
  } else {
    grid.style.display = 'none';
    btn.textContent    = 'Show';
  }
}

// ── Confidence threshold slider ───────────────────────────────────────────────
if (threshSlider) {
  threshSlider.addEventListener('input', () => {
    confThreshold = parseFloat(threshSlider.value);
    if (threshLabel) threshLabel.textContent = `${Math.round(confThreshold * 100)}%`;
  });
}

// ── Helper handlers ────────────────────────────────────────────────────────
function handleLangChange() {
  currentLang = document.getElementById('lang-select').value;
  const tw = document.getElementById('trans-wrap');
  if (currentLang === 'en') tw.style.display = 'none';
  else tw.style.display = 'block';
  renderSentence();
}

window.openDrawer = function(id) {
  document.getElementById('drawer-overlay').classList.add('open');
  document.getElementById(id).classList.add('open');
};

window.closeAllDrawers = function() {
  document.getElementById('drawer-overlay').classList.remove('open');
  document.querySelectorAll('.drawer').forEach(d => d.classList.remove('open'));
};

function toggleRecording() {
  const lbl = document.getElementById('record-label');
  const val = lbl.value.trim().toUpperCase();
  if (!val) { showToast('Please enter a dynamic label (e.g. SWIPE)'); return; }
  lbl.value = val;
  if (!isRecordingSeq) {
    isRecordingSeq = true;
    sequenceBuffer = [];
    document.getElementById('btn-record').style.opacity = '0.5';
    showToast(`🔴 Recording starting... perform gesture`);
  }
}

// ── Keyboard shortcuts ────────────────────────────────────────────────────────
document.addEventListener('keydown', (e) => {
  // Don't trigger inside inputs
  if (['INPUT', 'TEXTAREA'].includes(e.target.tagName)) return;

  switch (e.key) {
    case ' ':
      e.preventDefault();
      manualSpace();
      break;
    case 'Backspace':
      e.preventDefault();
      manualBackspace();
      break;
    case 'Escape':
      clearAll();
      break;
    case 'Enter':
      e.preventDefault();
      speakSentence();
      break;
    case 'c':
    case 'C':
      if (e.ctrlKey || e.metaKey) break; // let browser copy
      copyToClipboard();
      break;
    case 's':
    case 'S':
      if (!e.ctrlKey && !e.metaKey) exportSession();
      break;
  }
});

// ── Toast helper ──────────────────────────────────────────────────────────────
let toastTimer;
function showToast(msg, duration = 2200) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), duration);
}

// ── Build alphabet reference grid ─────────────────────────────────────────────
function buildAlphabetGrid() {
  const grid    = document.getElementById('alphabet-grid');
  const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('').concat(['SPACE', 'DEL']);
  letters.forEach(l => {
    const cell = document.createElement('div');
    cell.className = 'alpha-cell';
    cell.id        = `cell-${l}`;
    cell.title     = l;
    const display  = l.length === 1 ? l : (l === 'SPACE' ? '⎵' : '⌫');
    const sub      = l === 'SPACE' ? 'SPACE' : (l === 'DEL' ? 'DEL' : '');
    cell.innerHTML = `${display}${sub ? `<span>${sub}</span>` : ''}`;
    grid.appendChild(cell);
  });
}

// ── Keyboard shortcut hints ───────────────────────────────────────────────────
function buildShortcutHints() {
  const container = document.getElementById('shortcut-hints');
  if (!container) return;
  const hints = [
    ['Space',     'Add space / confirm word'],
    ['Backspace', 'Delete last letter'],
    ['Enter',     'Speak sentence'],
    ['C',         'Copy to clipboard'],
    ['S',         'Export session'],
    ['Esc',       'Clear all'],
  ];
  hints.forEach(([key, desc]) => {
    const row = document.createElement('div');
    row.className = 'shortcut-row';
    row.innerHTML = `<kbd>${key}</kbd><span>${desc}</span>`;
    container.appendChild(row);
  });
}

// ── Init ──────────────────────────────────────────────────────────────────────
buildAlphabetGrid();
buildShortcutHints();
renderSentence();
