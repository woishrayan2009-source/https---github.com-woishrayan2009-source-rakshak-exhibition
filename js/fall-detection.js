/* ==========================================================================
   Rakshak — Fall Detection Demo
   Uses a locally-hosted MoveNet SinglePose Lightning graph model (TFJS) to:
   1. Track 17 body keypoints per frame and draw a live skeleton overlay
   2. Watch the average shoulder/hip height for a rapid downward drop
      followed by staying low & still (distinguishing a fall from someone
      sitting or lying down deliberately, which happens more gradually)
   3. Run a cancellable countdown before firing the shared Kavach alert
   Note: this reimplements MoveNet's basic full-frame inference pass
   (resize + pad to 192x192) rather the official cropped/ROI-tracked
   pipeline — accurate enough for a single person facing the camera in a
   demo setting, at the cost of some robustness to fast lateral movement.
   ========================================================================== */

(function () {
  'use strict';

  const MODEL_PATH = './models-pose/movenet-lightning.json';
  const INPUT_SIZE = 192;
  const KEYPOINT_SCORE_THRESHOLD = 0.35;
  const SCAN_INTERVAL_MS = 120;

  // Fall heuristic tuning
  const DROP_WINDOW_MS = 500;      // window to look for a rapid drop
  const DROP_THRESHOLD = 0.16;     // fraction of frame height counted as "rapid"
  const STILLNESS_CHECK_MS = 2200; // how long the pose must stay low & still
  const STILLNESS_MOVEMENT_TOLERANCE = 0.05; // allowed wobble during stillness check
  const COUNTDOWN_SECONDS = 10;

  const BODY_PARTS = [
    'nose', 'leftEye', 'rightEye', 'leftEar', 'rightEar',
    'leftShoulder', 'rightShoulder', 'leftElbow', 'rightElbow',
    'leftWrist', 'rightWrist', 'leftHip', 'rightHip',
    'leftKnee', 'rightKnee', 'leftAnkle', 'rightAnkle'
  ];

  const SKELETON_EDGES = [
    ['leftShoulder', 'rightShoulder'], ['leftShoulder', 'leftElbow'], ['leftElbow', 'leftWrist'],
    ['rightShoulder', 'rightElbow'], ['rightElbow', 'rightWrist'],
    ['leftShoulder', 'leftHip'], ['rightShoulder', 'rightHip'], ['leftHip', 'rightHip'],
    ['leftHip', 'leftKnee'], ['leftKnee', 'leftAnkle'],
    ['rightHip', 'rightKnee'], ['rightKnee', 'rightAnkle'],
    ['nose', 'leftEye'], ['nose', 'rightEye'], ['leftEye', 'leftEar'], ['rightEye', 'rightEar']
  ];

  // ---- DOM refs ----
  const video = document.getElementById('video');
  const overlayCanvas = document.getElementById('overlay-canvas');
  const cameraPlaceholder = document.getElementById('camera-placeholder');
  const modelLoadNote = document.getElementById('model-load-note');

  const startCameraBtn = document.getElementById('start-camera-btn');
  const stopCameraBtn = document.getElementById('stop-camera-btn');
  const resetDemoBtn = document.getElementById('reset-demo-btn');
  const cameraPermissionHelp = document.getElementById('camera-permission-help');

  const statusReadout = document.getElementById('status-readout');
  const statusValue = document.getElementById('status-value');

  const countdownBanner = document.getElementById('countdown-banner');
  const countdownNumber = document.getElementById('countdown-number');
  const countdownRingFill = document.getElementById('countdown-ring-fill');
  const countdownSub = document.getElementById('countdown-sub');
  const countdownCancelBtn = document.getElementById('countdown-cancel-btn');

  const keypointReadout = document.getElementById('keypoint-readout');
  const actionLogEl = document.getElementById('action-log');

  // ---- state ----
  let model = null;
  let cameraOn = false;
  let scanTimer = null;

  // history of { t: timestamp, y: normalized avg hip/shoulder y (0..1) }
  let heightHistory = [];
  let phase = 'idle'; // idle | watching | confirming | countdown
  let confirmStartTime = null;
  let confirmBaselineY = null;
  let countdownTimer = null;
  let countdownRemaining = COUNTDOWN_SECONDS;

  const RING_CIRCUMFERENCE = 2 * Math.PI * 24;

  // ==========================================================================
  // Model loading
  // ==========================================================================
  async function loadModel() {
    try {
      await tf.ready();
      model = await tf.loadGraphModel(MODEL_PATH);
      modelLoadNote.innerHTML = '✓ MoveNet pose model loaded';
      modelLoadNote.style.color = 'var(--teal)';
      startCameraBtn.disabled = false;
      addLog('info', 'Pose model loaded and ready.');
    } catch (err) {
      modelLoadNote.textContent = 'Failed to load pose model — see console.';
      console.error('Model load error:', err);
      addLog('info', 'Model loading failed. Check your connection to the models-pose folder.');
    }
  }

  // ==========================================================================
  // Camera control
  // ==========================================================================
  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showCameraPermissionHelp('This browser does not support camera access (getUserMedia unavailable).');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 480, height: 360, facingMode: 'user' },
        audio: false
      });
      video.srcObject = stream;
      await video.play();
      cameraPlaceholder.style.display = 'none';
      cameraPermissionHelp.classList.remove('is-visible');
      cameraOn = true;
      startCameraBtn.disabled = true;
      stopCameraBtn.disabled = false;
      setPhase('watching');
      addLog('info', 'Camera started. Tracking pose.');
      scanTimer = window.setInterval(scanFrame, SCAN_INTERVAL_MS);
    } catch (err) {
      console.error('Camera error:', err);
      cameraPlaceholder.innerHTML = '<span>🚫</span><span>Camera permission denied or unavailable. Check your browser settings and reload.</span>';
      showCameraPermissionHelp();
      addLog('info', 'Camera permission was denied or unavailable.');
    }
  }

  function showCameraPermissionHelp(customMessage) {
    if (customMessage) {
      const strongEl = cameraPermissionHelp.querySelector('strong');
      if (strongEl) strongEl.textContent = customMessage;
    }
    cameraPermissionHelp.classList.add('is-visible');
    startCameraBtn.disabled = false;
  }

  function stopCamera() {
    const stream = video.srcObject;
    if (stream) stream.getTracks().forEach(function (t) { t.stop(); });
    video.srcObject = null;
    cameraOn = false;
    if (scanTimer) { window.clearInterval(scanTimer); scanTimer = null; }
    cancelCountdownIfActive();
    setPhase('idle');
    startCameraBtn.disabled = false;
    stopCameraBtn.disabled = true;
    cameraPlaceholder.style.display = 'flex';
    cameraPlaceholder.innerHTML = '<span>📷</span><span>Camera is off. Click "Start Camera" to begin — step back so your full upper body is visible.</span>';
    clearOverlayCanvas();
    heightHistory = [];
    keypointReadout.textContent = 'Start the camera to see live tracking confidence.';
    addLog('info', 'Camera stopped.');
  }

  function resetDemo() {
    cancelCountdownIfActive();
    heightHistory = [];
    confirmStartTime = null;
    confirmBaselineY = null;
    KavachAlert.hide();
    if (cameraOn) {
      setPhase('watching');
      addLog('info', 'Demo reset — tracking resumed.');
    } else {
      setPhase('idle');
      addLog('info', 'Demo reset.');
    }
  }

  // ==========================================================================
  // Status readout
  // ==========================================================================
  function setPhase(newPhase, label, cssState) {
    phase = newPhase;
    const map = {
      idle: { state: 'disarmed', label: 'IDLE' },
      watching: { state: 'scanning', label: 'WATCHING' },
      confirming: { state: 'pending', label: 'RAPID DROP — CONFIRMING…' },
      countdown: { state: 'alert', label: 'POSSIBLE FALL DETECTED' }
    };
    const cfg = map[newPhase] || { state: 'disarmed', label: newPhase };
    statusReadout.dataset.state = cssState || cfg.state;
    statusValue.textContent = label || cfg.label;
  }

  // ==========================================================================
  // Pose inference
  // ==========================================================================
  function preprocess(videoEl) {
    return tf.tidy(function () {
      const frame = tf.browser.fromPixels(videoEl); // [h, w, 3]
      const h = frame.shape[0];
      const w = frame.shape[1];
      const size = Math.min(h, w);
      const top = Math.floor((h - size) / 2);
      const left = Math.floor((w - size) / 2);
      const cropped = tf.slice(frame, [top, left, 0], [size, size, 3]);
      const resized = tf.image.resizeBilinear(cropped, [INPUT_SIZE, INPUT_SIZE]);
      const int32 = tf.cast(resized, 'int32');
      const batched = tf.expandDims(int32, 0);
      return { input: batched, cropSize: size, cropTop: top, cropLeft: left, frameW: w, frameH: h };
    });
  }

  async function scanFrame() {
    if (!model || video.readyState < 2) return;

    if (overlayCanvas.width !== video.videoWidth) {
      overlayCanvas.width = video.videoWidth;
      overlayCanvas.height = video.videoHeight;
    }

    let prep;
    let output;
    try {
      prep = preprocess(video);
      output = model.execute(prep.input);
    } catch (err) {
      console.error('Inference error:', err);
      if (prep) prep.input.dispose();
      return;
    }

    const data = await output.data(); // 51 floats: 17 x [y, x, score]
    output.dispose();
    prep.input.dispose();

    const keypoints = [];
    for (let i = 0; i < BODY_PARTS.length; i++) {
      const yRaw = data[i * 3];
      const xRaw = data[i * 3 + 1];
      const score = data[i * 3 + 2];
      // map back from the square crop into full-frame normalized coords
      const cropPxY = yRaw * prep.cropSize;
      const cropPxX = xRaw * prep.cropSize;
      const fullPxY = prep.cropTop + cropPxY;
      const fullPxX = prep.cropLeft + cropPxX;
      keypoints.push({
        name: BODY_PARTS[i],
        x: fullPxX / prep.frameW,
        y: fullPxY / prep.frameH,
        score: score
      });
    }

    drawSkeleton(keypoints, prep.frameW, prep.frameH);
    updateKeypointReadout(keypoints);
    evaluateFall(keypoints);
  }

  // ==========================================================================
  // Drawing
  // ==========================================================================
  function clearOverlayCanvas() {
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  }

  function findKp(keypoints, name) {
    return keypoints.find(function (k) { return k.name === name; });
  }

  function drawSkeleton(keypoints, frameW, frameH) {
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    const lineColor = phase === 'countdown' ? '#ff4757' : (phase === 'confirming' ? '#ff9d2e' : '#35e0c4');

    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 3;
    SKELETON_EDGES.forEach(function (edge) {
      const a = findKp(keypoints, edge[0]);
      const b = findKp(keypoints, edge[1]);
      if (a && b && a.score > KEYPOINT_SCORE_THRESHOLD && b.score > KEYPOINT_SCORE_THRESHOLD) {
        ctx.beginPath();
        ctx.moveTo(a.x * overlayCanvas.width, a.y * overlayCanvas.height);
        ctx.lineTo(b.x * overlayCanvas.width, b.y * overlayCanvas.height);
        ctx.stroke();
      }
    });

    ctx.fillStyle = '#ffcc4d';
    keypoints.forEach(function (k) {
      if (k.score > KEYPOINT_SCORE_THRESHOLD) {
        ctx.beginPath();
        ctx.arc(k.x * overlayCanvas.width, k.y * overlayCanvas.height, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  }

  function updateKeypointReadout(keypoints) {
    const core = ['leftShoulder', 'rightShoulder', 'leftHip', 'rightHip'];
    const lines = core.map(function (name) {
      const k = findKp(keypoints, name);
      const pct = k ? Math.round(k.score * 100) : 0;
      return name.padEnd(14, ' ') + pct + '%';
    });
    keypointReadout.textContent = lines.join('  ·  ');
  }

  // ==========================================================================
  // Fall heuristic
  // ==========================================================================
  function avgHeight(keypoints) {
    const names = ['leftShoulder', 'rightShoulder', 'leftHip', 'rightHip'];
    const pts = names.map(function (n) { return findKp(keypoints, n); })
      .filter(function (k) { return k && k.score > KEYPOINT_SCORE_THRESHOLD; });
    if (pts.length === 0) return null;
    const sum = pts.reduce(function (acc, k) { return acc + k.y; }, 0);
    return sum / pts.length;
  }

  function evaluateFall(keypoints) {
    if (phase === 'countdown') return; // already alerting, don't re-evaluate

    const now = Date.now();
    const y = avgHeight(keypoints);
    if (y === null) return;

    heightHistory.push({ t: now, y: y });
    // keep a rolling window of the last ~1.5s
    heightHistory = heightHistory.filter(function (p) { return now - p.t <= 1500; });

    if (phase === 'watching') {
      // look for a rapid downward displacement within DROP_WINDOW_MS
      const windowStart = heightHistory.find(function (p) { return now - p.t <= DROP_WINDOW_MS; });
      if (windowStart) {
        const delta = y - windowStart.y; // positive = moved down (y grows downward)
        if (delta > DROP_THRESHOLD) {
          setPhase('confirming');
          confirmStartTime = now;
          confirmBaselineY = y;
          addLog('info', 'Rapid downward movement detected — confirming stillness…');
        }
      }
      return;
    }

    if (phase === 'confirming') {
      const elapsed = now - confirmStartTime;
      const movedBackUp = confirmBaselineY - y > STILLNESS_MOVEMENT_TOLERANCE * 2;
      const wobble = Math.abs(y - confirmBaselineY);

      if (movedBackUp) {
        // person recovered / stood back up — false alarm, resume watching
        setPhase('watching');
        confirmStartTime = null;
        addLog('info', 'Pose recovered — not a fall.');
        return;
      }

      if (wobble > STILLNESS_MOVEMENT_TOLERANCE && (y < confirmBaselineY - STILLNESS_MOVEMENT_TOLERANCE)) {
        // significant upward movement mid-check also counts as recovery
        setPhase('watching');
        confirmStartTime = null;
        return;
      }

      if (elapsed >= STILLNESS_CHECK_MS) {
        startCountdown();
      }
      return;
    }
  }

  // ==========================================================================
  // Countdown before alert
  // ==========================================================================
  function startCountdown() {
    setPhase('countdown');
    countdownRemaining = COUNTDOWN_SECONDS;
    countdownBanner.classList.add('is-visible');
    updateCountdownUI();
    addLog('info', 'Possible fall detected — 10 second cancel window started.');

    countdownTimer = window.setInterval(function () {
      countdownRemaining -= 1;
      updateCountdownUI();
      if (countdownRemaining <= 0) {
        window.clearInterval(countdownTimer);
        countdownTimer = null;
        confirmFall();
      }
    }, 1000);
  }

  function updateCountdownUI() {
    countdownNumber.textContent = String(countdownRemaining);
    countdownSub.textContent = 'Alerting caregiver in ' + countdownRemaining + 's — tap Cancel if this is a false alarm';
    const fraction = countdownRemaining / COUNTDOWN_SECONDS;
    countdownRingFill.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - fraction));
  }

  function cancelCountdownIfActive() {
    if (countdownTimer) {
      window.clearInterval(countdownTimer);
      countdownTimer = null;
    }
    countdownBanner.classList.remove('is-visible');
    if (phase === 'countdown') {
      setPhase(cameraOn ? 'watching' : 'idle');
    }
  }

  function cancelFall() {
    cancelCountdownIfActive();
    heightHistory = [];
    confirmStartTime = null;
    addLog('recognized', 'False alarm cancelled by user.');
  }

  function confirmFall() {
    countdownBanner.classList.remove('is-visible');
    addLog('alert', 'Fall confirmed — alert cascade triggered.');

    const detailWrap = document.createElement('div');
    const timeLine = document.createElement('div');
    timeLine.textContent = 'Detected at ' + new Date().toLocaleTimeString();
    const subLine = document.createElement('div');
    subLine.textContent = 'No response to the 10-second cancel window.';
    detailWrap.appendChild(timeLine);
    detailWrap.appendChild(subLine);

    KavachAlert.show({
      icon: '🚑',
      title: 'Fall Confirmed',
      detail: detailWrap,
      onAck: function () {
        heightHistory = [];
        confirmStartTime = null;
        setPhase(cameraOn ? 'watching' : 'idle');
        addLog('info', 'Alert acknowledged. Resuming pose watch.');
      }
    });
  }

  // ==========================================================================
  // Action log
  // ==========================================================================
  function addLog(type, text) {
    if (actionLogEl.querySelector('.log-empty')) {
      actionLogEl.innerHTML = '';
    }
    const li = document.createElement('li');
    li.className = 'log-item log-' + type;

    const body = document.createElement('div');
    body.className = 'log-item-body';

    const textEl = document.createElement('span');
    textEl.className = 'log-item-text';
    textEl.textContent = text;

    const timeEl = document.createElement('span');
    timeEl.className = 'log-item-time';
    timeEl.textContent = new Date().toLocaleTimeString();

    body.appendChild(textEl);
    body.appendChild(timeEl);
    li.appendChild(body);

    actionLogEl.insertBefore(li, actionLogEl.firstChild);
  }

  // ==========================================================================
  // Wire up events
  // ==========================================================================
  startCameraBtn.addEventListener('click', startCamera);
  stopCameraBtn.addEventListener('click', stopCamera);
  resetDemoBtn.addEventListener('click', resetDemo);
  countdownCancelBtn.addEventListener('click', cancelFall);

  window.addEventListener('beforeunload', function () {
    if (cameraOn) stopCamera();
  });

  loadModel();
})();
