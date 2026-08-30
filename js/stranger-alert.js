/* ==========================================================================
   Rakshak — Stranger Alert Demo
   Uses face-api.js (loaded locally, models served from ./models) to:
   1. Enroll known faces from webcam snapshots
   2. Continuously scan the live feed once armed
   3. Trigger the shared Kavach alert cascade on a sustained unknown face
   All face data lives only in page memory — nothing is persisted or sent
   anywhere, and it is gone the moment the page is refreshed or closed.
   ========================================================================== */

(function () {
  'use strict';

  const MODEL_URL = './models';
  const UNKNOWN_ALERT_DELAY_MS = 2000; // "more than ~2 seconds"
  const MATCH_DISTANCE_THRESHOLD = 0.55;
  const SCAN_INTERVAL_MS = 450;

  // ---- DOM refs ----
  const video = document.getElementById('video');
  const overlayCanvas = document.getElementById('overlay-canvas');
  const cameraPlaceholder = document.getElementById('camera-placeholder');
  const modelLoadNote = document.getElementById('model-load-note');

  const startCameraBtn = document.getElementById('start-camera-btn');
  const stopCameraBtn = document.getElementById('stop-camera-btn');
  const cameraPermissionHelp = document.getElementById('camera-permission-help');

  const statusReadout = document.getElementById('status-readout');
  const statusValue = document.getElementById('status-value');

  const armToggle = document.getElementById('arm-toggle');
  const armToggleLabel = document.getElementById('arm-toggle-label');
  const disarmResetBtn = document.getElementById('disarm-reset-btn');

  const enrollNameInput = document.getElementById('enroll-name');
  const captureSlotsEl = Array.from(document.querySelectorAll('.capture-slot'));
  const captureBtn = document.getElementById('capture-btn');
  const saveKnownBtn = document.getElementById('save-known-btn');
  const enrolledListEl = document.getElementById('enrolled-list');

  const actionLogEl = document.getElementById('action-log');

  // ---- state ----
  let modelsReady = false;
  let cameraOn = false;
  let armed = false;
  let scanTimer = null;

  let pendingCaptures = []; // { descriptor, thumbDataUrl }
  let enrolledPeople = [];  // { name, descriptors: [Float32Array], thumbDataUrl }
  let faceMatcher = null;

  let unknownSince = null;
  let alertActiveForStreak = false;

  // ==========================================================================
  // Model loading
  // ==========================================================================
  async function loadModels() {
    try {
      await Promise.all([
        faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
        faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
        faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL)
      ]);
      modelsReady = true;
      modelLoadNote.innerHTML = '✓ Detection models loaded';
      modelLoadNote.style.color = 'var(--teal)';
      startCameraBtn.disabled = false;
      addLog('info', 'Detection models loaded and ready.');
    } catch (err) {
      modelLoadNote.textContent = 'Failed to load detection models — see console.';
      console.error('Model load error:', err);
      addLog('info', 'Model loading failed. Check your connection to the models folder.');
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
      cameraPlaceholder.style.display = 'none';
      cameraPermissionHelp.classList.remove('is-visible');
      cameraOn = true;
      startCameraBtn.disabled = true;
      stopCameraBtn.disabled = false;
      captureBtn.disabled = false;
      armToggle.disabled = false;
      setStatus('disarmed', 'DISARMED');
      addLog('info', 'Camera started.');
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
    if (stream) {
      stream.getTracks().forEach(function (t) { t.stop(); });
    }
    video.srcObject = null;
    cameraOn = false;
    disarm();
    startCameraBtn.disabled = false;
    stopCameraBtn.disabled = true;
    captureBtn.disabled = true;
    armToggle.disabled = true;
    cameraPlaceholder.style.display = 'flex';
    cameraPlaceholder.innerHTML = '<span>📷</span><span>Camera is off. Click "Start Camera" to begin — you\'ll be asked for permission.</span>';
    setStatus('disarmed', 'CAMERA OFF');
    addLog('info', 'Camera stopped.');
  }

  // ==========================================================================
  // Status readout
  // ==========================================================================
  function setStatus(state, label) {
    statusReadout.dataset.state = state;
    statusValue.textContent = label;
  }

  // ==========================================================================
  // Enrollment
  // ==========================================================================
  function grabFrameCanvas() {
    const c = document.createElement('canvas');
    c.width = video.videoWidth || 480;
    c.height = video.videoHeight || 360;
    const ctx = c.getContext('2d');
    // mirror to match what the user sees
    ctx.translate(c.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, c.width, c.height);
    return c;
  }

  async function captureSnapshot() {
    if (!modelsReady || !cameraOn) return;
    if (pendingCaptures.length >= 3) {
      addLog('info', 'Already have 3 captures — save or clear the name field to start over.');
      return;
    }

    const frameCanvas = grabFrameCanvas();
    const detection = await faceapi
      .detectSingleFace(frameCanvas, new faceapi.TinyFaceDetectorOptions())
      .withFaceLandmarks()
      .withFaceDescriptor();

    if (!detection) {
      addLog('info', 'No face detected in that frame — try again facing the camera.');
      return;
    }

    const thumb = document.createElement('canvas');
    thumb.width = 120;
    thumb.height = 120;
    const box = detection.detection.box;
    const pad = box.width * 0.25;
    thumb.getContext('2d').drawImage(
      frameCanvas,
      Math.max(0, box.x - pad), Math.max(0, box.y - pad),
      box.width + pad * 2, box.height + pad * 2,
      0, 0, 120, 120
    );
    const thumbDataUrl = thumb.toDataURL('image/jpeg', 0.85);

    pendingCaptures.push({ descriptor: detection.descriptor, thumbDataUrl: thumbDataUrl });
    renderCaptureSlots();

    if (pendingCaptures.length >= 1) {
      saveKnownBtn.disabled = enrollNameInput.value.trim().length === 0;
    }
    addLog('info', 'Captured snapshot ' + pendingCaptures.length + ' of 3.');
  }

  function renderCaptureSlots() {
    captureSlotsEl.forEach(function (slot, i) {
      slot.innerHTML = '';
      if (pendingCaptures[i]) {
        const img = document.createElement('img');
        img.src = pendingCaptures[i].thumbDataUrl;
        img.alt = 'Captured face snapshot ' + (i + 1);
        slot.appendChild(img);
      } else {
        const span = document.createElement('span');
        span.className = 'capture-slot-empty';
        span.textContent = String(i + 1);
        slot.appendChild(span);
      }
    });
  }

  function saveKnownPerson() {
    const name = enrollNameInput.value.trim();
    if (!name || pendingCaptures.length === 0) return;

    const descriptors = pendingCaptures.map(function (c) { return c.descriptor; });
    enrolledPeople.push({
      name: name,
      descriptors: descriptors,
      thumbDataUrl: pendingCaptures[0].thumbDataUrl
    });

    rebuildFaceMatcher();
    renderEnrolledList();
    addLog('recognized', name + ' enrolled as a known person (' + descriptors.length + ' capture' + (descriptors.length > 1 ? 's' : '') + ').');

    // reset capture flow
    pendingCaptures = [];
    enrollNameInput.value = '';
    saveKnownBtn.disabled = true;
    renderCaptureSlots();
  }

  function removeEnrolledPerson(index) {
    const removed = enrolledPeople.splice(index, 1)[0];
    rebuildFaceMatcher();
    renderEnrolledList();
    if (removed) addLog('info', removed.name + ' removed from known people.');
  }

  function rebuildFaceMatcher() {
    if (enrolledPeople.length === 0) {
      faceMatcher = null;
      return;
    }
    const labeled = enrolledPeople.map(function (p) {
      return new faceapi.LabeledFaceDescriptors(p.name, p.descriptors);
    });
    faceMatcher = new faceapi.FaceMatcher(labeled, MATCH_DISTANCE_THRESHOLD);
  }

  function renderEnrolledList() {
    enrolledListEl.innerHTML = '';
    if (enrolledPeople.length === 0) {
      const li = document.createElement('li');
      li.className = 'enrolled-empty';
      li.textContent = 'No one enrolled yet.';
      enrolledListEl.appendChild(li);
      return;
    }
    enrolledPeople.forEach(function (p, i) {
      const li = document.createElement('li');
      li.className = 'enrolled-item';

      const img = document.createElement('img');
      img.className = 'enrolled-thumb';
      img.src = p.thumbDataUrl;
      img.alt = '';

      const nameSpan = document.createElement('span');
      nameSpan.className = 'enrolled-name';
      nameSpan.textContent = p.name;

      const countSpan = document.createElement('span');
      countSpan.className = 'enrolled-count';
      countSpan.textContent = p.descriptors.length + ' capture' + (p.descriptors.length > 1 ? 's' : '');

      const removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'enrolled-remove';
      removeBtn.textContent = 'Remove';
      removeBtn.addEventListener('click', function () { removeEnrolledPerson(i); });

      li.appendChild(img);
      li.appendChild(nameSpan);
      li.appendChild(countSpan);
      li.appendChild(removeBtn);
      enrolledListEl.appendChild(li);
    });
  }

  // ==========================================================================
  // Arm / disarm
  // ==========================================================================
  function arm() {
    if (!cameraOn || !modelsReady) return;
    armed = true;
    armToggle.dataset.active = 'true';
    armToggle.setAttribute('aria-pressed', 'true');
    armToggleLabel.textContent = 'ON';
    unknownSince = null;
    alertActiveForStreak = false;
    setStatus('scanning', 'SCANNING');
    addLog('info', enrolledPeople.length === 0
      ? 'System armed with no enrolled faces — every face will be treated as unknown.'
      : 'System armed. Scanning for unrecognized faces.');
    scanTimer = window.setInterval(scanFrame, SCAN_INTERVAL_MS);
  }

  function disarm() {
    armed = false;
    armToggle.dataset.active = 'false';
    armToggle.setAttribute('aria-pressed', 'false');
    armToggleLabel.textContent = 'OFF';
    if (scanTimer) { window.clearInterval(scanTimer); scanTimer = null; }
    unknownSince = null;
    alertActiveForStreak = false;
    clearOverlayCanvas();
    if (cameraOn) setStatus('disarmed', 'DISARMED');
    KavachAlert.hide();
  }

  function disarmAndReset() {
    disarm();
    addLog('info', 'System disarmed and detection state reset.');
  }

  // ==========================================================================
  // Scanning loop
  // ==========================================================================
  function clearOverlayCanvas() {
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  }

  async function scanFrame() {
    if (!armed || video.readyState < 2) return;

    if (overlayCanvas.width !== video.videoWidth) {
      overlayCanvas.width = video.videoWidth;
      overlayCanvas.height = video.videoHeight;
    }

    const detection = await faceapi
      .detectSingleFace(video, new faceapi.TinyFaceDetectorOptions())
      .withFaceLandmarks()
      .withFaceDescriptor();

    clearOverlayCanvas();

    if (!detection) {
      unknownSince = null;
      alertActiveForStreak = false;
      if (armed) setStatus('scanning', 'SCANNING');
      return;
    }

    drawBox(detection.detection.box, '#565f65');

    let label = 'unknown';
    if (faceMatcher) {
      const best = faceMatcher.findBestMatch(detection.descriptor);
      label = best.label;
    }

    if (label !== 'unknown') {
      unknownSince = null;
      alertActiveForStreak = false;
      setStatus('recognized', 'RECOGNIZED: ' + label.toUpperCase());
      drawBox(detection.detection.box, '#35e0c4');
      return;
    }

    // unknown face
    if (unknownSince === null) unknownSince = Date.now();
    const elapsed = Date.now() - unknownSince;
    drawBox(detection.detection.box, '#ff9d2e');

    if (elapsed < UNKNOWN_ALERT_DELAY_MS) {
      setStatus('pending', 'UNRECOGNIZED FACE — CONFIRMING…');
    } else if (!alertActiveForStreak) {
      alertActiveForStreak = true;
      triggerAlert(video);
    }
  }

  function drawBox(box, color) {
    const ctx = overlayCanvas.getContext('2d');
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(box.x, box.y, box.width, box.height);
  }

  // ==========================================================================
  // Alert triggering
  // ==========================================================================
  function triggerAlert(sourceVideo) {
    const frameCanvas = grabFrameCanvas();
    const snapshotDataUrl = frameCanvas.toDataURL('image/jpeg', 0.85);
    const now = new Date();
    const timeStr = now.toLocaleTimeString();

    setStatus('alert', 'ALERT — UNKNOWN PERSON');
    addLog('alert', 'Unknown person detected.', snapshotDataUrl, timeStr);

    const detailWrap = document.createElement('div');
    const img = document.createElement('img');
    img.src = snapshotDataUrl;
    img.alt = 'Snapshot of the unrecognized person';
    const timeLine = document.createElement('div');
    timeLine.textContent = 'Detected at ' + timeStr;
    detailWrap.appendChild(img);
    detailWrap.appendChild(timeLine);

    KavachAlert.show({
      icon: '🚨',
      title: 'ALERT — Unknown Person Detected',
      detail: detailWrap,
      onAck: function () {
        // resume scanning; require a fresh 2s streak to re-trigger
        unknownSince = null;
        alertActiveForStreak = false;
        if (armed) setStatus('scanning', 'SCANNING');
        addLog('info', 'Alert acknowledged.');
      }
    });
  }

  // ==========================================================================
  // Action log
  // ==========================================================================
  function addLog(type, text, thumbDataUrl, timeStr) {
    if (actionLogEl.querySelector('.log-empty')) {
      actionLogEl.innerHTML = '';
    }
    const li = document.createElement('li');
    li.className = 'log-item log-' + type;

    if (thumbDataUrl) {
      const img = document.createElement('img');
      img.className = 'log-thumb';
      img.src = thumbDataUrl;
      img.alt = '';
      li.appendChild(img);
    }

    const body = document.createElement('div');
    body.className = 'log-item-body';

    const textEl = document.createElement('span');
    textEl.className = 'log-item-text';
    textEl.textContent = text;

    const timeEl = document.createElement('span');
    timeEl.className = 'log-item-time';
    timeEl.textContent = timeStr || new Date().toLocaleTimeString();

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
  captureBtn.addEventListener('click', captureSnapshot);
  saveKnownBtn.addEventListener('click', saveKnownPerson);
  disarmResetBtn.addEventListener('click', disarmAndReset);

  enrollNameInput.addEventListener('input', function () {
    saveKnownBtn.disabled = !(enrollNameInput.value.trim().length > 0 && pendingCaptures.length > 0);
  });

  armToggle.addEventListener('click', function () {
    if (armToggle.disabled) return;
    if (armed) { disarm(); } else { arm(); }
  });

  window.addEventListener('beforeunload', function () {
    // face data is in-memory only; nothing to explicitly clear, but stop
    // the camera stream as good practice
    if (cameraOn) stopCamera();
  });

  loadModels();
})();
