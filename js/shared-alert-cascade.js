/* ==========================================================================
   Kavach Shared Alert Cascade Component
   Full-screen blurred overlay, red-bordered card, pulsing icon.
   Identical markup/behavior is meant to be reused by every Kavach module
   (Extingo's fire alert, Rakshak's stranger/fall alert, etc.) so the alert
   *moment* looks and feels the same everywhere.
   ========================================================================== */

(function (global) {
  'use strict';

  let overlayEl = null;
  let ackCallback = null;

  function ensureOverlay() {
    if (overlayEl) return overlayEl;

    overlayEl = document.createElement('div');
    overlayEl.className = 'ext-alert-overlay';
    overlayEl.setAttribute('role', 'alertdialog');
    overlayEl.setAttribute('aria-modal', 'true');
    overlayEl.setAttribute('aria-labelledby', 'kavach-alert-title');
    overlayEl.setAttribute('aria-describedby', 'kavach-alert-detail');

    overlayEl.innerHTML = `
      <div class="ext-alert-card">
        <div class="ext-alert-icon" id="kavach-alert-icon" aria-hidden="true">⚠️</div>
        <h2 class="ext-alert-title" id="kavach-alert-title">ALERT</h2>
        <div class="ext-alert-detail" id="kavach-alert-detail"></div>
        <button type="button" class="ext-alert-ack" id="kavach-alert-ack">Acknowledge</button>
      </div>
    `;

    document.body.appendChild(overlayEl);

    overlayEl.querySelector('#kavach-alert-ack').addEventListener('click', function () {
      hideAlert();
      if (typeof ackCallback === 'function') ackCallback();
    });

    // Escape key also acknowledges, for keyboard users
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && overlayEl.classList.contains('is-visible')) {
        hideAlert();
        if (typeof ackCallback === 'function') ackCallback();
      }
    });

    return overlayEl;
  }

  /**
   * Show the shared Kavach alert overlay.
   * @param {Object} opts
   * @param {string} opts.icon        - emoji/icon shown pulsing at the top
   * @param {string} opts.title       - bold red title text
   * @param {string|HTMLElement} opts.detail - mono detail content (string or DOM node, e.g. to embed a snapshot thumbnail)
   * @param {Function} [opts.onAck]   - called when the user acknowledges the alert
   */
  function showAlert(opts) {
    const el = ensureOverlay();
    opts = opts || {};

    el.querySelector('#kavach-alert-icon').textContent = opts.icon || '⚠️';
    el.querySelector('#kavach-alert-title').textContent = opts.title || 'ALERT';

    const detailEl = el.querySelector('#kavach-alert-detail');
    detailEl.innerHTML = '';
    if (opts.detail instanceof HTMLElement) {
      detailEl.appendChild(opts.detail);
    } else {
      detailEl.textContent = opts.detail || '';
    }

    ackCallback = opts.onAck || null;

    el.classList.add('is-visible');
    // Move focus to the acknowledge button for keyboard/screen-reader users
    const ackBtn = el.querySelector('#kavach-alert-ack');
    window.setTimeout(function () { ackBtn.focus(); }, 50);
  }

  function hideAlert() {
    if (overlayEl) overlayEl.classList.remove('is-visible');
  }

  global.KavachAlert = {
    show: showAlert,
    hide: hideAlert
  };
})(window);
