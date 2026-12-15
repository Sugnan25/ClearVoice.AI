(function () {
  // 1. Register Service Worker for PWA installability & offline studio
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('/sw.js').catch(() => {});
    });
  }

  // 2. Offline / Online connectivity banner
  const offlineBanner = document.getElementById('offline-banner');
  function syncOnlineBanner() {
    if (!offlineBanner) return;
    if (navigator.onLine) {
      offlineBanner.classList.add('hidden');
    } else {
      offlineBanner.classList.remove('hidden');
    }
  }
  window.addEventListener('online', syncOnlineBanner);
  window.addEventListener('offline', syncOnlineBanner);
  syncOnlineBanner();

  // 3. Toast helper
  const toastContainer = document.getElementById('toast-container');
  function showToast(message, type = 'info') {
    if (!toastContainer || !message) return;
    const el = document.createElement('div');
    el.className = 'toast' + (type === 'error' ? ' toast-error' : type === 'ok' ? ' toast-ok' : '');
    el.setAttribute('role', 'status');
    el.textContent = message;
    toastContainer.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 4500);
  }
  window.clearvoiceToast = showToast;

  const initialToast = document.body.dataset.toast;
  if (initialToast) showToast(initialToast, 'ok');
  const initialError = document.body.dataset.error;
  if (initialError) showToast(initialError, 'error');

  // 4. Light / Dark theme toggle
  const themeBtn = document.getElementById('theme-toggle-btn');
  function updateThemeButtonLabel() {
    if (!themeBtn) return;
    const current = document.documentElement.getAttribute('data-theme') || 'dark';
    const labelEl = themeBtn.querySelector('.theme-label');
    if (labelEl) labelEl.textContent = current === 'dark' ? 'Light' : 'Dark';
  }
  if (themeBtn) {
    updateThemeButtonLabel();
    themeBtn.addEventListener('click', () => {
      const current = document.documentElement.getAttribute('data-theme') || 'dark';
      const next = current === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try {
        localStorage.setItem('clearvoice-theme', next);
      } catch {
        // ignore storage errors
      }
      updateThemeButtonLabel();
    });
  }

  // 5. In-App PWA Install Prompt + Mobile App Sheet
  let deferredPrompt = null;
  const isStandalone =
    window.matchMedia('(display-mode: standalone)').matches ||
    window.navigator.standalone === true;
  const isIOS = /iphone|ipad|ipod/i.test(window.navigator.userAgent);

  const installBtn = document.getElementById('pwa-install-btn');
  const mobileGetAppTab = document.getElementById('mobile-get-app-tab');
  const installModal = document.getElementById('ios-install-modal');
  const installModalClose = document.getElementById('ios-install-close');
  const installModalNativeBtn = document.getElementById('modal-native-install-btn');
  const installGuideText = document.getElementById('install-guide-text');

  function updateInstallButtons() {
    if (isStandalone && installBtn) {
      installBtn.classList.add('hidden');
    }
    if (installModalNativeBtn) {
      installModalNativeBtn.classList.toggle('hidden', !deferredPrompt);
    }
  }

  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredPrompt = e;
    updateInstallButtons();
  });

  window.addEventListener('appinstalled', () => {
    deferredPrompt = null;
    if (installBtn) installBtn.classList.add('hidden');
    if (installModal) installModal.classList.add('hidden');
    showToast('ClearVoice AI installed on your device!', 'ok');
  });

  async function triggerInstallOrGuide() {
    if (deferredPrompt) {
      await deferredPrompt.prompt();
      const choice = await deferredPrompt.userChoice;
      if (choice.outcome === 'accepted') {
        deferredPrompt = null;
        updateInstallButtons();
      }
      return;
    }
    if (installModal) {
      if (installGuideText) {
        if (isIOS) {
          installGuideText.innerHTML =
            '<strong>On iPhone / iPad (Safari):</strong><br/>1. Tap the <strong>Share</strong> icon in Safari.<br/>2. Scroll down and tap <strong>Add to Home Screen</strong>.<br/><br/>Or download the offline app folder below.';
        } else {
          installGuideText.innerHTML =
            '<strong>Install directly on Mobile or Desktop:</strong><br/>• In Chrome/Edge menu, tap <strong>Install app</strong> / <strong>Add to Home screen</strong>.<br/>• Or tap below to download the self-contained <strong>ClearVoice-AI-App.zip</strong> folder (runs offline with zero deployment).';
        }
      }
      installModal.classList.remove('hidden');
    }
  }

  if (installBtn) installBtn.addEventListener('click', triggerInstallOrGuide);
  if (mobileGetAppTab) mobileGetAppTab.addEventListener('click', triggerInstallOrGuide);
  if (installModalNativeBtn) {
    installModalNativeBtn.addEventListener('click', async () => {
      if (deferredPrompt) {
        await deferredPrompt.prompt();
        deferredPrompt = null;
        updateInstallButtons();
      }
    });
  }
  if (installModalClose && installModal) {
    installModalClose.addEventListener('click', () => installModal.classList.add('hidden'));
    installModal.addEventListener('click', (e) => {
      if (e.target === installModal) installModal.classList.add('hidden');
    });
  }
  updateInstallButtons();

  // 6. Shared Confirmation Modal (replaces native window.confirm)
  const confirmModal = document.getElementById('confirm-modal');
  const confirmTitle = document.getElementById('confirm-modal-title');
  const confirmMessage = document.getElementById('confirm-modal-message');
  const confirmOk = document.getElementById('confirm-modal-ok');
  const confirmCancel = document.getElementById('confirm-modal-cancel');
  let pendingForm = null;

  document.addEventListener('submit', (e) => {
    const form = e.target;
    if (!(form instanceof HTMLFormElement)) return;
    const msg = form.dataset.confirm;
    if (!msg) return;
    if (form.dataset.confirmed === '1') {
      form.dataset.confirmed = '';
      return;
    }
    e.preventDefault();
    pendingForm = form;
    if (confirmTitle) confirmTitle.textContent = form.dataset.confirmTitle || 'Confirm Action';
    if (confirmMessage) confirmMessage.textContent = msg;
    if (confirmModal) confirmModal.classList.remove('hidden');
  });

  if (confirmCancel && confirmModal) {
    confirmCancel.addEventListener('click', () => {
      pendingForm = null;
      confirmModal.classList.add('hidden');
    });
  }
  if (confirmOk && confirmModal) {
    confirmOk.addEventListener('click', () => {
      confirmModal.classList.add('hidden');
      if (pendingForm) {
        pendingForm.dataset.confirmed = '1';
        pendingForm.submit();
        pendingForm = null;
      }
    });
  }

  // 7. Desktop Alerts when a job finishes (cross-page tracker, localStorage 'clearvoice-notify')
  const bellBtn = document.getElementById('notify-bell-btn');
  const NOTIFY_KEY = 'clearvoice-notify';
  const STOPPED_SELF_KEY = 'clearvoice-stopped-ids';
  const NOTIFIED_TAG_KEY = 'clearvoice-notified-ids';

  function getJsonSet(key) {
    try {
      return new Set(JSON.parse(localStorage.getItem(key) || '[]'));
    } catch {
      return new Set();
    }
  }
  function saveJsonSet(key, set) {
    try {
      localStorage.setItem(key, JSON.stringify(Array.from(set).slice(-50)));
    } catch {
      // ignore
    }
  }

  function isNotifyEnabled() {
    try {
      return (
        localStorage.getItem(NOTIFY_KEY) === '1' &&
        'Notification' in window &&
        Notification.permission === 'granted'
      );
    } catch {
      return false;
    }
  }

  function refreshBellUi() {
    if (!bellBtn) return;
    if (!('Notification' in window)) {
      bellBtn.title = 'Desktop notifications are not supported in this browser';
      return;
    }
    if (Notification.permission === 'denied') {
      bellBtn.classList.remove('active');
      bellBtn.title = 'Notifications are blocked in your browser site settings';
      return;
    }
    const enabled = isNotifyEnabled();
    bellBtn.classList.toggle('active', enabled);
    bellBtn.title = enabled
      ? 'Job completion alerts enabled (click to disable)'
      : 'Enable alert when background enhancement finishes';
  }

  if (bellBtn) {
    refreshBellUi();
    bellBtn.addEventListener('click', async () => {
      if (!('Notification' in window)) {
        showToast('Desktop alerts are not supported on this browser.', 'error');
        return;
      }
      if (Notification.permission === 'denied') {
        showToast('Notifications are blocked in browser site settings.', 'error');
        return;
      }
      if (isNotifyEnabled()) {
        localStorage.setItem(NOTIFY_KEY, '0');
        refreshBellUi();
        showToast('Finish alerts turned off.');
        return;
      }
      const perm = await Notification.requestPermission();
      if (perm === 'granted') {
        localStorage.setItem(NOTIFY_KEY, '1');
        refreshBellUi();
        showToast('You will receive an alert when a recording finishes.', 'ok');
      } else {
        refreshBellUi();
        showToast('Notification permission was not granted.', 'error');
      }
    });
  }

  // Mark jobs stopped by the user so alerts stay silent for self-stopped jobs
  document.addEventListener('submit', (e) => {
    const form = e.target;
    if (form instanceof HTMLFormElement && form.dataset.stopTaskId) {
      const stopped = getJsonSet(STOPPED_SELF_KEY);
      stopped.add(form.dataset.stopTaskId);
      saveJsonSet(STOPPED_SELF_KEY, stopped);
    }
  });

  // Track active jobs across pages and check outcome when a job leaves the active list
  let trackedActiveIds = new Set();
  async function pollActiveJobsForAlerts() {
    try {
      const res = await fetch('/api/tasks/active/', { headers: { Accept: 'application/json' } });
      if (!res.ok) return;
      const data = await res.json();
      const currentIds = new Set((data.tasks || []).map((t) => t.id));

      for (const prevId of trackedActiveIds) {
        if (!currentIds.has(prevId)) {
          const stRes = await fetch(`/api/tasks/${encodeURIComponent(prevId)}/status/`);
          if (!stRes.ok) continue;
          const task = await stRes.json();
          const selfStopped = getJsonSet(STOPPED_SELF_KEY);
          const notified = getJsonSet(NOTIFIED_TAG_KEY);

          if (task.status === 'STOPPED' || selfStopped.has(task.id)) continue;
          if (notified.has(task.id)) continue;

          if (task.status === 'COMPLETED' || task.status === 'FAILED') {
            notified.add(task.id);
            saveJsonSet(NOTIFIED_TAG_KEY, notified);

            if (isNotifyEnabled()) {
              const title =
                task.status === 'COMPLETED'
                  ? `Ready: ${task.title}`
                  : `Enhancement failed: ${task.title}`;
              const body =
                task.status === 'COMPLETED'
                  ? 'Tap to hear the before/after comparison.'
                  : task.error_message || 'Tap to view details and retry.';
              const n = new Notification(title, {
                body,
                icon: '/pwa-192x192.png',
                tag: `clearvoice-${task.id}`,
              });
              n.onclick = () => {
                window.focus();
                window.location.href =
                  task.status === 'COMPLETED' ? task.result_url : task.processing_url;
              };
            }
          }
        }
      }
      trackedActiveIds = currentIds;
    } catch {
      // ignore offline polling errors
    }
  }

  pollActiveJobsForAlerts();
  setInterval(pollActiveJobsForAlerts, 3500);
})();
