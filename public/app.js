'use strict';

/*
 * STRYX VOCAL REMOVER — client
 * Talks to the real backend: uploads the raw audio file, polls /api/jobs/:id for
 * true processing progress reported by the Demucs engine, then wires players and
 * download links to the generated stems.
 */

(function () {
  const ALLOWED_EXT = ['.mp3', '.wav', '.flac'];
  const MAX_UPLOAD_BYTES = 80 * 1024 * 1024;
  const MAX_DURATION_SEC = 60;

  const $ = (id) => document.getElementById(id);

  const els = {
    uploadView: $('uploadView'),
    processView: $('processView'),
    resultView: $('resultView'),
    dropzone: $('dropzone'),
    fileInput: $('fileInput'),
    filePick: $('filePick'),
    pickName: $('pickName'),
    pickMeta: $('pickMeta'),
    clearBtn: $('clearBtn'),
    uploadError: $('uploadError'),
    uploadErrorText: $('uploadErrorText'),
    startBtn: $('startBtn'),
    processBadge: $('processBadge'),
    processTitle: $('processTitle'),
    processFileMeta: $('processFileMeta'),
    progressStage: $('progressStage'),
    progressPct: $('progressPct'),
    progressBar: $('progressBar'),
    progressFill: $('progressFill'),
    progressDetail: $('progressDetail'),
    steps: $('steps'),
    processState: $('processState'),
    processElapsed: $('processElapsed'),
    resultMeta: $('resultMeta'),
    audioInstrumental: $('audioInstrumental'),
    audioVocals: $('audioVocals'),
    dlInstrumentalPrimary: $('dlInstrumentalPrimary'),
    dlInstrumentalPrimaryLabel: $('dlInstrumentalPrimaryLabel'),
    dlInstrumentalWav: $('dlInstrumentalWav'),
    instrumentalFiles: $('instrumentalFiles'),
    dlVocalsPrimary: $('dlVocalsPrimary'),
    dlVocalsPrimaryLabel: $('dlVocalsPrimaryLabel'),
    dlVocalsWav: $('dlVocalsWav'),
    vocalsFiles: $('vocalsFiles'),
    resetBtn: $('resetBtn'),
  };

  const state = {
    file: null,
    jobId: null,
    job: null,
    polling: false,
    pollTimer: null,
    elapsedTimer: null,
    startedAtLocal: 0,
    displayPct: 0,
    uploadPct: 0,
    uploading: false,
    pollErrors: 0,
  };

  /* ---------------------------------------------------------------- */
  /* Helpers                                                          */
  /* ---------------------------------------------------------------- */

  function fmtBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB'];
    let v = bytes;
    let i = 0;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
    return (v >= 100 ? Math.round(v) : v.toFixed(v >= 10 ? 1 : 2)) + ' ' + units[i];
  }

  function fmtTime(totalSec) {
    const s = Math.max(0, Math.round(totalSec || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return m > 0 ? m + ':' + String(r).padStart(2, '0') : s + 's';
  }

  function extOf(name) {
    const idx = String(name || '').lastIndexOf('.');
    return idx === -1 ? '' : String(name).slice(idx).toLowerCase();
  }

  function showView(name) {
    els.uploadView.classList.toggle('hidden', name !== 'upload');
    els.processView.classList.toggle('hidden', name !== 'process');
    els.resultView.classList.toggle('hidden', name !== 'result');
  }

  /* ---------------------------------------------------------------- */
  /* File selection                                                   */
  /* ---------------------------------------------------------------- */

  function showUploadError(message) {
    if (!message) {
      els.uploadError.classList.add('hidden');
      els.uploadErrorText.textContent = '';
      return;
    }
    els.uploadErrorText.textContent = message;
    els.uploadError.classList.remove('hidden');
  }

  function validateFile(file) {
    if (!file) return 'No file selected.';
    const ext = extOf(file.name);
    if (!ALLOWED_EXT.includes(ext)) {
      return 'Unsupported file type "' + (ext || 'unknown') + '". Please choose an MP3, WAV or FLAC audio file.';
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      return 'This file is ' + fmtBytes(file.size) + '. The maximum upload size is 80 MB — try a shorter track or lower bitrate.';
    }
    if (file.size < 128) {
      return 'This file is empty or too small to be audio.';
    }
    return null;
  }

  function selectFile(file) {
    showUploadError(null);
    const problem = validateFile(file);
    if (problem) {
      state.file = null;
      els.filePick.classList.add('hidden');
      els.startBtn.classList.add('hidden');
      showUploadError(problem);
      return;
    }
    state.file = file;
    const ext = extOf(file.name).slice(1).toUpperCase();
    els.pickName.textContent = file.name;
    els.pickMeta.textContent = ext + ' · ' + fmtBytes(file.size);
    els.filePick.classList.remove('hidden');
    els.startBtn.classList.remove('hidden');
    els.startBtn.disabled = false;
  }

  function clearFile() {
    state.file = null;
    els.fileInput.value = '';
    els.filePick.classList.add('hidden');
    els.startBtn.classList.add('hidden');
    showUploadError(null);
  }

  /* ---------------------------------------------------------------- */
  /* Processing UI                                                    */
  /* ---------------------------------------------------------------- */

  function setProgress(percent, stage, detail) {
    const pct = Math.max(0, Math.min(100, Number(percent) || 0));
    const target = Math.max(state.displayPct, pct);
    state.displayPct = target;
    const rounded = Math.round(target * 10) / 10;
    const shown = target >= 100 ? 100 : Math.floor(rounded);
    els.progressPct.textContent = shown + '%';
    els.progressBar.setAttribute('aria-valuenow', String(shown));
    els.progressFill.style.width = rounded + '%';
    if (stage) els.progressStage.textContent = stage;
    if (detail !== undefined) els.progressDetail.textContent = detail || '';
    els.progressBar.classList.toggle('complete', shown >= 100);
  }

  function setSteps(active) {
    const order = ['upload', 'decode', 'process', 'encode'];
    const activeIdx = order.indexOf(active);
    els.steps.querySelectorAll('.step').forEach((li) => {
      const idx = order.indexOf(li.getAttribute('data-step'));
      li.classList.toggle('done', activeIdx > idx);
      li.classList.toggle('active', activeIdx === idx);
      const num = li.querySelector('.step-num');
      if (num) num.textContent = activeIdx > idx ? '✓' : String(idx + 1);
    });
  }

  function setProcessMeta() {
    const file = state.file;
    if (file) {
      const ext = extOf(file.name).slice(1).toUpperCase();
      els.processFileMeta.textContent = file.name + ' · ' + ext + ' · ' + fmtBytes(file.size);
    } else {
      els.processFileMeta.textContent = '';
    }
  }

  function startElapsedTimer() {
    stopElapsedTimer();
    state.startedAtLocal = Date.now();
    const tick = () => {
      const sec = Math.floor((Date.now() - state.startedAtLocal) / 1000);
      els.processElapsed.textContent = 'Elapsed ' + fmtTime(sec);
    };
    tick();
    state.elapsedTimer = setInterval(tick, 1000);
  }

  function stopElapsedTimer() {
    if (state.elapsedTimer) {
      clearInterval(state.elapsedTimer);
      state.elapsedTimer = null;
    }
  }

  function showProcessView() {
    state.displayPct = 0;
    state.uploadPct = 0;
    showView('process');
    els.processBadge.textContent = '02 · Processing';
    els.processTitle.textContent = 'Separating your track';
    els.processState.textContent = 'Uploading';
    setProcessMeta();
    setProgress(0, 'Uploading your track', 'Sending your file to the server…');
    setSteps('upload');
    els.processElapsed.textContent = 'Elapsed 0s';
    startElapsedTimer();
    window.scrollTo({ top: Math.max(0, els.dropzone.getBoundingClientRect().top + window.scrollY - 160), behavior: 'smooth' });
  }

  function resetAll() {
    stopPolling();
    stopElapsedTimer();
    if (state.job) {
      try { els.audioInstrumental.pause(); els.audioVocals.pause(); } catch (_) { /* ignore */ }
    }
    state.jobId = null;
    state.job = null;
    state.file = null;
    state.displayPct = 0;
    state.pollErrors = 0;
    state.uploading = false;
    els.fileInput.value = '';
    els.filePick.classList.add('hidden');
    els.startBtn.classList.add('hidden');
    els.audioInstrumental.removeAttribute('src');
    els.audioVocals.removeAttribute('src');
    try { els.audioInstrumental.load(); els.audioVocals.load(); } catch (_) { /* ignore */ }
    showUploadError(null);
    showView('upload');
  }

  function failWith(message) {
    stopPolling();
    stopElapsedTimer();
    state.uploading = false;
    state.jobId = null;
    state.job = null;
    els.startBtn.disabled = false;
    showView('upload');
    if (state.file) {
      els.filePick.classList.remove('hidden');
      els.startBtn.classList.remove('hidden');
    }
    showUploadError(message || 'Something went wrong. Please try again.');
  }

  /* ---------------------------------------------------------------- */
  /* Upload + polling                                                 */
  /* ---------------------------------------------------------------- */

  function startJob() {
    const file = state.file;
    if (!file) return;
    showUploadError(null);
    stopPolling();
    state.jobId = null;
    state.job = null;
    state.pollErrors = 0;
    state.uploading = true;
    els.startBtn.disabled = true;

    showProcessView();

    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/jobs', true);
    xhr.setRequestHeader('X-File-Name', encodeURIComponent(file.name));
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.timeout = 0;

    xhr.upload.onprogress = (evt) => {
      if (!evt.lengthComputable) return;
      const frac = evt.total > 0 ? evt.loaded / evt.total : 0;
      state.uploadPct = Math.min(1, frac);
      const overall = Math.min(3.8, state.uploadPct * 3.8);
      setProgress(overall, 'Uploading your track', 'Uploaded ' + fmtBytes(evt.loaded) + ' of ' + fmtBytes(evt.total) + ' (' + Math.round(state.uploadPct * 100) + '%)');
    };

    xhr.onload = () => {
      if (xhr.status === 202) {
        let data = null;
        try { data = JSON.parse(xhr.responseText); } catch (_) { /* ignore */ }
        if (!data || !data.jobId) {
          failWith('The server returned an unexpected response. Please try again.');
          return;
        }
        state.uploading = false;
        state.uploadPct = 1;
        state.jobId = data.jobId;
        setProgress(3.8, 'Upload complete', 'Queued for separation');
        setSteps('decode');
        pollJob(data.jobId);
        return;
      }
      let message = '';
      try { message = JSON.parse(xhr.responseText).error || ''; } catch (_) { /* ignore */ }
      if (xhr.status === 413) message = message || 'File is too large. The maximum upload size is 80 MB.';
      else if (xhr.status === 415) message = message || 'Unsupported file. Please upload a real MP3, WAV or FLAC file.';
      else if (xhr.status === 429) message = message || 'The server is busy right now. Please try again in a few minutes.';
      else if (xhr.status === 503) message = message || 'The separation service is temporarily unavailable. Please try again shortly.';
      failWith(message || 'Upload failed (HTTP ' + xhr.status + '). Please try again.');
    };

    xhr.onerror = () => failWith('Upload failed: network error. Please check your connection and try again.');
    xhr.onabort = () => failWith('Upload was cancelled. Please try again.');
    xhr.send(file);
  }

  function stopPolling() {
    state.polling = false;
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function pollJob(jobId) {
    stopPolling();
    state.polling = true;

    const tick = async () => {
      if (!state.polling || state.jobId !== jobId) return;
      let job = null;
      try {
        const res = await fetch('/api/jobs/' + encodeURIComponent(jobId), { cache: 'no-store' });
        if (res.status === 404) {
          failWith('This job expired or the server restarted before it finished. Please upload the track again.');
          return;
        }
        if (!res.ok) throw new Error('HTTP ' + res.status);
        job = await res.json();
        state.pollErrors = 0;
      } catch (err) {
        state.pollErrors++;
        if (state.pollErrors >= 12) {
          failWith('Lost connection to the server while processing. Please check your connection and try again.');
          return;
        }
        els.processState.textContent = 'Reconnecting…';
        els.progressDetail.textContent = 'Connection hiccup — retrying… (' + state.pollErrors + '/12)';
        state.pollTimer = setTimeout(tick, 1500);
        return;
      }

      if (!state.polling || state.jobId !== jobId) return;
      state.job = job;
      renderJob(job);

      if (job.status === 'done') {
        stopPolling();
        stopElapsedTimer();
        renderResult(job);
        return;
      }
      if (job.status === 'error') {
        stopPolling();
        stopElapsedTimer();
        failWith(job.error || 'Vocal separation failed. Please try again.');
        return;
      }
      state.pollTimer = setTimeout(tick, 1000);
    };

    tick();
  }

  function renderJob(job) {
    setProcessMeta();
    const progress = Math.max(state.displayPct, Math.min(100, Number(job.progress) || 0));
    let stage = job.stage || 'Working';
    let detail = job.detail || '';

    if (job.status === 'queued') {
      setSteps('decode');
      els.processState.textContent = 'In queue';
      stage = 'Queued for the separation engine';
      detail = job.queuePosition > 1
        ? 'Waiting behind another track — position ' + job.queuePosition + ' in line. This page updates automatically.'
        : 'Waiting for the separation engine to pick up your track. This page updates automatically.';
    } else if (job.status === 'decoding') {
      setSteps('decode');
      els.processState.textContent = 'Decoding audio';
    } else if (job.status === 'processing') {
      setSteps('process');
      els.processState.textContent = 'Demucs AI working';
      if (detail) detail = detail + ' — CPU-only neural separation: roughly 12x the clip length on this server.';
    } else if (job.status === 'encoding') {
      setSteps('encode');
      els.processState.textContent = 'Encoding tracks';
    }

    setProgress(progress, stage, detail);

    if (job.durationSec) {
      detail = detail;
    }
    if (typeof job.elapsedSec === 'number') {
      // keep client timer as the live clock; sync display if it drifted far behind
      const local = Math.floor((Date.now() - state.startedAtLocal) / 1000);
      if (Math.abs(local - job.elapsedSec) > 4) {
        state.startedAtLocal = Date.now() - job.elapsedSec * 1000;
      }
    }
  }

  /* ---------------------------------------------------------------- */
  /* Result rendering                                                 */
  /* ---------------------------------------------------------------- */

  function wireStem(audioEl, primaryEl, primaryLabelEl, wavEl, filesEl, info, label) {
    if (!info || (!info.wav && !info.mp3)) {
      audioEl.removeAttribute('src');
      primaryEl.classList.add('hidden');
      wavEl.classList.add('hidden');
      filesEl.textContent = label + ' track is unavailable.';
      return;
    }
    const hasMp3 = !!info.mp3;
    const playSrc = hasMp3 ? info.mp3 : info.wav;
    audioEl.src = playSrc;

    primaryEl.classList.remove('hidden');
    primaryEl.classList.toggle('hidden', false);
    primaryEl.href = (hasMp3 ? info.mp3 : info.wav) + '?download=1';
    primaryLabelEl.textContent = hasMp3 ? 'Download MP3' : 'Download WAV';

    if (hasMp3 && info.wav) {
      wavEl.classList.remove('hidden');
      wavEl.href = info.wav + '?download=1';
    } else {
      wavEl.classList.add('hidden');
    }

    const parts = [];
    if (info.mp3) parts.push('MP3 256 kbps · ' + fmtBytes(info.mp3Bytes));
    if (info.wav) parts.push('WAV lossless 16-bit · ' + fmtBytes(info.wavBytes));
    filesEl.textContent = parts.join('  ·  ') || 'Ready';
  }

  function renderResult(job) {
    const files = job.files || {};
    const metaParts = [];
    if (job.filename) metaParts.push(job.filename);
    if (job.durationSec) metaParts.push('length ' + fmtTime(job.durationSec));
    if (typeof job.elapsedSec === 'number') metaParts.push('separated in ' + fmtTime(job.elapsedSec));
    els.resultMeta.textContent = metaParts.join('  ·  ');

    wireStem(els.audioInstrumental, els.dlInstrumentalPrimary, els.dlInstrumentalPrimaryLabel, els.dlInstrumentalWav, els.instrumentalFiles, files.instrumental, 'Instrumental');
    wireStem(els.audioVocals, els.dlVocalsPrimary, els.dlVocalsPrimaryLabel, els.dlVocalsWav, els.vocalsFiles, files.vocals, 'Vocals');

    showView('result');
    try {
      els.resultView.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (_) { /* ignore */ }
  }

  /* ---------------------------------------------------------------- */
  /* Event wiring                                                     */
  /* ---------------------------------------------------------------- */

  els.dropzone.addEventListener('click', () => els.fileInput.click());
  els.dropzone.addEventListener('keydown', (evt) => {
    if (evt.key === 'Enter' || evt.key === ' ') {
      evt.preventDefault();
      els.fileInput.click();
    }
  });
  els.fileInput.addEventListener('change', () => {
    const f = els.fileInput.files && els.fileInput.files[0];
    if (f) selectFile(f);
  });

  ['dragenter', 'dragover'].forEach((name) => {
    els.dropzone.addEventListener(name, (evt) => {
      evt.preventDefault();
      evt.stopPropagation();
      els.dropzone.classList.add('dragover');
    });
  });
  ['dragleave', 'dragend'].forEach((name) => {
    els.dropzone.addEventListener(name, (evt) => {
      evt.preventDefault();
      evt.stopPropagation();
      els.dropzone.classList.remove('dragover');
    });
  });
  els.dropzone.addEventListener('drop', (evt) => {
    evt.preventDefault();
    evt.stopPropagation();
    els.dropzone.classList.remove('dragover');
    const files = evt.dataTransfer && evt.dataTransfer.files;
    if (files && files.length > 0) {
      selectFile(files[0]);
    }
  });
  // Prevent the browser from navigating away when a file is dropped outside the zone.
  window.addEventListener('dragover', (evt) => evt.preventDefault());
  window.addEventListener('drop', (evt) => evt.preventDefault());

  els.clearBtn.addEventListener('click', clearFile);
  els.startBtn.addEventListener('click', startJob);
  els.resetBtn.addEventListener('click', resetAll);

  window.addEventListener('beforeunload', (evt) => {
    const busy = state.uploading || (state.polling && state.job && state.job.status !== 'error');
    if (busy) {
      evt.preventDefault();
      evt.returnValue = '';
    }
  });

  showView('upload');
  setSteps('upload');
})();
