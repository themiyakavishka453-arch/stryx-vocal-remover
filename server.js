'use strict';

/*
 * STRYX VOCAL REMOVER — server
 *
 * Real vocal separation pipeline (no simulation):
 *   1. Client uploads MP3 / WAV / FLAC as a raw request body.
 *   2. FFmpeg decodes it to 44.1 kHz stereo 16-bit WAV.
 *   3. The bundled Demucs v4 (htdemucs) C++ engine (engine/bin/engine-*) runs
 *      real neural inference and writes instrumental.wav + vocals.wav.
 *   4. FFmpeg encodes 256 kbps MP3 versions for fast playback.
 *   5. Client polls /api/jobs/:id for real progress and downloads the stems.
 */

const http = require('http');
const fs = require('fs');
const fsp = fs.promises;
const path = require('path');
const os = require('os');
const { spawn } = require('child_process');
const { randomUUID } = require('crypto');
const { once } = require('events');
const { finished } = require('stream/promises');

const ROOT = __dirname;
const PORT = parseInt(process.env.PORT || '3000', 10);
const HOST = process.env.HOST || '0.0.0.0';
const PUBLIC_DIR = path.join(ROOT, 'public');
const DATA_DIR = process.env.STRYX_DATA_DIR || path.join(os.tmpdir(), 'stryx-data');
const JOBS_DIR = path.join(DATA_DIR, 'jobs');
const FFMPEG = process.env.STRYX_FFMPEG || 'ffmpeg';

const MAX_UPLOAD_BYTES = 80 * 1024 * 1024; // 80 MB
const MAX_DURATION_SEC = parseInt(process.env.STRYX_MAX_DURATION_SEC || '60', 10); // 60 s default keeps CPU/RAM inside the 1 GB / 1 vCPU hosting limit
const MIN_DURATION_SEC = 0.5;
const MAX_QUEUE = 4; // waiting jobs allowed before returning 429
const JOB_TTL_MS = 30 * 60 * 1000; // finished jobs are removed after 30 minutes
const MAX_KEPT_JOBS = 6;
const SAMPLE_RATE = 44100;
const MAX_ENGINE_LOG = 6000;

const startedAtServer = Date.now();
let shuttingDown = false;
let processing = false;
let currentChild = null;
const jobs = new Map();
const queue = [];

/* ------------------------------------------------------------------ */
/* Environment discovery                                              */
/* ------------------------------------------------------------------ */

function resolveModelPath() {
  const candidates = [];
  if (process.env.STRYX_MODEL_PATH) candidates.push(process.env.STRYX_MODEL_PATH);
  candidates.push(path.join(ROOT, 'model', 'ggml-model-htdemucs-4s-f16.bin'));
  candidates.push('/tmp/ggml-model-htdemucs-4s-f16.bin');
  for (const c of candidates) {
    try {
      const st = fs.statSync(c);
      if (st.isFile() && st.size > 1024 * 1024) return c;
    } catch (_) { /* not present */ }
  }
  return candidates[0];
}

function detectEngine() {
  if (process.env.STRYX_ENGINE_PATH) {
    return { path: process.env.STRYX_ENGINE_PATH, variant: 'custom' };
  }
  if (process.arch !== 'x64') {
    return { path: null, variant: 'unsupported', reason: 'CPU architecture ' + process.arch + ' is not supported by the bundled engine.' };
  }
  const dir = path.join(ROOT, 'engine', 'bin');
  const avx2Path = path.join(dir, 'engine-avx2');
  const basePath = path.join(dir, 'engine-baseline');
  let flags = '';
  try { flags = fs.readFileSync('/proc/cpuinfo', 'utf8'); } catch (_) { /* ignore */ }
  const hasAvx2 = /(^|\s)avx2(\s|$)/m.test(flags) && /(^|\s)fma(\s|$)/m.test(flags);
  if (hasAvx2 && fs.existsSync(avx2Path)) return { path: avx2Path, variant: 'avx2' };
  if (fs.existsSync(basePath)) return { path: basePath, variant: 'baseline' };
  if (fs.existsSync(avx2Path)) return { path: avx2Path, variant: 'avx2' };
  return { path: null, variant: 'missing', reason: 'No separation engine binary found in engine/bin.' };
}

const modelPath = resolveModelPath();
let modelInfo = { path: modelPath, available: false };
try {
  const st = fs.statSync(modelPath);
  modelInfo.available = st.isFile() && st.size > 1024 * 1024;
} catch (_) { /* missing */ }
const engineInfo = detectEngine();

/* ------------------------------------------------------------------ */
/* Small helpers                                                      */
/* ------------------------------------------------------------------ */

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

function shortErr(s) {
  const text = String(s || '').trim();
  if (!text) return '';
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const last = lines.slice(-1)[0] || '';
  return last.length > 240 ? last.slice(0, 237) + '...' : last;
}

function fmtDuration(sec) {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  if (m === 0) return r + 's';
  return m + 'm ' + String(r).padStart(2, '0') + 's';
}

function setCommonHeaders(res) {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader(
    'Content-Security-Policy',
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; " +
    "media-src 'self'; connect-src 'self'; font-src 'self'; object-src 'none'; " +
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
  );
}

function json(res, status, obj, extraHeaders) {
  const body = JSON.stringify(obj);
  res.writeHead(status, Object.assign({
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store',
  }, extraHeaders || {}));
  res.end(body);
}

/* Maps raw Demucs engine step names to clear, truthful stage labels. */
function friendlyStage(raw) {
  const msg = String(raw || '').trim();
  let m;
  if ((m = /^Reading audio/i.exec(msg))) return 'Warming up the separation engine';
  if (/^Loading Demucs model/i.test(msg)) return 'Loading the Demucs v4 (htdemucs) model';
  if (/^Running Demucs neural separation/i.test(msg)) return 'Running Demucs vocal separation';
  if (/^Time encoder (\d+)/i.test(msg)) {
    m = /^Time encoder (\d+)/i.exec(msg);
    return 'Analyzing time-domain structure (encoder ' + (Number(m[1]) + 1) + '/4)';
  }
  if ((m = /^Freq encoder (\d+)/i.exec(msg))) {
    return 'Analyzing frequency structure (encoder ' + (Number(m[1]) + 1) + '/4)';
  }
  if ((m = /^Freq \(crosstransformer\): layer (\d+)/i.exec(msg))) {
    return 'Isolating vocals from music — spectral transformer layer ' + (Number(m[1]) + 1) + '/5';
  }
  if ((m = /^Time \(crosstransformer\): layer (\d+)/i.exec(msg))) {
    return 'Isolating vocals from music — temporal transformer layer ' + (Number(m[1]) + 1) + '/5';
  }
  if ((m = /^Freq: decoder (\d+)/i.exec(msg))) {
    return 'Reconstructing instrumental & vocals — spectral decoder ' + (Number(m[1]) + 1) + '/4';
  }
  if ((m = /^Time: decoder (\d+)/i.exec(msg))) {
    return 'Reconstructing instrumental & vocals — temporal decoder ' + (Number(m[1]) + 1) + '/4';
  }
  if (/normaliz/i.test(msg)) return 'Normalizing signal data';
  if (/^Writing separated tracks/i.test(msg)) return 'Rendering isolated tracks';
  if (/^Separation complete/i.test(msg)) return 'Separation complete';
  if (!msg) return 'Separating stems';
  return 'Separating stems — ' + msg;
}

/* ------------------------------------------------------------------ */
/* Job lifecycle                                                      */
/* ------------------------------------------------------------------ */

function stemsSnapshot(job) {
  const out = {};
  for (const stem of ['instrumental', 'vocals']) {
    const wavPath = path.join(job.stemsDir, stem + '.wav');
    const mp3Path = path.join(job.stemsDir, stem + '.mp3');
    const wavStat = safeStat(wavPath);
    const mp3Stat = safeStat(mp3Path);
    out[stem] = {
      wav: wavStat ? '/api/jobs/' + job.id + '/files/' + stem + '.wav' : null,
      wavBytes: wavStat ? wavStat.size : 0,
      mp3: mp3Stat ? '/api/jobs/' + job.id + '/files/' + stem + '.mp3' : null,
      mp3Bytes: mp3Stat ? mp3Stat.size : 0,
    };
  }
  return out;
}

function safeStat(p) {
  try { const st = fs.statSync(p); return st.isFile() ? st : null; } catch (_) { return null; }
}

function jobElapsedSec(job) {
  if (!job.startedAt) return 0;
  const end = job.finishedAt || Date.now();
  return Math.max(0, Math.round((end - job.startedAt) / 1000));
}

function snapshot(job) {
  return {
    id: job.id,
    status: job.status,
    progress: Math.round(clamp(job.progress, 0, 100) * 10) / 10,
    stage: job.stage,
    detail: job.detail,
    error: job.error || null,
    filename: job.originalName,
    size: job.size,
    durationSec: job.durationSec || null,
    queuePosition: job.status === 'queued' ? Math.max(1, queue.indexOf(job) + 1) : 0,
    elapsedSec: jobElapsedSec(job),
    files: job.status === 'done' ? (job.files || stemsSnapshot(job)) : null,
    createdAt: job.createdAt,
  };
}

function scheduleCleanup(job) {
  if (job.cleanupTimer) clearTimeout(job.cleanupTimer);
  job.cleanupTimer = setTimeout(() => {
    destroyJob(job);
  }, JOB_TTL_MS);
  if (typeof job.cleanupTimer.unref === 'function') job.cleanupTimer.unref();
}

function destroyJob(job) {
  if (!jobs.has(job.id)) return;
  jobs.delete(job.id);
  if (job.cleanupTimer) clearTimeout(job.cleanupTimer);
  fsp.rm(job.jobDir, { recursive: true, force: true }).catch(() => {});
}

function pruneJobs() {
  const finished = Array.from(jobs.values())
    .filter((j) => j.status === 'done' || j.status === 'error')
    .sort((a, b) => (a.finishedAt || a.createdAt) - (b.finishedAt || b.createdAt));
  while (jobs.size > MAX_KEPT_JOBS && finished.length > 0) {
    const oldest = finished.shift();
    destroyJob(oldest);
  }
}

function failJob(job, message) {
  if (job.status === 'error' || job.status === 'done') return;
  job.status = 'error';
  job.error = String(message || 'Unexpected server error.');
  job.stage = 'Separation failed';
  job.detail = null;
  job.files = null;
  job.finishedAt = Date.now();
  job.progress = clamp(job.progress, 0, 99);
  fsp.rm(job.jobDir, { recursive: true, force: true }).catch(() => {});
  scheduleCleanup(job);
}

/* ------------------------------------------------------------------ */
/* Child process helpers                                              */
/* ------------------------------------------------------------------ */

function runCapture(cmd, args, timeoutMs) {
  return new Promise((resolve) => {
    let child;
    try {
      child = spawn(cmd, args, { stdio: ['ignore', 'ignore', 'pipe'] });
    } catch (err) {
      resolve({ code: -1, stderr: err.message });
      return;
    }
    let stderr = '';
    let settled = false;
    const timer = setTimeout(() => {
      try { child.kill('SIGKILL'); } catch (_) { /* ignore */ }
    }, timeoutMs);
    if (typeof timer.unref === 'function') timer.unref();
    child.stderr.on('data', (d) => {
      if (stderr.length < MAX_ENGINE_LOG) stderr += d.toString();
    });
    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({ code: -1, stderr: stderr + ' ' + err.message });
    });
    child.on('close', (code, signal) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({ code: code == null ? -1 : code, signal, stderr });
    });
  });
}

function runEngine(job) {
  return new Promise((resolve) => {
    let child;
    try {
      child = spawn(engineInfo.path, [modelPath, job.decodedPath, job.stemsDir], {
        stdio: ['ignore', 'pipe', 'pipe'],
        env: Object.assign({}, process.env, {
          OMP_NUM_THREADS: '1',
          OPENBLAS_NUM_THREADS: '1',
          EIGEN_DONT_PARALLELIZE: '1',
        }),
      });
    } catch (err) {
      resolve({ code: -1, done: false, engineError: 'Failed to start the separation engine: ' + err.message, stderr: '' });
      return;
    }
    currentChild = child;
    let stdoutBuf = '';
    let stderr = '';
    let done = false;
    let engineError = null;
    let lastProgress = -1;

    const applyProgress = (pct, rawMsg) => {
      const p = clamp(Number(pct) || 0, 0, 100);
      if (p < lastProgress) return;
      lastProgress = p;
      const mapped = clamp(5 + p * 0.9, 0, 95);
      if (mapped >= job.progress) job.progress = Math.round(mapped * 10) / 10;
      job.stage = friendlyStage(rawMsg);
      job.detail = rawMsg ? String(rawMsg) : null;
      job.updatedAt = Date.now();
    };

    const handleLine = (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      if (trimmed.startsWith('PROGRESS ')) {
        const rest = trimmed.slice(9);
        const sp = rest.indexOf(' ');
        const pct = sp === -1 ? rest : rest.slice(0, sp);
        const msg = sp === -1 ? '' : rest.slice(sp + 1);
        applyProgress(pct, msg);
        return;
      }
      if (trimmed === 'DONE') { done = true; return; }
      if (trimmed.startsWith('ERROR ')) { engineError = trimmed.slice(6); return; }
      // Non-protocol engine log lines are ignored (kept only as a fallback).
      if (stderr.length < MAX_ENGINE_LOG) stderr += trimmed + '\n';
    };

    child.stdout.on('data', (chunk) => {
      stdoutBuf += chunk.toString();
      let nl;
      while ((nl = stdoutBuf.indexOf('\n')) !== -1) {
        handleLine(stdoutBuf.slice(0, nl));
        stdoutBuf = stdoutBuf.slice(nl + 1);
      }
      if (stdoutBuf.length > 16384) stdoutBuf = '';
    });

    child.stderr.on('data', (chunk) => {
      if (stderr.length < MAX_ENGINE_LOG) stderr += chunk.toString();
    });

    child.on('error', (err) => {
      currentChild = null;
      resolve({ code: -1, done: false, engineError: 'Failed to start the separation engine: ' + err.message, stderr });
    });

    child.on('close', (code, signal) => {
      currentChild = null;
      if (stdoutBuf.trim()) handleLine(stdoutBuf);
      resolve({ code: code == null ? -1 : code, signal, done, engineError, stderr });
    });
  });
}

/* Reads the WAV header written by FFmpeg to get exact duration. */
async function readWavInfo(filePath) {
  const fh = await fsp.open(filePath, 'r');
  try {
    const st = await fh.stat();
    const headerLen = Math.min(65536, st.size);
    const buf = Buffer.alloc(headerLen);
    await fh.read(buf, 0, headerLen, 0);
    if (buf.length < 44) return null;
    if (buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') return null;
    let off = 12;
    let channels = 0, sampleRate = 0, bits = 0, blockAlign = 0;
    let dataSize = 0, dataOffset = -1;
    while (off + 8 <= buf.length) {
      const id = buf.toString('ascii', off, off + 4);
      const size = buf.readUInt32LE(off + 4);
      if (id === 'fmt ') {
        if (off + 8 + 16 > buf.length) break;
        const tag = buf.readUInt16LE(off + 8);
        channels = buf.readUInt16LE(off + 10);
        sampleRate = buf.readUInt32LE(off + 12);
        blockAlign = buf.readUInt16LE(off + 20);
        bits = buf.readUInt16LE(off + 22);
        if (tag !== 1 || bits !== 16) { /* still trust ffmpeg output, but note unusual format */ }
      } else if (id === 'data') {
        dataOffset = off + 8;
        dataSize = size;
        break;
      }
      off += 8 + size + (size & 1);
    }
    if (dataOffset < 0 || !blockAlign) {
      // Header bigger than our read window or missing chunk info: fall back to file size.
      if (sampleRate === SAMPLE_RATE && channels === 2) {
        blockAlign = blockAlign || channels * (bits / 8) || 4;
        dataOffset = dataOffset < 0 ? 44 : dataOffset;
        dataSize = st.size - dataOffset;
      } else {
        return null;
      }
    }
    let bytes = dataSize;
    if (!bytes || bytes === 0xffffffff || dataOffset + bytes > st.size) {
      bytes = st.size - dataOffset;
    }
    const frameBytes = blockAlign || (channels * Math.ceil(bits / 8)) || 4;
    const frames = Math.floor(bytes / frameBytes);
    return { channels, sampleRate, bits, frames, durationSec: frames / (sampleRate || SAMPLE_RATE) };
  } finally {
    await fh.close();
  }
}

async function checkMagic(filePath, ext) {
  const fh = await fsp.open(filePath, 'r');
  try {
    const buf = Buffer.alloc(16);
    const { bytesRead } = await fh.read(buf, 0, 16, 0);
    if (bytesRead < 4) return false;
    const head4 = buf.toString('ascii', 0, 4);
    if (ext === '.wav') {
      return bytesRead >= 12 && head4 === 'RIFF' && buf.toString('ascii', 8, 12) === 'WAVE';
    }
    if (ext === '.flac') {
      return head4 === 'fLaC';
    }
    if (ext === '.mp3') {
      if (buf.toString('ascii', 0, 3) === 'ID3') return true;
      if (buf[0] === 0xff && (buf[1] & 0xe0) === 0xe0) {
        // Frame sync: version bits must not be reserved (01) and layer bits not 00
        const version = (buf[1] >> 3) & 0x03;
        const layer = (buf[1] >> 1) & 0x03;
        return version !== 1 && layer !== 0;
      }
      return false;
    }
    return false;
  } finally {
    await fh.close();
  }
}

/* ------------------------------------------------------------------ */
/* Processing pipeline                                                */
/* ------------------------------------------------------------------ */

async function runJob(job) {
  job.startedAt = Date.now();
  job.status = 'decoding';
  job.progress = 4;
  job.stage = 'Decoding audio';
  job.detail = 'Normalizing to 44.1 kHz stereo WAV with FFmpeg';
  job.updatedAt = Date.now();

  if (!modelInfo.available) {
    throw new Error('The Demucs AI model file is missing on this server. Run "npm run build" to download model/ggml-model-htdemucs-4s-f16.bin.');
  }
  if (!engineInfo.path) {
    throw new Error(engineInfo.reason || 'No compatible separation engine binary is available on this server.');
  }

  await fsp.mkdir(job.stemsDir, { recursive: true });

  // 1. Decode any supported input to canonical 44.1 kHz stereo 16-bit WAV.
  const dec = await runCapture(FFMPEG, [
    '-hide_banner', '-nostdin', '-y', '-loglevel', 'error',
    '-i', job.inputPath,
    '-vn', '-map', '0:a:0',
    '-ac', '2', '-ar', String(SAMPLE_RATE), '-c:a', 'pcm_s16le',
    job.decodedPath,
  ], 180000);
  if (dec.code !== 0) {
    const detail = shortErr(dec.stderr);
    throw new Error('Could not decode this audio file. It may be corrupt or not contain a playable audio stream.' + (detail ? ' (' + detail + ')' : ''));
  }
  // Original upload is no longer needed; free disk early.
  fsp.rm(job.inputPath, { force: true }).catch(() => {});

  const info = await readWavInfo(job.decodedPath);
  if (!info || !info.frames) throw new Error('Decoded audio is empty.');
  job.durationSec = Math.round((info.frames / SAMPLE_RATE) * 100) / 100;
  if (job.durationSec < MIN_DURATION_SEC) {
    throw new Error('The audio is too short to separate. Please upload at least 1 second of audio.');
  }
  if (job.durationSec > MAX_DURATION_SEC) {
    throw new Error('This track is ' + fmtDuration(job.durationSec) + ' long. The maximum supported clip length on this server is ' + fmtDuration(MAX_DURATION_SEC) + '. Please cut the song down to a shorter clip and try again.');
  }

  // 2. Real Demucs v4 (htdemucs) inference.
  job.status = 'processing';
  job.progress = 5;
  job.stage = 'Loading the Demucs v4 (htdemucs) model';
  job.detail = 'Preparing the neural separation engine';
  job.updatedAt = Date.now();

  const result = await runEngine(job);
  if (result.code !== 0 || !result.done) {
    const fallback = result.signal === 'SIGKILL' || result.signal === 'SIGSEGV'
      ? 'The separation engine ran out of memory or crashed.'
      : 'The separation engine exited with code ' + result.code + '.';
    const message = result.engineError || fallback + (shortErr(result.stderr) ? ' ' + shortErr(result.stderr) : '');
    throw new Error(message);
  }

  for (const stem of ['instrumental', 'vocals']) {
    const p = path.join(job.stemsDir, stem + '.wav');
    const st = await fsp.stat(p).catch(() => null);
    if (!st || st.size < 44) throw new Error('Separation finished but the ' + stem + ' track was not produced.');
  }
  fsp.rm(job.decodedPath, { force: true }).catch(() => {});

  // 3. Encode compact MP3 versions for listening and downloading.
  job.status = 'encoding';
  job.progress = 96;
  job.stage = 'Encoding MP3 tracks';
  job.detail = 'Converting the WAV stems to 256 kbps MP3';
  job.updatedAt = Date.now();

  const stems = ['instrumental', 'vocals'];
  for (let i = 0; i < stems.length; i++) {
    const stem = stems[i];
    const wavPath = path.join(job.stemsDir, stem + '.wav');
    const mp3Path = path.join(job.stemsDir, stem + '.mp3');
    const enc = await runCapture(FFMPEG, [
      '-hide_banner', '-nostdin', '-y', '-loglevel', 'error',
      '-i', wavPath,
      '-codec:a', 'libmp3lame', '-b:a', '256k',
      '-map_metadata', '-1',
      mp3Path,
    ], 180000);
    if (enc.code !== 0) {
      console.warn('[encode] MP3 encoding failed for ' + stem + ': ' + shortErr(enc.stderr));
      fsp.rm(mp3Path, { force: true }).catch(() => {});
    }
    job.progress = i === 0 ? 97.5 : 99;
    job.updatedAt = Date.now();
  }

  job.files = stemsSnapshot(job);
  job.status = 'done';
  job.progress = 100;
  job.stage = 'Separation complete';
  job.detail = 'Instrumental and isolated vocals are ready';
  job.finishedAt = Date.now();
  job.updatedAt = Date.now();
  pruneJobs();
  scheduleCleanup(job);
}

async function pumpQueue() {
  if (processing || shuttingDown) return;
  const job = queue.shift();
  if (!job) return;
  processing = true;
  try {
    await runJob(job);
  } catch (err) {
    const message = err && err.message ? err.message : 'Unexpected server error while separating audio.';
    console.error('[job ' + job.id + '] failed: ' + message);
    failJob(job, message);
  } finally {
    processing = false;
    if (!shuttingDown) setImmediate(pumpQueue);
  }
}

/* ------------------------------------------------------------------ */
/* HTTP: upload                                                       */
/* ------------------------------------------------------------------ */

async function handleUpload(req, res) {
  if (shuttingDown) {
    req.resume();
    return json(res, 503, { error: 'The server is shutting down. Please try again in a moment.' });
  }
  if (!modelInfo.available) {
    req.resume();
    return json(res, 503, { error: 'The Demucs AI model is not available on the server right now.' });
  }
  if (!engineInfo.path) {
    req.resume();
    return json(res, 503, { error: engineInfo.reason || 'No compatible separation engine is available on this server.' });
  }
  if (queue.length >= MAX_QUEUE) {
    req.resume();
    return json(res, 429, { error: 'The server is busy with other tracks (queue full). Please wait a few minutes and try again.' });
  }

  let originalName = 'audio';
  try {
    originalName = decodeURIComponent(String(req.headers['x-file-name'] || ''));
  } catch (_) { /* keep default */ }
  originalName = path.basename(originalName.replace(/\\/g, '/'))
    .replace(/[\u0000-\u001f\u007f]/g, '')
    .trim()
    .slice(0, 160) || 'audio';
  const ext = (path.extname(originalName) || '').toLowerCase();
  if (!['.mp3', '.wav', '.flac'].includes(ext)) {
    req.resume();
    return json(res, 415, { error: 'Unsupported file type. Please upload an MP3, WAV or FLAC audio file.' });
  }

  const declared = parseInt(req.headers['content-length'] || '-1', 10);
  if (Number.isFinite(declared) && declared > MAX_UPLOAD_BYTES) {
    req.resume();
    res.setHeader('Connection', 'close');
    return json(res, 413, { error: 'File is too large. The maximum upload size is 80 MB.' });
  }

  const id = randomUUID();
  const jobDir = path.join(JOBS_DIR, id);
  const inputPath = path.join(jobDir, 'upload' + ext);
  await fsp.mkdir(jobDir, { recursive: true });

  let received = 0;
  let tooBig = false;
  const ws = fs.createWriteStream(inputPath, { flags: 'wx' });
  try {
    for await (const chunk of req) {
      received += chunk.length;
      if (received > MAX_UPLOAD_BYTES) { tooBig = true; break; }
      if (!ws.write(chunk)) await once(ws, 'drain');
    }
    if (tooBig) {
      ws.destroy();
      await fsp.rm(jobDir, { recursive: true, force: true }).catch(() => {});
      req.resume();
      res.setHeader('Connection', 'close');
      return json(res, 413, { error: 'File is too large. The maximum upload size is 80 MB.' });
    }
    ws.end();
    await finished(ws);
  } catch (err) {
    try { ws.destroy(); } catch (_) { /* ignore */ }
    await fsp.rm(jobDir, { recursive: true, force: true }).catch(() => {});
    console.error('[upload] interrupted: ' + (err && err.message));
    if (!res.headersSent) json(res, 400, { error: 'The upload was interrupted before it completed. Please try again.' });
    return;
  }

  if (received < 128) {
    await fsp.rm(jobDir, { recursive: true, force: true }).catch(() => {});
    return json(res, 422, { error: 'The uploaded file is empty or too small to be audio.' });
  }

  const magicOk = await checkMagic(inputPath, ext).catch(() => false);
  if (!magicOk) {
    await fsp.rm(jobDir, { recursive: true, force: true }).catch(() => {});
    const label = ext === '.mp3' ? 'MP3' : ext === '.wav' ? 'WAV' : 'FLAC';
    return json(res, 415, { error: 'This does not look like a valid ' + label + ' file. Please choose a real ' + label + ' audio file.' });
  }

  const job = {
    id,
    originalName,
    ext,
    size: received,
    status: 'queued',
    progress: 0,
    stage: 'Queued',
    detail: 'Waiting in line for the separation engine',
    error: null,
    durationSec: null,
    createdAt: Date.now(),
    updatedAt: Date.now(),
    startedAt: null,
    finishedAt: null,
    jobDir,
    inputPath,
    decodedPath: path.join(jobDir, 'decoded.wav'),
    stemsDir: path.join(jobDir, 'stems'),
    files: null,
    cleanupTimer: null,
  };
  jobs.set(id, job);
  queue.push(job);
  console.log('[upload] job ' + id + ' queued: ' + originalName + ' (' + received + ' bytes)');
  json(res, 202, { jobId: id, status: 'queued' });
  setImmediate(pumpQueue);
}

/* ------------------------------------------------------------------ */
/* HTTP: jobs API + files                                             */
/* ------------------------------------------------------------------ */

function handleJobStatus(req, res, id) {
  if (!/^[0-9a-f-]{36}$/i.test(id)) return json(res, 404, { error: 'Job not found.' });
  const job = jobs.get(id);
  if (!job) return json(res, 404, { error: 'This job was not found or has expired. Please upload the track again.' });
  json(res, 200, snapshot(job));
}

function encodeRFC5987(s) {
  return encodeURIComponent(s).replace(/['()*]/g, (c) => '%' + c.charCodeAt(0).toString(16).toUpperCase());
}

function asciiFallback(s) {
  return String(s).replace(/[^\x21-\x7e]/g, '_').replace(/["\\]/g, '_').slice(0, 120) || 'download';
}

function baseNameOf(filename) {
  const ext = path.extname(filename || '');
  const base = path.basename(filename || 'track', ext);
  return base.replace(/[\u0000-\u001f\u007f/\\"]/g, '').trim().slice(0, 100) || 'track';
}

function parseRange(header, size) {
  if (!header) return null;
  const m = /^bytes=(\d*)-(\d*)$/.exec(String(header).trim());
  if (!m) return { invalid: true };
  const s = m[1], e = m[2];
  if (s === '' && e === '') return { invalid: true };
  let start, end;
  if (s === '') {
    const suffix = parseInt(e, 10);
    if (!Number.isFinite(suffix) || suffix <= 0) return { invalid: true };
    start = Math.max(0, size - suffix);
    end = size - 1;
  } else {
    start = parseInt(s, 10);
    end = e === '' ? size - 1 : parseInt(e, 10);
    if (!Number.isFinite(start) || !Number.isFinite(end) || start > end || start >= size) return { invalid: true };
    end = Math.min(end, size - 1);
  }
  return { start, end };
}

function handleJobFile(req, res, url) {
  const m = /^\/api\/jobs\/([^/]+)\/files\/(instrumental|vocals)\.(wav|mp3)$/.exec(url.pathname);
  if (!m) return json(res, 404, { error: 'File not found.' });
  const id = m[1];
  const stem = m[2];
  const ext = m[3];
  if (!/^[0-9a-f-]{36}$/i.test(id)) return json(res, 404, { error: 'File not found.' });
  const job = jobs.get(id);
  if (!job) return json(res, 404, { error: 'This job was not found or has expired. Please upload the track again.' });
  if (job.status !== 'done') return json(res, 409, { error: 'This track is still being processed.' });

  const filePath = path.join(job.stemsDir, stem + '.' + ext);
  if (path.dirname(filePath) !== job.stemsDir) return json(res, 404, { error: 'File not found.' });
  const st = safeStat(filePath);
  if (!st) {
    if (ext === 'mp3') return json(res, 404, { error: 'MP3 version is not available for this track. Use the WAV download instead.' });
    return json(res, 404, { error: 'File not found.' });
  }

  const contentType = ext === 'mp3' ? 'audio/mpeg' : 'audio/wav';
  const download = url.searchParams.get('download') === '1';
  const label = stem === 'instrumental' ? 'Instrumental' : 'Vocals';
  const friendly = baseNameOf(job.originalName) + ' - ' + label + '.' + ext;
  const fallback = 'stryx-' + stem + '.' + ext;
  const disposition = (download ? 'attachment' : 'inline') +
    '; filename="' + asciiFallback(fallback) + '"; filename*=UTF-8\'\'' + encodeRFC5987(friendly);

  const headers = {
    'Content-Type': contentType,
    'Accept-Ranges': 'bytes',
    'Cache-Control': 'private, max-age=1800',
    'Content-Disposition': disposition,
  };

  if (req.method === 'HEAD') {
    res.writeHead(200, Object.assign({ 'Content-Length': st.size }, headers));
    return res.end();
  }

  const range = parseRange(req.headers.range, st.size);
  if (range && range.invalid) {
    res.writeHead(416, Object.assign({ 'Content-Range': 'bytes */' + st.size }, headers));
    return res.end();
  }
  if (range) {
    const start = range.start, end = range.end;
    res.writeHead(206, Object.assign({
      'Content-Range': 'bytes ' + start + '-' + end + '/' + st.size,
      'Content-Length': end - start + 1,
    }, headers));
    const stream = fs.createReadStream(filePath, { start, end });
    stream.on('error', () => res.destroy());
    stream.pipe(res);
    return;
  }
  res.writeHead(200, Object.assign({ 'Content-Length': st.size }, headers));
  const stream = fs.createReadStream(filePath);
  stream.on('error', () => res.destroy());
  stream.pipe(res);
}

/* ------------------------------------------------------------------ */
/* HTTP: static site                                                  */
/* ------------------------------------------------------------------ */

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json',
  '.woff2': 'font/woff2',
};

function serveStatic(req, res, url) {
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8', Allow: 'GET, HEAD' });
    return res.end('Method Not Allowed');
  }
  let pathname;
  try {
    pathname = decodeURIComponent(url.pathname);
  } catch (_) {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    return res.end('Bad Request');
  }
  if (pathname.includes('\0')) {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    return res.end('Bad Request');
  }
  if (pathname === '/' || pathname === '') pathname = '/index.html';
  const filePath = path.normalize(path.join(PUBLIC_DIR, pathname));
  if (filePath !== PUBLIC_DIR && !filePath.startsWith(PUBLIC_DIR + path.sep)) {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    return res.end('Not Found');
  }
  let st;
  try { st = fs.statSync(filePath); } catch (_) { st = null; }
  if (!st || !st.isFile()) {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    return res.end('Not Found');
  }
  const ext = path.extname(filePath).toLowerCase();
  const type = MIME[ext] || 'application/octet-stream';
  const cache = ext === '.html' ? 'no-cache' : 'public, max-age=300';
  res.writeHead(200, {
    'Content-Type': type,
    'Content-Length': st.size,
    'Cache-Control': cache,
    'Last-Modified': st.mtime.toUTCString(),
  });
  if (req.method === 'HEAD') return res.end();
  const stream = fs.createReadStream(filePath);
  stream.on('error', () => res.destroy());
  stream.pipe(res);
}

function handleHealth(req, res) {
  json(res, 200, {
    ok: true,
    service: 'stryx-vocal-remover',
    uptimeSec: Math.round((Date.now() - startedAtServer) / 1000),
    engine: {
      available: !!(engineInfo.path && fs.existsSync(engineInfo.path)),
      variant: engineInfo.variant,
    },
    model: {
      available: modelInfo.available,
    },
    limits: {
      maxUploadBytes: MAX_UPLOAD_BYTES,
      maxDurationSec: MAX_DURATION_SEC,
    },
    queue: {
      processing: processing,
      waiting: queue.length,
    },
  });
}

/* ------------------------------------------------------------------ */
/* Server + routing                                                   */
/* ------------------------------------------------------------------ */

fs.mkdirSync(JOBS_DIR, { recursive: true });

const server = http.createServer((req, res) => {
  setCommonHeaders(res);
  const start = Date.now();
  res.on('finish', () => {
    if (req.url && req.url.startsWith('/api/')) {
      console.log('[http] ' + req.method + ' ' + req.url.split('?')[0] + ' -> ' + res.statusCode + ' (' + (Date.now() - start) + 'ms)');
    }
  });

  let url;
  try {
    url = new URL(req.url, 'http://localhost');
  } catch (_) {
    return json(res, 400, { error: 'Bad request.' });
  }
  const pathname = url.pathname;

  if (pathname === '/api/health' && req.method === 'GET') return handleHealth(req, res);
  if (pathname === '/api/jobs' && req.method === 'POST') {
    handleUpload(req, res).catch((err) => {
      console.error('[upload] unhandled: ' + (err && err.stack || err));
      if (!res.headersSent) json(res, 500, { error: 'Unexpected server error during upload.' });
      else res.destroy();
    });
    return;
  }
  if (pathname.startsWith('/api/jobs/') && pathname.includes('/files/')) {
    if (req.method === 'GET' || req.method === 'HEAD') return handleJobFile(req, res, url);
    return json(res, 405, { error: 'Method not allowed.' });
  }
  const jobMatch = /^\/api\/jobs\/([^/]+)$/.exec(pathname);
  if (jobMatch && req.method === 'GET') return handleJobStatus(req, res, jobMatch[1]);
  if (pathname.startsWith('/api/')) return json(res, 404, { error: 'API endpoint not found.' });

  return serveStatic(req, res, url);
});

server.requestTimeout = 0;
server.headersTimeout = 60000;
server.keepAliveTimeout = 65000;

server.listen(PORT, HOST, () => {
  console.log('[stryx] STRYX VOCAL REMOVER listening on http://' + HOST + ':' + PORT);
  console.log('[stryx] engine: ' + (engineInfo.path || 'MISSING') + ' (' + engineInfo.variant + ')');
  console.log('[stryx] model:  ' + modelPath + (modelInfo.available ? '' : ' (MISSING — run npm run build)'));
  console.log('[stryx] data:   ' + DATA_DIR);
});

function shutdown(signal) {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log('[stryx] received ' + signal + ', shutting down');
  if (currentChild) {
    try { currentChild.kill('SIGKILL'); } catch (_) { /* ignore */ }
  }
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 1500).unref();
}

process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('unhandledRejection', (err) => {
  console.error('[stryx] unhandled rejection: ' + (err && err.stack || err));
});
