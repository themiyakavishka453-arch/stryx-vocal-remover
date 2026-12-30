'use strict';

/*
 * End-to-end test for STRYX VOCAL REMOVER.
 *
 * Spawns the real server (real FFmpeg + real Demucs v4 engine + real model),
 * uploads a synthetic track that contains a sung/spoken voice plus pure-tone
 * "music", waits for real progress, then verifies:
 *   - upload validation (rejects fake audio)
 *   - monotonic, engine-driven progress and status transitions
 *   - instrumental + vocal stems are produced, downloadable as MP3 and WAV
 *   - the pure tones (220/330 Hz music) land mostly in the instrumental stem,
 *     proving real source separation rather than a copy/filter
 *   - HTTP range requests and attachment headers work
 *
 * Usage:
 *   node test/e2e.js                 # MP3 fixture (default)
 *   TEST_FORMAT=wav node test/e2e.js  # WAV fixture
 *   TEST_FORMAT=flac node test/e2e.js # FLAC fixture
 */

const assert = require('node:assert');
const fs = require('node:fs');
const fsp = fs.promises;
const path = require('node:path');
const os = require('node:os');
const net = require('node:net');
const { spawn, spawnSync } = require('node:child_process');

const ROOT = path.join(__dirname, '..');
const FORMAT = (process.env.TEST_FORMAT || 'mp3').toLowerCase();
const CLIP_SECONDS = 5;
const POLL_TIMEOUT_MS = 480000;

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const port = srv.address().port;
      srv.close(() => resolve(port));
    });
  });
}

function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }

function resolveModel() {
  const candidates = [
    process.env.STRYX_MODEL_PATH,
    path.join(ROOT, 'model', 'ggml-model-htdemucs-4s-f16.bin'),
    '/tmp/ggml-model-htdemucs-4s-f16.bin',
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c) && fs.statSync(c).size > 1024 * 1024) return c;
  }
  throw new Error('Model not found. Run "npm run build" or set STRYX_MODEL_PATH.');
}

function runFfmpeg(args) {
  const r = spawnSync('ffmpeg', args, { encoding: 'utf8' });
  if (r.status !== 0) {
    throw new Error('ffmpeg failed (' + r.status + '): ' + (r.stderr || '').slice(-600));
  }
}

async function makeFixture(dir, format) {
  // "music": two pure sine tones (220 Hz + 330 Hz). "voice": flite synthetic speech.
  const wav = path.join(dir, 'fixture.wav');
  const speech = "Hey there. This is the singer, one two three four five. La la la la la la.";
  runFfmpeg([
    '-y', '-hide_banner', '-loglevel', 'error',
    '-f', 'lavfi', '-i', "flite=text='" + speech + "':voice=slt",
    '-f', 'lavfi', '-i', 'sine=frequency=220:sample_rate=44100:duration=' + CLIP_SECONDS,
    '-f', 'lavfi', '-i', 'sine=frequency=330:sample_rate=44100:duration=' + CLIP_SECONDS,
    '-filter_complex',
    '[1:a][2:a]amix=inputs=2:duration=longest:normalize=0,volume=0.28[music];' +
    '[0:a]aresample=44100,apad=whole_dur=' + CLIP_SECONDS + ',atrim=0:' + CLIP_SECONDS + ',volume=2.2[voice];' +
    '[music][voice]amix=inputs=2:duration=longest:normalize=0[a]',
    '-map', '[a]', '-ar', '44100', '-ac', '2', '-t', String(CLIP_SECONDS),
    '-c:a', 'pcm_s16le', wav,
  ]);

  if (format === 'wav') return { path: wav, name: 'stryx test.wav' };
  if (format === 'flac') {
    const flac = path.join(dir, 'fixture.flac');
    runFfmpeg(['-y', '-hide_banner', '-loglevel', 'error', '-i', wav, '-c:a', 'flac', flac]);
    return { path: flac, name: 'stryx test.flac' };
  }
  const mp3 = path.join(dir, 'fixture.mp3');
  runFfmpeg(['-y', '-hide_banner', '-loglevel', 'error', '-i', wav, '-c:a', 'libmp3lame', '-b:a', '192k', mp3]);
  return { path: mp3, name: 'stryx test.mp3' };
}

function parseWavPcm(buf) {
  assert.ok(buf.length > 44, 'WAV too small');
  assert.strictEqual(buf.toString('ascii', 0, 4), 'RIFF', 'WAV must start with RIFF');
  assert.strictEqual(buf.toString('ascii', 8, 12), 'WAVE', 'WAV must be WAVE');
  let off = 12;
  let channels = 0, sampleRate = 0, bits = 0, dataStart = -1, dataLen = 0;
  while (off + 8 <= buf.length) {
    const id = buf.toString('ascii', off, off + 4);
    const size = buf.readUInt32LE(off + 4);
    if (id === 'fmt ') {
      const fmt = off + 8;
      channels = buf.readUInt16LE(fmt + 2);
      sampleRate = buf.readUInt32LE(fmt + 4);
      bits = buf.readUInt16LE(fmt + 14);
    } else if (id === 'data') {
      dataStart = off + 8;
      dataLen = Math.min(size, buf.length - dataStart);
      break;
    }
    off += 8 + size + (size & 1);
  }
  assert.ok(dataStart > 0 && dataLen > 0, 'WAV data chunk not found');
  assert.strictEqual(bits, 16, 'expected 16-bit PCM');
  const frameBytes = channels * 2;
  const frames = Math.floor(dataLen / frameBytes);
  const mono = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) {
      sum += buf.readInt16LE(dataStart + i * frameBytes + c * 2) / 32768;
    }
    mono[i] = sum / channels;
  }
  return { channels, sampleRate, frames, mono, durationSec: frames / sampleRate };
}

function rms(samples) {
  let sum = 0;
  for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
  return Math.sqrt(sum / Math.max(1, samples.length));
}

/* Goertzel energy at a given frequency (returns amplitude-squared-ish measure). */
function tonePower(samples, sampleRate, freq) {
  const n = Math.min(samples.length, sampleRate * 3);
  const w = (2 * Math.PI * freq) / sampleRate;
  const coeff = 2 * Math.cos(w);
  let s0 = 0, s1 = 0, s2 = 0;
  for (let i = 0; i < n; i++) {
    s0 = samples[i] + coeff * s1 - s2;
    s2 = s1;
    s1 = s0;
  }
  const power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
  return power / n;
}

function meanAbsDiff(a, b) {
  const n = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += Math.abs(a[i] - b[i]);
  return sum / Math.max(1, n);
}

async function waitForHealth(baseUrl, child, logRef) {
  for (let i = 0; i < 100; i++) {
    if (child.exitCode !== null) {
      throw new Error('Server exited early (' + child.exitCode + '): ' + logRef.text.slice(-1500));
    }
    try {
      const res = await fetch(baseUrl + '/api/health', { signal: AbortSignal.timeout(2000) });
      if (res.ok) {
        const data = await res.json();
        if (data.ok && data.model.available && data.engine.available) return data;
        throw new Error('Health not ready: ' + JSON.stringify(data));
      }
    } catch (err) {
      if (String(err.message).startsWith('Health not ready')) throw err;
    }
    await sleep(250);
  }
  throw new Error('Server did not become healthy: ' + logRef.text.slice(-1500));
}

async function main() {
  const modelPath = resolveModel();
  const tmpDir = await fsp.mkdtemp(path.join(os.tmpdir(), 'stryx-e2e-'));
  const dataDir = path.join(tmpDir, 'data');
  await fsp.mkdir(dataDir, { recursive: true });
  const fixture = await makeFixture(tmpDir, FORMAT);
  const port = await getFreePort();
  const baseUrl = 'http://127.0.0.1:' + port;

  console.log('[test] fixture: ' + fixture.path + ' (' + fs.statSync(fixture.path).size + ' bytes)');
  console.log('[test] starting server on ' + baseUrl + ' with model ' + modelPath);

  const logRef = { text: '' };
  const child = spawn(process.execPath, ['server.js'], {
    cwd: ROOT,
    env: Object.assign({}, process.env, {
      PORT: String(port),
      HOST: '127.0.0.1',
      STRYX_MODEL_PATH: modelPath,
      STRYX_DATA_DIR: dataDir,
    }),
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  child.stdout.on('data', (d) => { logRef.text += d.toString(); });
  child.stderr.on('data', (d) => { logRef.text += d.toString(); });

  try {
    const health = await waitForHealth(baseUrl, child, logRef);
    console.log('[test] health OK: engine=' + health.engine.variant + ' model=' + health.model.available + ' limits=' + JSON.stringify(health.limits));

    // 1. Static site
    const htmlRes = await fetch(baseUrl + '/');
    assert.strictEqual(htmlRes.status, 200);
    const html = await htmlRes.text();
    assert.ok(html.includes('STRYX') && html.includes('VOCAL REMOVER'), 'page should show STRYX VOCAL REMOVER');
    assert.ok(html.includes('/app.js'), 'page should load app.js');
    const cssRes = await fetch(baseUrl + '/styles.css');
    assert.strictEqual(cssRes.status, 200);
    const jsRes = await fetch(baseUrl + '/app.js');
    assert.strictEqual(jsRes.status, 200);

    // 2. Rejects a fake audio file
    const fakeBody = Buffer.concat([Buffer.from('%PDF-1.7 not audio at all '), Buffer.alloc(200, 0x41)]);
    const fakeRes = await fetch(baseUrl + '/api/jobs', {
      method: 'POST',
      headers: { 'X-File-Name': encodeURIComponent('fake.mp3'), 'Content-Type': 'application/octet-stream' },
      body: fakeBody,
    });
    assert.strictEqual(fakeRes.status, 415, 'fake MP3 must be rejected');
    const fakeJson = await fakeRes.json();
    assert.match(fakeJson.error, /valid MP3/i);

    // 3. Rejects unsupported extension
    const extRes = await fetch(baseUrl + '/api/jobs', {
      method: 'POST',
      headers: { 'X-File-Name': encodeURIComponent('song.txt'), 'Content-Type': 'application/octet-stream' },
      body: Buffer.from('hello world '.repeat(30)),
    });
    assert.strictEqual(extRes.status, 415, 'TXT must be rejected');

    // 4. Unknown job -> 404
    const missing = await fetch(baseUrl + '/api/jobs/00000000-0000-0000-0000-000000000000');
    assert.strictEqual(missing.status, 404);

    // 4b. Rejects a clip longer than the server limit (60 s) with a clear error
    const longPath = path.join(tmpDir, 'too-long.mp3');
    runFfmpeg(['-y', '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=stereo',
      '-t', '61', '-c:a', 'libmp3lame', '-b:a', '64k', longPath]);
    const longRes = await fetch(baseUrl + '/api/jobs', {
      method: 'POST',
      headers: { 'X-File-Name': encodeURIComponent('too long.mp3'), 'Content-Type': 'application/octet-stream' },
      body: await fsp.readFile(longPath),
    });
    const longText = await longRes.text();
    assert.strictEqual(longRes.status, 202, 'over-length upload accepted for inspection: ' + longText);
    const longId = JSON.parse(longText).jobId;
    let longJob = null;
    const longStart = Date.now();
    while (Date.now() - longStart < 60000) {
      const r = await fetch(baseUrl + '/api/jobs/' + longId, { cache: 'no-store' });
      longJob = await r.json();
      if (longJob.status === 'error' || longJob.status === 'done') break;
      await sleep(300);
    }
    assert.ok(longJob && longJob.status === 'error', 'over-length clip must fail, got ' + JSON.stringify(longJob && longJob.status));
    assert.match(longJob.error, /maximum supported clip length/i, 'clear over-length error expected: ' + longJob.error);
    console.log('[test] over-length clip rejected: ' + longJob.error);

    // 5. Real upload + separation
    const audioBytes = await fsp.readFile(fixture.path);
    const uploadRes = await fetch(baseUrl + '/api/jobs', {
      method: 'POST',
      headers: { 'X-File-Name': encodeURIComponent(fixture.name), 'Content-Type': 'application/octet-stream' },
      body: audioBytes,
    });
    const uploadText = await uploadRes.text();
    assert.strictEqual(uploadRes.status, 202, 'upload should be accepted: ' + uploadText.slice(0, 400));
    const { jobId } = JSON.parse(uploadText);
    assert.ok(jobId, 'jobId expected');
    console.log('[test] job ' + jobId + ' accepted (' + FORMAT + ')');

    const startedAt = Date.now();
    let lastStage = '';
    let lastProgress = -1;
    let job = null;
    let progressSamples = 0;
    const seenStatuses = new Set();

    while (true) {
      if (Date.now() - startedAt > POLL_TIMEOUT_MS) throw new Error('Timed out waiting for job');
      const res = await fetch(baseUrl + '/api/jobs/' + jobId, { cache: 'no-store' });
      assert.strictEqual(res.status, 200);
      job = await res.json();
      seenStatuses.add(job.status);
      assert.ok(job.progress >= lastProgress - 0.001, 'progress must not go backwards (' + lastProgress + ' -> ' + job.progress + ')');
      if (job.progress !== lastProgress) { progressSamples++; lastProgress = job.progress; }
      if (job.stage && job.stage !== lastStage) {
        lastStage = job.stage;
        console.log('[test] ' + job.status + ' ' + job.progress + '% — ' + job.stage);
      }
      if (job.status === 'done' || job.status === 'error') break;
      await sleep(500);
    }

    console.log('[test] finished in ' + Math.round((Date.now() - startedAt) / 1000) + 's: status=' + job.status + ' progress=' + job.progress + '%');
    if (job.status === 'error') throw new Error('Job failed: ' + job.error);

    assert.strictEqual(job.status, 'done');
    assert.strictEqual(job.progress, 100);
    assert.ok(seenStatuses.has('processing'), 'should report processing status, saw ' + Array.from(seenStatuses).join(','));
    assert.ok(progressSamples >= 6, 'expected several real progress updates, got ' + progressSamples);
    assert.ok(Math.abs(job.durationSec - CLIP_SECONDS) < 0.35, 'duration ~' + CLIP_SECONDS + 's, got ' + job.durationSec);
    assert.ok(job.files && job.files.instrumental && job.files.vocals, 'both stems expected');
    assert.ok(job.files.instrumental.wav && job.files.instrumental.mp3, 'instrumental wav + mp3 expected');
    assert.ok(job.files.vocals.wav && job.files.vocals.mp3, 'vocals wav + mp3 expected');

    // 6. Download stems (WAV + MP3)
    const stems = {};
    for (const stem of ['instrumental', 'vocals']) {
      const wavRes = await fetch(baseUrl + job.files[stem].wav + '?download=1');
      assert.strictEqual(wavRes.status, 200, stem + ' wav should download');
      const cd = wavRes.headers.get('content-disposition') || '';
      assert.match(cd, /attachment/);
      assert.match(cd, /filename\*=UTF-8''stryx%20test%20-%20/i, 'friendly filename expected: ' + cd);
      const wavBuf = Buffer.from(await wavRes.arrayBuffer());
      assert.ok(wavBuf.length > 100000, stem + ' wav too small');
      stems[stem] = parseWavPcm(wavBuf);

      const mp3Res = await fetch(baseUrl + job.files[stem].mp3 + '?download=1');
      assert.strictEqual(mp3Res.status, 200, stem + ' mp3 should download');
      const mp3Buf = Buffer.from(await mp3Res.arrayBuffer());
      assert.ok(mp3Buf.length > 10000, stem + ' mp3 too small');
      const isId3 = mp3Buf.toString('ascii', 0, 3) === 'ID3';
      const isFrame = mp3Buf[0] === 0xff && (mp3Buf[1] & 0xe0) === 0xe0;
      assert.ok(isId3 || isFrame, stem + ' mp3 should have MP3 magic bytes');
    }

    const ins = stems.instrumental, voc = stems.vocals;
    console.log('[test] instrumental: ' + ins.frames + ' frames @' + ins.sampleRate + 'Hz, rms=' + rms(ins.mono).toFixed(4) +
      ' | vocals: ' + voc.frames + ' frames, rms=' + rms(voc.mono).toFixed(4));

    assert.strictEqual(ins.sampleRate, 44100);
    assert.strictEqual(voc.sampleRate, 44100);
    assert.ok(Math.abs(ins.durationSec - CLIP_SECONDS) < 0.05, 'instrumental duration ~5s, got ' + ins.durationSec);
    assert.ok(Math.abs(voc.durationSec - CLIP_SECONDS) < 0.05, 'vocals duration ~5s, got ' + voc.durationSec);

    // 7. Real separation assertions
    assert.ok(rms(ins.mono) > 0.01, 'instrumental should not be silent (rms ' + rms(ins.mono) + ')');
    assert.ok(rms(voc.mono) > 0.005, 'vocals should not be silent (rms ' + rms(voc.mono) + ')');
    assert.ok(meanAbsDiff(ins.mono, voc.mono) > 0.01, 'stems must be different signals');
    const insTone = tonePower(ins.mono, 44100, 220) + tonePower(ins.mono, 44100, 330);
    const vocTone = tonePower(voc.mono, 44100, 220) + tonePower(voc.mono, 44100, 330);
    const ratio = insTone / Math.max(vocTone, 1e-12);
    console.log('[test] pure-tone music power: instrumental=' + insTone.toExponential(3) + ' vocals=' + vocTone.toExponential(3) + ' ratio=' + ratio.toFixed(2));
    assert.ok(ratio > 3, 'pure-tone music should live mostly in the instrumental stem (ratio ' + ratio.toFixed(2) + ')');

    // 8. Range request + HEAD
    const rangeRes = await fetch(baseUrl + job.files.instrumental.wav, { headers: { Range: 'bytes=0-99' } });
    assert.strictEqual(rangeRes.status, 206, 'range request should return 206');
    assert.match(rangeRes.headers.get('content-range') || '', /^bytes 0-99\//);
    assert.strictEqual((await rangeRes.arrayBuffer()).byteLength, 100);
    const badRange = await fetch(baseUrl + job.files.instrumental.wav, { headers: { Range: 'bytes=999999999-' } });
    assert.strictEqual(badRange.status, 416, 'unsatisfiable range -> 416');

    console.log('[test] ALL CHECKS PASSED (' + FORMAT + ')');
  } catch (err) {
    console.error('[test] FAILED: ' + (err && err.stack || err));
    console.error('----- server log (tail) -----');
    console.error(logRef.text.slice(-4000));
    process.exitCode = 1;
  } finally {
    try { child.kill('SIGTERM'); } catch (_) { /* ignore */ }
    await sleep(600);
    try { child.kill('SIGKILL'); } catch (_) { /* ignore */ }
    await fsp.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}

main().catch((err) => {
  console.error('[test] FATAL: ' + (err && err.stack || err));
  process.exit(1);
});
