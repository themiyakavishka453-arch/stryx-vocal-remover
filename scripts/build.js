'use strict';

/*
 * Build step for STRYX VOCAL REMOVER.
 *  - verifies the app assets and the bundled separation engine exist
 *  - downloads the Demucs v4 (htdemucs) GGML model (~84 MB) when missing
 *    and verifies its SHA-256 checksum.
 *
 * The model is cached in model/ and is git-ignored (downloaded at build time).
 */

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const https = require('https');

const ROOT = path.join(__dirname, '..');
const MODEL_FILE = 'ggml-model-htdemucs-4s-f16.bin';
const MODEL_URL = 'https://huggingface.co/datasets/Retrobear/demucs.cpp/resolve/main/' + MODEL_FILE;
const MODEL_SHA256 = '72b17c42d308982ddb5069bc3bf48b81a5aac4cb6516e4366c0fa7cef6df0064';
const MODEL_MIN_BYTES = 70 * 1024 * 1024;

function sha256(file) {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    fs.createReadStream(file)
      .on('data', (d) => hash.update(d))
      .on('end', () => resolve(hash.digest('hex')))
      .on('error', reject);
  });
}

function download(url, dest, redirects) {
  return new Promise((resolve, reject) => {
    if (redirects > 6) {
      reject(new Error('Too many redirects while downloading the model'));
      return;
    }
    const req = https.get(url, { headers: { 'User-Agent': 'stryx-vocal-remover-build' } }, (res) => {
      if ([301, 302, 303, 307, 308].includes(res.statusCode) && res.headers.location) {
        res.resume();
        const next = new URL(res.headers.location, url).toString();
        download(next, dest, redirects + 1).then(resolve, reject);
        return;
      }
      if (res.statusCode !== 200) {
        res.resume();
        reject(new Error('HTTP ' + res.statusCode + ' while downloading the model'));
        return;
      }
      const out = fs.createWriteStream(dest);
      let received = 0;
      res.on('data', (chunk) => { received += chunk.length; });
      res.pipe(out);
      out.on('finish', () => out.close(() => resolve(received)));
      out.on('error', reject);
      res.on('error', reject);
    });
    req.on('error', reject);
    req.setTimeout(180000, () => req.destroy(new Error('Model download timed out')));
  });
}

function checkAssets() {
  const required = [
    'server.js',
    'public/index.html',
    'public/styles.css',
    'public/app.js',
    'public/favicon.svg',
  ];
  for (const rel of required) {
    const p = path.join(ROOT, rel);
    if (!fs.existsSync(p) || fs.statSync(p).size === 0) {
      throw new Error('Missing required app asset: ' + rel);
    }
  }
  const engineDir = path.join(ROOT, 'engine', 'bin');
  const bins = fs.existsSync(engineDir) ? fs.readdirSync(engineDir).filter((f) => f.startsWith('engine-')) : [];
  if (bins.length === 0) {
    throw new Error('Missing separation engine binaries in engine/bin/');
  }
  for (const bin of bins) {
    const st = fs.statSync(path.join(engineDir, bin));
    if (!st.isFile() || st.size < 100000) throw new Error('Engine binary looks invalid: engine/bin/' + bin);
    if (process.platform !== 'win32') {
      try { fs.accessSync(path.join(engineDir, bin), fs.constants.X_OK); } catch (_) {
        throw new Error('Engine binary is not executable: engine/bin/' + bin);
      }
    }
  }
  console.log('[build] App assets OK; engines: ' + bins.join(', '));
}

async function ensureModel() {
  const modelDir = path.join(ROOT, 'model');
  const dest = path.join(modelDir, MODEL_FILE);
  await fs.promises.mkdir(modelDir, { recursive: true });

  let valid = false;
  if (fs.existsSync(dest)) {
    const st = fs.statSync(dest);
    if (st.size >= MODEL_MIN_BYTES) {
      const hash = await sha256(dest);
      valid = hash === MODEL_SHA256;
      if (!valid) {
        console.warn('[build] Existing model failed checksum check (got ' + hash + '); re-downloading');
        await fs.promises.rm(dest, { force: true });
      }
    } else {
      await fs.promises.rm(dest, { force: true });
    }
  }

  if (valid) {
    console.log('[build] Model OK: ' + dest);
    return;
  }

  console.log('[build] Downloading Demucs v4 (htdemucs) model (~84 MB) from ' + MODEL_URL);
  const tmp = dest + '.download';
  let lastError = null;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      await fs.promises.rm(tmp, { force: true });
      const bytes = await download(MODEL_URL, tmp, 0);
      if (bytes < MODEL_MIN_BYTES) throw new Error('Downloaded model is too small (' + bytes + ' bytes)');
      const hash = await sha256(tmp);
      if (hash !== MODEL_SHA256) throw new Error('Checksum mismatch (got ' + hash + ')');
      await fs.promises.rename(tmp, dest);
      console.log('[build] Model downloaded and verified: ' + dest + ' (' + bytes + ' bytes)');
      return;
    } catch (err) {
      lastError = err;
      console.warn('[build] Attempt ' + attempt + ' failed: ' + err.message);
      await new Promise((r) => setTimeout(r, 1500));
    }
  }
  await fs.promises.rm(tmp, { force: true }).catch(() => {});
  throw new Error('Could not download the Demucs model: ' + (lastError ? lastError.message : 'unknown error'));
}

async function main() {
  checkAssets();
  await ensureModel();
  console.log('[build] STRYX VOCAL REMOVER build complete.');
}

main().catch((err) => {
  console.error('[build] FAILED: ' + (err && err.message ? err.message : err));
  process.exit(1);
});
