// Headless check of the browser pipeline: the Emscripten build of the C++
// extractor (public/voxpath.js/.wasm) plus onnxruntime-web on
// public/voxpath_model.onnx, run in Node on WAV files.
//
//   node scripts/verify-pipeline.mjs <file.wav>... [--native ../build/VoxPathOffline]
//
// For each file it reports whole-recording features, the probability from
// onnxruntime-web, the result of streaming the file in 1024-sample chunks like
// the AudioWorklet does, and (with --native) the difference from the native
// C++ engine on the same audio. Exits non-zero if the two builds disagree.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';

const here = dirname(fileURLToPath(import.meta.url));
const publicDir = resolve(here, '..', 'public');
const CHUNK = 1024;

function readWav(path) {
  const buf = readFileSync(path);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let offset = 12, format = 0, channels = 0, rate = 0, bits = 0, data = null;
  while (offset + 8 <= buf.length) {
    const id = buf.toString('ascii', offset, offset + 4);
    const size = view.getUint32(offset + 4, true);
    if (id === 'fmt ') {
      format = view.getUint16(offset + 8, true);
      channels = view.getUint16(offset + 10, true);
      rate = view.getUint32(offset + 12, true);
      bits = view.getUint16(offset + 22, true);
    } else if (id === 'data') {
      data = { start: offset + 8, size };
    }
    offset += 8 + size + (size & 1);
  }
  if (!data) throw new Error(`${path}: no data chunk`);
  const bytes = bits / 8;
  const frames = Math.floor(data.size / (bytes * channels));
  const out = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) {
      const p = data.start + (f * channels + c) * bytes;
      if (format === 3 && bits === 32) sum += view.getFloat32(p, true);
      else if (format === 1 && bits === 16) sum += view.getInt16(p, true) / 32768;
      else throw new Error(`${path}: unsupported WAV encoding (format ${format}, ${bits} bit)`);
    }
    out[f] = sum / channels;
  }
  return { sampleRate: rate, samples: out };
}

async function loadVoxPath() {
  // voxpath.js is a classic (CommonJS-compatible) Emscripten loader; web/ is an
  // ES-module package, so evaluate it with an explicit CommonJS wrapper.
  const file = join(publicDir, 'voxpath.js');
  const module = { exports: {} };
  const require = createRequire(file);
  new Function('module', 'exports', 'require', '__filename', '__dirname', readFileSync(file, 'utf8'))(
    module, module.exports, require, file, publicDir);
  return module.exports({ locateFile: (p) => join(publicDir, p) });
}

function relDiff(a, b) {
  return Math.abs(a - b) / Math.max(Math.abs(b), 1e-12);
}

async function main() {
  const args = process.argv.slice(2);
  const nativeIdx = args.indexOf('--native');
  const native = nativeIdx >= 0 ? args.splice(nativeIdx, 2)[1] : null;
  if (args.length === 0) {
    console.error('usage: node scripts/verify-pipeline.mjs <file.wav>... [--native PATH]');
    process.exit(2);
  }

  const vox = await loadVoxPath();
  const names = vox.WasmProcessor.featureNames();
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(readFileSync(join(publicDir, 'voxpath_model.onnx')));
  const [inputName] = session.inputNames;
  const [outputName] = session.outputNames;
  const predict = async (x) => {
    const out = await session.run({ [inputName]: new ort.Tensor('float32', Float32Array.from(x), [1, x.length]) });
    return out[outputName].data[1];
  };

  let failures = 0;
  for (const path of args) {
    const { sampleRate, samples } = readWav(path);
    const proc = new vox.WasmProcessor(sampleRate);

    // Whole recording, same code path as `VoxPathOffline analyze`
    const ptr = proc.allocBuffer(samples.length);
    vox.HEAPF32.set(samples, ptr >> 2);
    const whole = proc.analyzeRecordingPtr(ptr, samples.length);
    proc.freeBuffer(ptr);
    const pWhole = whole.valid ? await predict(whole.modelInput) : NaN;

    // Streaming, as the AudioWorklet feeds the hook
    const chunkPtr = proc.allocBuffer(CHUNK);
    let last = null;
    const t0 = performance.now();
    for (let i = 0; i + CHUNK <= samples.length; i += CHUNK) {
      vox.HEAPF32.set(samples.subarray(i, i + CHUNK), chunkPtr >> 2);
      const r = proc.processPtr(chunkPtr, CHUNK);
      if (r.updated && r.valid) last = r;
    }
    const msPerSecond = (performance.now() - t0) / (samples.length / sampleRate);
    proc.freeBuffer(chunkPtr);
    const pStream = last ? await predict(last.modelInput) : NaN;
    proc.delete();

    console.log(`\n${path}`);
    console.log(`  wasm whole-recording: valid=${whole.valid} F0=${whole.f0Mean.toFixed(2)} Hz ` +
      `jitter=${(whole.jitter * 100).toFixed(3)}% shimmer=${(whole.shimmer * 100).toFixed(3)}% ` +
      `HNR=${whole.hnr.toFixed(2)} dB  P(PD-like)=${pWhole.toFixed(4)} (onnxruntime-web)`);
    console.log(`  wasm streaming (1024-sample chunks): last window P(PD-like)=${pStream.toFixed(4)}, ` +
      `${msPerSecond.toFixed(1)} ms CPU per second of audio`);

    if (native) {
      const ref = JSON.parse(execFileSync(native, ['analyze', path, '--json'], { encoding: 'utf8' }));
      let worst = 0;
      names.forEach((name, i) => {
        const d = relDiff(whole.modelInput[i], ref.features[name]);
        worst = Math.max(worst, d);
      });
      const pDiff = Math.abs(pWhole - ref.probability);
      const ok = ref.valid === whole.valid && worst < 0.01 && pDiff < 1e-3;
      if (!ok) failures++;
      console.log(`  vs native C++ (FFTW + onnxruntime): max feature rel. diff ${(worst * 100).toFixed(4)}%, ` +
        `|dP| ${pDiff.toExponential(2)}  [${ok ? 'PASS' : 'FAIL'}]`);
    }
  }
  if (native) console.log(failures === 0 ? '\nWASM and native builds agree.' : `\n${failures} file(s) disagree.`);
  process.exit(failures === 0 ? 0 : 1);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
