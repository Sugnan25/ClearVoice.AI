// Minimal bridge so Python can invoke the bundled sherpa-onnx-node GTCRN runtime
// when Python's `sherpa_onnx` package is not installed in the container.
import fs from 'node:fs';
import sherpaOnnx from 'sherpa-onnx-node';

const [, , modelPath, inWav, outWav, passesArg] = process.argv;
const passes = Math.max(1, Math.min(2, Number(passesArg) || 1));

const wave = sherpaOnnx.readWave(inWav);
const denoiser = new sherpaOnnx.OnlineSpeechDenoiser({
  model: {
    gtcrn: { model: modelPath },
    numThreads: 2,
    debug: 0,
    provider: 'cpu',
  },
});

let samples = Float32Array.from(wave.samples);
const sr = wave.sampleRate || 16000;
const chunkSize = 16000;

for (let p = 0; p < passes; p++) {
  denoiser.reset();
  const out = new Float32Array(samples.length);
  let offset = 0;
  for (let pos = 0; pos < samples.length; pos += chunkSize) {
    const end = Math.min(samples.length, pos + chunkSize);
    const res = denoiser.run({ samples: samples.subarray(pos, end), sampleRate: sr });
    if (res.samples.length > 0 && offset < out.length) {
      const take = Math.min(res.samples.length, out.length - offset);
      out.set(res.samples.subarray(0, take), offset);
      offset += take;
    }
    const pct = Math.min(99, Math.round(((p + end / Math.max(1, samples.length)) / passes) * 100));
    process.stdout.write(`PROGRESS:${pct}\n`);
  }
  const flushed = denoiser.flush();
  if (flushed.samples.length > 0 && offset < out.length) {
    const take = Math.min(flushed.samples.length, out.length - offset);
    out.set(flushed.samples.subarray(0, take), offset);
  }
  samples = out;
}

if (!fs.existsSync(inWav)) process.exit(1);
sherpaOnnx.writeWave(outWav, { samples, sampleRate: sr });
