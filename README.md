# VoxPath

VoxPath measures jitter, shimmer, and harmonics-to-noise ratio from a sustained “ahh.” A classifier trained on the UCI Parkinsons voice dataset produces a research score. See [Limitations](#limitations) for how to interpret it.

## Project Overview

The C++ extractor analyses a rolling two-second microphone window. The CLI uses PortAudio and ONNX Runtime. The React app runs the same extractor through Emscripten and serves the same model through ONNX Runtime Web.

## Technical Highlights

The project implementation covers several core concepts:

*   Native autocorrelation uses FFTW. The Wasm build uses an in-place FFT.
*   The PortAudio callback copies samples into a lock-free single-producer, single-consumer ring buffer. Analysis runs on a separate thread.
*   The browser's AudioWorklet sends sample chunks to `useVoxPath` for analysis.

## Dataset and model

### Dataset

[UCI "Parkinsons" dataset](https://archive.ics.uci.edu/dataset/174/parkinsons) (Oxford Parkinson's Disease Detection Dataset, CC BY 4.0): 195 sustained-vowel recordings. The recording names contain 32 subject IDs (24 with Parkinson's, 8 healthy; the UCI description says 31/23), with about 6 recordings per person. `scripts/fetch_dataset.py` downloads it into `data/` (gitignored) and checks SHA-256 hashes.

> Little MA, McSharry PE, Roberts SJ, Costello DAE, Moroz IM. *Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection.* BioMedical Engineering OnLine 6:23 (2007).
>
> Little MA, McSharry PE, Hunter EJ, Ramig LO. *Suitability of dysphonia measurements for telemonitoring of Parkinson's disease.* IEEE Transactions on Biomedical Engineering 56(4):1015–1022 (2009).

The sustained vowels match the demo's recording task. The extractor implements Praat-style versions of ten published measures. The synthetic parity check uses Praat output as its reference.

### Live features

The model uses only the 10 features the C++/Wasm extractor computes from live audio. The list lives in `src/ModelFeatures.h`; the training script parses it from there, and the exported model stores it in its metadata, which the C++ engine checks at load time.

| Dataset column | Measure | How VoxPath computes it |
| --- | --- | --- |
| `MDVP:Jitter(%)` | local jitter | mean \|T<sub>i</sub> − T<sub>i−1</sub>\| / mean period |
| `MDVP:RAP` | relative average perturbation | mean \|T<sub>i</sub> − avg(T<sub>i−1</sub>, T<sub>i</sub>, T<sub>i+1</sub>)\| / mean period |
| `MDVP:PPQ` | 5-point period perturbation quotient | same with a 5-period average |
| `MDVP:Shimmer` | local shimmer | mean \|A<sub>i</sub> − A<sub>i−1</sub>\| / mean amplitude |
| `MDVP:Shimmer(dB)` | local shimmer in dB | mean \|20 log<sub>10</sub>(A<sub>i</sub>/A<sub>i−1</sub>)\| |
| `Shimmer:APQ3`, `Shimmer:APQ5`, `MDVP:APQ` | amplitude perturbation quotients | 3-, 5- and 11-point amplitude averages |
| `NHR`, `HNR` | noise-to-harmonics, harmonics-to-noise | mean of (1 − r)/r and 10 log<sub>10</sub>(r/(1 − r)) over voiced frames |

The extractor in `src/VoiceAnalyzer.cpp` processes each window in five steps.
1. **Pitch**: 40 ms Hann-windowed frames every 10 ms; autocorrelation via FFT (Wiener–Khinchin), divided by the window's own autocorrelation (Boersma 1993); up to 4 candidates per frame plus an unvoiced candidate; Viterbi path with octave-jump and voiced/unvoiced costs. Range 75–600 Hz.
2. **Harmonicity**: r is the normalised autocorrelation of each voiced frame's chosen candidate (what Praat's voice report averages).
3. **Glottal pulses**: seeded at the waveform extremum in the middle of each voiced stretch, then followed backward and forward by normalised cross-correlation between adjacent one-period windows (search 0.8–1.25 periods, parabolic sub-sample refinement), as in Praat's "To PointProcess (periodic, cc)".
4. **Amplitudes**: Hann-windowed RMS over ±0.2 of the adjacent periods around each pulse.
5. **Filters**: periods outside 0.1–20 ms, consecutive period ratios above 1.3 and amplitude ratios above 1.6 are excluded, as in Praat.

The model requires at least 1 s of voicing and 50 periods in the rolling window, plus enough usable cycles to compute all ten inputs. F0 is displayed separately. The model excludes F0 and absolute jitter to limit speaker confounding.

### Model

`scripts/train_model.py` fits L2-regularised, class-balanced logistic regression. The ONNX graph clamps raw inputs to their training ranges, logs ratio features, and standardises all features. Its `features` input is float32 [N, 10]. Its `probabilities` output is [N, 2] in class order [healthy, Parkinson's]. The script checks the export with `onnx.checker` and compares its predictions with scikit-learn.

## Results (subject-grouped cross-validation)

The main evaluation uses 20 repeats of stratified, subject-grouped five-fold cross-validation. Inside each training fold, an inner grouped split chooses the model family (logistic regression, random forest, gradient boosting, or an eight-unit MLP) and C, and the winner is refit on that fold. Test subjects are never used to choose, so the score covers the whole procedure, model choice included. Logistic regression won in all 100 outer folds. Scores use a 0.5 threshold. AUC, balanced accuracy, and specificity are summarised over 92 of the 100 folds with both classes. See [`results/metrics.json`](results/metrics.json).

| Recording level, per fold | Accuracy | Balanced acc. | ROC AUC | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- |
| **VoxPath model (10 live features)** | 0.700 ± 0.130 | **0.712 ± 0.146** | **0.760 ± 0.185** | 0.686 ± 0.186 | 0.734 ± 0.316 |
| Majority class ("always Parkinson's") | 0.753 ± 0.137 | 0.500 | 0.500 | 1.000 | 0.000 |

Other views of the same model:

| | Accuracy | Balanced acc. | ROC AUC | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- |
| Pooled out-of-fold, recording level (± std over repeats) | 0.702 ± 0.024 | 0.711 ± 0.046 | 0.716 ± 0.061 | 0.692 ± 0.020 | 0.730 ± 0.095 |
| Subject level (mean score per person, ± std over repeats) | 0.730 ± 0.041 | 0.747 ± 0.060 | 0.733 ± 0.067 | 0.713 ± 0.040 | 0.781 ± 0.114 |
| Leave-one-subject-out, subject level | 0.750 | 0.792 | 0.771 | 0.708 | 0.875 |

The model trades raw accuracy for higher balanced accuracy. Test folds have at most two healthy subjects, so specificity varies widely.

For reference only (not used to choose), each family scored on its own in the outer folds: random forest, gradient boosting, and the MLP reached mean AUCs of 0.669, 0.597, and 0.706, with specificity around 0.2.

| | ROC AUC | Balanced acc. |
| --- | --- | --- |
| All 22 dataset columns, incl. nonlinear measures the engine cannot compute | 0.801 ± 0.156 | 0.656 ± 0.164 |
| 10 live features, **row-level CV that leaks subjects** (do not cite) | 0.804 ± 0.066 | 0.752 ± 0.064 |

### Extractor parity with Praat

`scripts/check_extractor_parity.py` synthesises sustained vowels, analyses each with the C++ extractor and with Praat 6.1.38's voice report (via parselmouth), and writes `results/extractor_parity.json`. Pulse tracking, period filtering, and the amplitude tier follow Praat's `Sound_Pitch_to_PointProcess_cc`, `PointProcess_isPeriod`, and `AmplitudeTier_getShimmer_*`.

**Regular voices**: 36 vowels, F0 110/210 Hz × Gaussian jitter × shimmer × noise.

| Feature | Median error | Max error |
| --- | --- | --- |
| Jitter local / RAP / PPQ5 | 0.04% / 0.08% / 0.05% | 0.30% / 0.61% / 0.41% |
| Shimmer local / dB | 0.01% / 0.04% | 0.04% / 0.21% |
| APQ3 / APQ5 / APQ11 | 0.01% / 0.01% / 0.01% | 0.03% / 0.03% / 0.04% |
| NHR | 0.05% | 0.23% |
| HNR | 0.005 dB | 0.02 dB |

**Irregular voices**: 16 vowels with occasional 1.45× cycles and/or a 200 ms voice break.

| Feature | Median error | Max error |
| --- | --- | --- |
| Jitter local / RAP / PPQ5 | 0.05% / 0.11% / 0.08% | 1.86% / 1.24% / 2.15% |
| Shimmer local / dB | 0.05% / 0.16% | 2.38% / 3.58% |
| APQ3 / APQ5 / APQ11 | 0.03% / 0.12% / 0.06% | 4.04% / 9.47% / 15.76% |
| NHR | 0.21% | 22.12% |
| HNR | 0.005 dB | 0.15 dB |

The largest irregular-voice errors come from noiseless voice breaks. There the pitch tracker voices a few frames at the edges of the digital-silence gap that Praat leaves unvoiced, which shifts mean F0 and NHR and adds or drops a few pulses. With background noise added, the voice-break cases agree within 0.25%, except APQ5/APQ11 in one case (1.3% / 4.7%).

On synthetic vowels with independent per-cycle jitter, both extractors report about 0.47× the source jitter because the centred correlation window blends adjacent periods.

## Limitations

*   **Small dataset**: 195 recordings from 32 people, only 8 of them healthy. Expect wide uncertainty; the numbers above are not evidence of clinical performance.
*   **Recording conditions.** Cross-validation uses the dataset's precomputed columns. The synthetic Praat comparison checks extractor behaviour on controlled signals. Consumer microphones, room noise, Bluetooth, and browser audio processing can change live measurements, especially HNR.
*   **Confounds**: the dataset is not matched for sex or age, and there is no independent test set.
*   **Not a diagnosis**: VoxPath is a research and engineering demo. Its score is a model output on a tiny dataset and must not be used for any medical decision.

## Prerequisites

This project was developed on macOS.

### System Libraries
For the native C++ version (CLI), you will need:
```bash
brew install cmake portaudio fftw onnxruntime
```

For the Web/Wasm version, you will need the Emscripten SDK:
```bash
brew install emscripten
```

### Python (training and evaluation only)
```bash
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
```

## How to Build and Run

### 1. Data and model (optional: the trained model is committed)
```bash
.venv/bin/python scripts/fetch_dataset.py   # UCI data -> data/parkinsons/
.venv/bin/python scripts/train_model.py     # -> web/public/voxpath_model.onnx, results/metrics.json
```

### Running the Web App (Recommended)

1.  **Configure and Build Wasm** (writes `web/public/voxpath.js` and `voxpath.wasm`):
    ```bash
    emcmake cmake -S . -B build_wasm
    cmake --build build_wasm
    ```

2.  **Start the Dev Server**:
    ```bash
    cd web
    npm install
    npm run dev
    ```
    Open `http://localhost:5173`, optionally click **Calibrate Silence**, then **Start Microphone** and hold a steady "ahh" for 2–3 seconds.

### Running the Native CLI

1.  **Compile**:
    ```bash
    cmake -S . -B build
    cmake --build build
    ```

2.  **Run** (the model path defaults to `web/public/voxpath_model.onnx`):
    ```bash
    ./build/VoxPath [path/to/model.onnx]
    ```

### Verification
```bash
./build/VoxPathOffline selftest                 # synthetic vowels with known jitter/shimmer/noise (also: ctest --test-dir build)
./build/VoxPathOffline synth --out a.wav --f0 130 --jitter 1 --shimmer 6 --hnr 15
./build/VoxPathOffline analyze a.wav            # features + P(Parkinson's) for any WAV file
.venv/bin/python scripts/check_extractor_parity.py   # C++ vs Praat
cd web && npm run verify:pipeline -- ../a.wav --native ../build/VoxPathOffline   # Wasm + ORT Web vs native
```

### Troubleshooting
*   CMake compiler check fails with `tapi error: malformed file ... unknown architecture`: the Command Line Tools SDK is newer than the linker. Point CMake at Xcode's SDK: `-DCMAKE_OSX_SYSROOT=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk`.
*   `emcmake` reports a missing config or needs Python ≥ 3.10: run `emcc --generate-config` (or set `EM_CONFIG`), and set `EMSDK_PYTHON` to a Python 3.10+ interpreter.

## Project Structure

*   `src/`: C++ implementation. `VoiceAnalyzer` (pitch, pulses, jitter/shimmer/HNR), `Autocorrelator` (FFTW or `SimpleFFT`), `FeatureExtractor` (streaming 2 s window), `ModelFeatures.h` (model input layout), `InferenceEngine` (ONNX Runtime), `AudioCapture` (PortAudio), and the Wasm bindings.
*   `include/`: Shared headers including the lock-free RingBuffer.
*   `tools/`: `VoxPathOffline` (WAV analysis, vowel synthesiser, self-test).
*   `web/`: The React + Vite frontend application; `web/scripts/verify-pipeline.mjs` runs the browser pipeline headlessly in Node.
*   `web/public/`: Houses the compiled `.wasm` and the `.onnx` model (shared with the native build).
*   `scripts/`: dataset download, training/evaluation/export, and the Praat parity check.
*   `results/`: grouped-CV metrics and extractor parity results.

## Reflections

Building the Wasm bridge taught me how to manage memory across JavaScript and C++. Training the model meant comparing features on the same audio and keeping each speaker on one side of the evaluation split.
