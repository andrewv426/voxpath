# VoxPath

VoxPath is a real-time audio processing engine I built to explore the intersections of low-level systems engineering, digital signal processing (DSP), and machine learning. The project has evolved from a C++ CLI tool into a modern web application using WebAssembly and React.

It is a **screening research demo**: it measures classic voice-perturbation biomarkers (jitter, shimmer, harmonics-to-noise ratio) from a sustained "ahh" and runs a small classifier trained on the UCI Parkinson's voice dataset. **It is not a diagnostic or medical device**, and its score is not a diagnosis (see [Limitations](#limitations)).

## Project Overview

This engine captures audio from a microphone, measures cycle-to-cycle voice perturbation over a rolling 2-second window, and feeds those measures to a machine learning model. The same C++ extractor runs natively (PortAudio + ONNX Runtime) and in the browser (Emscripten WebAssembly + ONNX Runtime Web). My primary focus was solving systems challenges like lock-free concurrency, real-time safety, and cross-platform porting via WebAssembly, and making sure the live features are computed exactly the way the training data was.

## Technical Highlights

The project implementation covers several core concepts:

*   **WebAssembly Migration**: Ported the core C++ signal processing logic to the browser using Emscripten. I implemented a custom, lightweight in-place FFT to replace heavy native dependencies, significantly reducing the Wasm binary size (FFTW3 is still used natively; both builds share the same extractor code).
*   **Lock-Free Concurrency**: Used a Single-Producer Single-Consumer (SPSC) ring buffer with C++17 atomic memory ordering (acquire/release) in the native version to prevent audio "glitches" without using mutexes. The PortAudio callback only copies samples into the ring; all analysis runs on the processing thread.
*   **Praat-equivalent voice analysis**: Autocorrelation pitch tracking with a Viterbi path, glottal-pulse detection by cycle-to-cycle cross-correlation, and Praat's jitter/shimmer/HNR formulas. On synthetic vowels the C++ output matches Praat's voice report to within 1% on every model feature (`results/extractor_parity.json`).
*   **React + Vite Integration**: Built a modern frontend that leverages a custom React hook (`useVoxPath`) to manage the lifecycle of the Wasm module and Audio Worklet threads.
*   **Real-Time Inference**: ONNX Runtime (C++) and ONNX Runtime Web run the same exported model; the native and browser builds agree to within 1e-6 on the output probability.

## Dataset and model

### Dataset

[UCI "Parkinsons" dataset](https://archive.ics.uci.edu/dataset/174/parkinsons) (Oxford Parkinson's Disease Detection Dataset, CC BY 4.0): 195 sustained-vowel recordings. The recording names contain 32 subject IDs (24 with Parkinson's, 8 healthy; the UCI description says 31/23), with about 6 recordings per person. `scripts/fetch_dataset.py` downloads it into `data/` (gitignored) and checks SHA-256 hashes.

> Little MA, McSharry PE, Roberts SJ, Costello DAE, Moroz IM. *Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection.* BioMedical Engineering OnLine 6:23 (2007).
>
> Little MA, McSharry PE, Hunter EJ, Ramig LO. *Suitability of dysphonia measurements for telemonitoring of Parkinson's disease.* IEEE Transactions on Biomedical Engineering 56(4):1015–1022 (2009).

**Why this dataset and not "Parkinson Speech Dataset with Multiple Types of Sound Recordings" (Sakar et al. 2013):** every recording in the Little et al. set is a sustained vowel, which is exactly what the live demo asks the user to produce, and its MDVP-named columns are per-cycle measures that can be computed from a live microphone. The dataset follows Praat's voice-report definitions exactly (`Jitter:DDP` = 3 × `MDVP:RAP` and `Shimmer:DDA` = 3 × `Shimmer:APQ3` in every row), so the extractor can be validated against Praat itself. Most of the Sakar recordings are words, numbers and short sentences, where cycle-level perturbation measures mean something different.

### Features (computed live, same definitions as the dataset)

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

Pipeline (`src/VoiceAnalyzer.cpp`, all following Praat):
1. **Pitch**: 40 ms Hann-windowed frames every 10 ms; autocorrelation via FFT (Wiener–Khinchin), divided by the window's own autocorrelation (Boersma 1993); up to 4 candidates per frame plus an unvoiced candidate; Viterbi path with octave-jump and voiced/unvoiced costs. Range 75–600 Hz.
2. **Harmonicity**: r is the normalised autocorrelation of each voiced frame's chosen candidate (what Praat's voice report averages).
3. **Glottal pulses**: seeded at the waveform extremum in the middle of each voiced stretch, then followed backward and forward by normalised cross-correlation between adjacent one-period windows (search 0.8–1.25 periods, parabolic sub-sample refinement), as in Praat's "To PointProcess (periodic, cc)".
4. **Amplitudes**: Hann-windowed RMS over ±0.2 of the adjacent periods around each pulse.
5. **Filters**: periods outside 0.1–20 ms, consecutive period ratios above 1.3 and amplitude ratios above 1.6 are excluded, as in Praat.

Features are reported once the last 2 s contain at least 1 s of voicing and 50 periods. F0 is shown in the UI but not given to the model: in this dataset 5 of the 8 healthy speakers have high (likely female) voices, so F0 and absolute jitter would mostly teach the model sex rather than Parkinson's. The nonlinear measures (RPDE, DFA, D2, spread1/2, PPE) are not computed live and are not used.

### Model

Logistic regression (L2, class-balanced) in `scripts/train_model.py`. Each feature is clamped to its training range and the ratio features are log-transformed and standardised, all inside the ONNX graph, so the C++ and JS callers pass raw measures. The graph uses only standard ONNX ops (opset 13, IR 8): input `features` float32 [N, 10], output `probabilities` [N, 2] = [P(healthy), P(Parkinson's)]. The export is checked with `onnx.checker` and against scikit-learn on held-out subjects (max difference 1e-7).

## Results (subject-grouped cross-validation)

A recording-level random split puts the same person in train and test and inflates accuracy, so every number below keeps each subject entirely in train or test. Protocol: 20× repeated stratified subject-grouped 5-fold CV; the regularisation strength C is tuned by an inner grouped CV inside each training fold (nested). Values are mean ± std over test folds (AUC, balanced accuracy and specificity over the 92 of 100 folds that contain a healthy subject). Threshold 0.5. Full output: [`results/metrics.json`](results/metrics.json).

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

How to read this: raw accuracy is *below* the 75% you get by always answering "Parkinson's", because the dataset is 75% Parkinson's recordings and the model is class-balanced. The model's value is in balanced accuracy (0.71 vs 0.50) and ranking (AUC ≈ 0.72–0.76). The fold-to-fold spread is large because each test fold holds only one or two healthy people.

Model comparison on the same folds (per fold): random forest AUC 0.669, gradient boosting 0.597, 8-unit MLP 0.706, all with specificity ≈ 0.2, so the simpler logistic regression was kept. For reference only (not deployable or not valid):

| | ROC AUC | Balanced acc. |
| --- | --- | --- |
| All 22 dataset columns, incl. nonlinear measures the engine cannot compute | 0.801 ± 0.156 | 0.656 ± 0.164 |
| 10 live features, **row-level CV that leaks subjects** (do not cite) | 0.804 ± 0.066 | 0.752 ± 0.064 |

### Extractor parity with Praat

`scripts/check_extractor_parity.py` synthesises 36 sustained vowels (F0 110/210 Hz × jitter × shimmer × noise), analyses each with the C++ extractor and with Praat 6.1.38's voice report (via parselmouth), and writes `results/extractor_parity.json`:

| Feature | Median error | Max error |
| --- | --- | --- |
| Jitter local / RAP / PPQ5 | 0.12% / 0.15% / 0.18% | 0.60% / 0.66% / 0.82% |
| Shimmer local / dB | 0.13% / 0.16% | 0.86% / 0.82% |
| APQ3 / APQ5 / APQ11 | 0.13% / 0.08% / 0.08% | 0.61% / 0.51% / 0.43% |
| NHR | 0.05% | 0.23% |
| HNR | 0.005 dB | 0.02 dB |

Like Praat, the centred one-period cross-correlation window blends adjacent periods, so on synthetic vowels with independent per-cycle jitter both report about 0.47× the source jitter. The model was trained on Praat-style values, so matching Praat (not the synthetic ground truth) is what matters.

## Limitations

*   **Small dataset**: 195 recordings from 32 people, only 8 of them healthy. Expect wide uncertainty; the numbers above are not evidence of clinical performance.
*   **Recording conditions**: the training data are lab recordings of sustained vowels. Consumer microphones, room noise, Bluetooth and browser audio processing all change jitter, shimmer and especially HNR. The web app turns off echo cancellation, noise suppression and auto-gain, and the model clamps out-of-range inputs, but the domain shift remains.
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

This project taught me a lot about the nuances of memory management across high-level (JS/React) and low-level (C++) boundaries. Building the Wasm bridge and managing the Audio Worklet thread synchronization was particularly challenging, but it reinforced my understanding of how to build performant, specialized tools for the modern web. Adding a real model showed me how much of the work is feature parity and honest evaluation: matching Praat's definitions cycle by cycle, and keeping each speaker on one side of every train/test split.
