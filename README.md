# VoxPath

VoxPath is a real-time audio processing engine I built to explore the intersections of low-level systems engineering, digital signal processing (DSP), and machine learning. The project has evolved from a C++ CLI tool into a modern web application using WebAssembly and React.

## Project Overview

This engine captures audio from a microphone, processes it to extract specific spectral characteristics (like pitch and amplitude), and then uses those characteristics as inputs for a machine learning model. My primary focus was solving systems challenges like lock-free concurrency, real-time safety, and cross-platform porting via WebAssembly.

## Technical Highlights

The project implementation covers several core concepts:

*   **WebAssembly Migration**: Ported the core C++ signal processing logic to the browser using Emscripten. I implemented a custom, lightweight FFT to replace heavy native dependencies, significantly reducing the Wasm binary size.
*   **Lock-Free Concurrency**: Used a Single-Producer Single-Consumer (SPSC) ring buffer with C++17 atomic memory ordering (acquire/release) in the native version to prevent audio "glitches" without using mutexes.
*   **React + Vite Integration**: Built a modern frontend that leverages a custom React hook (`useVoxPath`) to manage the lifecycle of the Wasm module and Audio Worklet threads.
*   **Real-Time Inference**: Integrated the ONNX Runtime Web API to run neural network models directly in the browser, providing instant diagnostics based on extracted vocal features.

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

## How to Build and Run

### Running the Web App (Recommended)

1.  **Configure and Build Wasm**:
    ```bash
    mkdir build_wasm && cd build_wasm
    emcmake cmake ..
    emmake make
    ```

2.  **Start the Dev Server**:
    ```bash
    cd ../web
    npm install
    npm run dev
    ```
    Open `http://localhost:5173` to view the diagnostic dashboard.

### Running the Native CLI

1.  **Compile**:
    ```bash
    mkdir build && cd build
    cmake ..
    make
    ```

2.  **Run**:
    ```bash
    ./VoxPath
    ```

## Project Structure

*   `src/`: C++ implementation for feature extraction, inference wrappers, and Wasm bindings.
*   `include/`: Shared headers including the lock-free RingBuffer.
*   `web/`: The React + Vite frontend application.
*   `web/public/`: Houses the compiled `.wasm` and `.onnx` model files.
*   `scripts/`: Python utilities for training and exporting the diagnostic model.

## Reflections

This project taught me a lot about the nuances of memory management across high-level (JS/React) and low-level (C++) boundaries. Building the Wasm bridge and managing the Audio Worklet thread synchronization was particularly challenging, but it reinforced my understanding of how to build performant, specialized tools for the modern web.
