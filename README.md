# VoxPath

VoxPath is a real-time audio processing engine I built to explore the intersections of low-level systems engineering, digital signal processing (DSP), and machine learning. The goal of this project was to handle raw audio data with minimal overhead and apply predictive models to voice features in real-time.

## Project Overview

This engine is designed to capture audio from a microphone, process it to extract specific spectral characteristics (like pitch and amplitude), and then use those characteristics as inputs for a machine learning model. Throughout this project, I focused on solving common systems challenges like thread safety in high-priority contexts and minimizing latency between hardware capture and software inference.

## Technical Highlights

The project implementation covers several core concepts:

*   **Lock-Free Concurrency**: Used a Single-Producer Single-Consumer (SPSC) ring buffer with C++17 atomic memory ordering (acquire/release). This allows the audio callback to communicate with the processing thread without using mutexes, which prevents priority inversion and audio "glitches."
*   **Real-Time Audio I/O**: Integrated PortAudio to handle cross-platform audio streams. The implementation ensures that the audio callback is completely free of memory allocations or blocking calls to meet strict real-time requirements.
*   **Signal Processing**: Utilized FFTW3 to perform Fast Fourier Transforms. I implemented a Hamming window to reduce spectral leakage before extracting the fundamental frequency (F0) from the magnitude spectrum.
*   **Inference Pipeline**: Integrated the ONNX Runtime C++ API to run neural network models exported from PyTorch. This allows for real-time diagnostics based on the extracted audio features.

## Prerequisites

This project was developed and tested on macOS (Apple Silicon).

### System Libraries
You will need to install the following via Homebrew:

```bash
brew install cmake portaudio fftw onnxruntime
```

### Python Environment
To generate or modify the ML model, you will need PyTorch and the ONNX library:

```bash
pip3 install torch torchvision onnx
```

## How to Build and Run

1.  **Generate the Model**: First, run the script to export the dummy diagnostic model to ONNX format.
    ```bash
    python3 scripts/generate_model.py
    ```

2.  **Compile the Project**:
    ```bash
    mkdir build && cd build
    cmake ..
    make
    ```

3.  **Run the Engine**:
    ```bash
    ./VoxPath
    ```

## Project Structure

*   `src/`: Contains the C++ implementation files for audio capture, feature extraction, and the inference engine.
*   `include/`: Contains the lock-free RingBuffer header.
*   `scripts/`: Python scripts for model definition and ONNX export.
*   `voxpath_model.onnx`: The exported model used by the C++ engine.

## Reflections and Future Work

Building this project taught me a lot about the importance of cache alignment and memory barriers in multi-threaded systems. In the future, I hope to expand the signal processing capabilities to include more complex biomarkers like Jitter and Shimmer calculations and perhaps explore more efficient inference providers like the Apple CoreML EP for ONNX Runtime.
