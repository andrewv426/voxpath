import { useState, useRef, useEffect, useCallback } from 'react';
import * as ort from 'onnxruntime-web';

/**
 * Voice measures from the C++ extractor (src/WasmBindings.cpp), computed over
 * the last 2 s of audio. Perturbation values are fractions (0.01 == 1 %).
 */
export interface VoxPathFeatures {
    updated: boolean;   // a 2 s window analysis finished on this chunk
    levelDb: number;    // RMS level of the latest chunk
    f0: number;         // pitch of the latest 40 ms frame (0 if unvoiced)
    valid: boolean;     // enough sustained voicing in the window for the model
    voicedSec: number;
    numPeriods: number;
    f0Mean: number;
    jitter: number;     // MDVP:Jitter(%) (local)
    jitterAbs: number;  // seconds
    rap: number;
    ppq5: number;
    shimmer: number;    // MDVP:Shimmer (local)
    shimmerDb: number;
    apq3: number;
    apq5: number;
    apq11: number;
    nhr: number;
    hnr: number;        // dB
    modelInput: number[];  // already in the model's feature order
}

interface WasmProcessor {
    processPtr(ptr: number, length: number): VoxPathFeatures;
    allocBuffer(size: number): number;
    freeBuffer(ptr: number): void;
    setNoiseThreshold(db: number): void;
    reset(): void;
    delete(): void;
}

interface VoxPathModule {
    HEAPF32: Float32Array;
    WasmProcessor: {
        new (sampleRate: number): WasmProcessor;
        featureNames(): string[];
    };
}

type VoxPathModuleFactory = (options?: object) => Promise<VoxPathModule>;

declare global {
    interface Window {
        Module?: VoxPathModuleFactory | VoxPathModule;
    }
}

const EMPTY_FEATURES: VoxPathFeatures = {
    updated: false, levelDb: -120, f0: 0, valid: false, voicedSec: 0, numPeriods: 0, f0Mean: 0,
    jitter: 0, jitterAbs: 0, rap: 0, ppq5: 0, shimmer: 0, shimmerDb: 0, apq3: 0, apq5: 0, apq11: 0,
    nhr: 0, hnr: 0, modelInput: [],
};

// Browser voice processing (echo cancellation, noise suppression, AGC) rewrites
// exactly the cycle-level detail jitter/shimmer/HNR measure, so turn it off.
const RAW_AUDIO: MediaStreamConstraints = {
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
};

export const useVoxPath = () => {
    const [isReady, setIsReady] = useState(false);
    const [isRecording, setIsRecording] = useState(false);
    const [isCalibrating, setIsCalibrating] = useState(false);
    const [features, setFeatures] = useState<VoxPathFeatures>(EMPTY_FEATURES);
    const [probability, setProbability] = useState<number | null>(null);
    const [rawData, setRawData] = useState<Float32Array | null>(null);
    const [error, setError] = useState<string | null>(null);

    const audioContextRef = useRef<AudioContext | null>(null);
    const streamRef = useRef<MediaStream | null>(null);
    const moduleRef = useRef<VoxPathModule | null>(null);
    const processorRef = useRef<WasmProcessor | null>(null);
    const bufferRef = useRef<{ ptr: number; length: number } | null>(null);
    const ortSessionRef = useRef<ort.InferenceSession | null>(null);
    const inferenceBusyRef = useRef(false);
    const noiseThresholdRef = useRef<number | null>(null);

    const releaseAudio = useCallback(() => {
        streamRef.current?.getTracks().forEach(t => t.stop());
        streamRef.current = null;
        audioContextRef.current?.close();
        audioContextRef.current = null;
        if (processorRef.current) {
            if (bufferRef.current) processorRef.current.freeBuffer(bufferRef.current.ptr);
            processorRef.current.delete();
        }
        processorRef.current = null;
        bufferRef.current = null;
    }, []);

    // Initialize Wasm and Model
    useEffect(() => {
        const waitForModule = (): Promise<VoxPathModuleFactory | VoxPathModule> => {
            return new Promise((resolve) => {
                const check = () => {
                    if (window.Module) {
                        resolve(window.Module);
                    } else {
                        setTimeout(check, 100); // voxpath.js not loaded yet
                    }
                };
                check();
            });
        };

        const init = async () => {
            try {
                const factoryOrModule = await waitForModule();
                const moduleInstance = typeof factoryOrModule === 'function'
                    ? await factoryOrModule()
                    : factoryOrModule;
                moduleRef.current = moduleInstance;
                window.Module = moduleInstance;
                console.log("[INIT] Extractor features:", moduleInstance.WasmProcessor.featureNames().join(', '));

                // The default onnxruntime-web entry (ort.bundle.min.mjs) embeds its JS glue and resolves
                // its .wasm relative to itself (Vite emits it as a build asset), so no wasmPaths override:
                // pointing it at the copies in public/ fails to initialise with onnxruntime-web 1.23.
                // Single-threaded: no worker .mjs to import.
                ort.env.wasm.numThreads = 1;

                ortSessionRef.current = await ort.InferenceSession.create('/voxpath_model.onnx');
                console.log("[INIT] ONNX model loaded:", ortSessionRef.current.inputNames, "->",
                    ortSessionRef.current.outputNames);
                setIsReady(true);
            } catch (e) {
                console.error("[INIT] Failed:", e);
                setError(`Failed to load the extractor or model: ${String(e)}`);
            }
        };

        init();
        return releaseAudio;
    }, [releaseAudio]);

    const runModel = useCallback(async (input: number[]) => {
        const session = ortSessionRef.current;
        if (!session || inferenceBusyRef.current) return;
        inferenceBusyRef.current = true;
        try {
            const tensor = new ort.Tensor('float32', Float32Array.from(input), [1, input.length]);
            const results = await session.run({ [session.inputNames[0]]: tensor });
            const probs = results[session.outputNames[0]].data as Float32Array;
            setProbability(probs[1]); // [P(healthy), P(Parkinson's)]
        } catch (e) {
            console.error("[MODEL] Inference failed:", e);
        } finally {
            inferenceBusyRef.current = false;
        }
    }, []);

    const calibrate = useCallback(async () => {
        if (!isReady || isRecording || isCalibrating) return;

        try {
            setIsCalibrating(true);
            const ctx = new AudioContext({ sampleRate: 44100 });
            await ctx.audioWorklet.addModule('/audio-processor.js');
            const stream = await navigator.mediaDevices.getUserMedia(RAW_AUDIO);
            const source = ctx.createMediaStreamSource(stream);
            const worklet = new AudioWorkletNode(ctx, 'voxpath-processor');

            let maxRms = 0;
            const startTime = Date.now();

            worklet.port.onmessage = (event) => {
                const inputData: Float32Array = event.data;
                let sumSq = 0;
                for (let i = 0; i < inputData.length; i++) {
                    sumSq += inputData[i] * inputData[i];
                }
                maxRms = Math.max(maxRms, Math.sqrt(sumSq / inputData.length));

                // Stop after 1 second of room noise
                if (Date.now() - startTime > 1000) {
                    worklet.disconnect();
                    source.disconnect();
                    stream.getTracks().forEach(t => t.stop());
                    ctx.close();

                    const db = 20 * Math.log10(maxRms + 1e-9);
                    noiseThresholdRef.current = db + 6; // +6dB safety margin
                    console.log(`[CALIBRATE] Floor: ${db.toFixed(1)} dB, gate: ${noiseThresholdRef.current.toFixed(1)} dB`);
                    setIsCalibrating(false);
                }
            };

            source.connect(worklet);
            worklet.connect(ctx.destination);
        } catch (e) {
            console.error("[CALIBRATE] Failed:", e);
            setIsCalibrating(false);
        }
    }, [isReady, isRecording, isCalibrating]);

    const start = useCallback(async () => {
        const vox = moduleRef.current;
        if (!isReady || isRecording || isCalibrating || !vox) return;

        try {
            const ctx = new AudioContext({ sampleRate: 44100 });
            audioContextRef.current = ctx;
            await ctx.audioWorklet.addModule('/audio-processor.js');
            const stream = await navigator.mediaDevices.getUserMedia(RAW_AUDIO);
            streamRef.current = stream;

            // The extractor is built for the context's actual rate (browsers may ignore the request).
            const processor = new vox.WasmProcessor(ctx.sampleRate);
            if (noiseThresholdRef.current !== null) processor.setNoiseThreshold(noiseThresholdRef.current);
            processorRef.current = processor;
            setProbability(null);
            setFeatures(EMPTY_FEATURES);

            const source = ctx.createMediaStreamSource(stream);
            const worklet = new AudioWorkletNode(ctx, 'voxpath-processor');

            worklet.port.onmessage = (event) => {
                const inputData: Float32Array = event.data;
                setRawData(new Float32Array(inputData));

                const proc = processorRef.current;
                if (!proc) return;
                try {
                    // One Wasm-heap buffer per session; JS writes each chunk into it.
                    if (!bufferRef.current || bufferRef.current.length !== inputData.length) {
                        if (bufferRef.current) proc.freeBuffer(bufferRef.current.ptr);
                        bufferRef.current = { ptr: proc.allocBuffer(inputData.length), length: inputData.length };
                    }
                    const { ptr } = bufferRef.current;
                    vox.HEAPF32.set(inputData, ptr >> 2); // re-read HEAPF32: memory growth replaces the view

                    const feats = proc.processPtr(ptr, inputData.length);
                    setFeatures(feats);
                    if (feats.updated) {
                        if (feats.valid) runModel(feats.modelInput);
                        else setProbability(null);
                    }
                } catch (e) {
                    console.error("[MSG] Processing error:", e);
                }
            };

            source.connect(worklet);
            worklet.connect(ctx.destination);
            setIsRecording(true);
        } catch (e) {
            console.error("[START] Error:", e);
            setError(`Could not start the microphone: ${String(e)}`);
            releaseAudio();
        }
    }, [isReady, isRecording, isCalibrating, runModel, releaseAudio]);

    const stop = useCallback(() => {
        releaseAudio();
        setIsRecording(false);
    }, [releaseAudio]);

    return { isReady, isRecording, isCalibrating, features, probability, rawData, error, start, stop, calibrate };
};
