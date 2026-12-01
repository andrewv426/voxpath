import { useState, useRef, useEffect, useCallback } from 'react';
import * as ort from 'onnxruntime-web';

// Perturbation values from the extractor are fractions (0.01 is 1%).
export interface VoxPathFeatures {
    updated: boolean;   // a window analysis finished on this chunk
    levelDb: number;    // RMS level of the latest chunk
    f0: number;         // pitch of the latest 40 ms frame (0 if unvoiced)
    valid: boolean;     // enough sustained voicing in the window for the model
    voicedSec: number;
    numPeriods: number;
    f0Mean: number;
    jitter: number;
    jitterAbs: number;  // seconds
    rap: number;
    ppq5: number;
    shimmer: number;
    shimmerDb: number;
    apq3: number;
    apq5: number;
    apq11: number;
    nhr: number;
    hnr: number;        // dB
    modelInput: number[];
}

interface WasmProcessor {
    processPtr(ptr: number, length: number): VoxPathFeatures;
    allocBuffer(size: number): number;
    freeBuffer(ptr: number): void;
    setNoiseThreshold(db: number): void;
    delete(): void;
}

interface VoxPathModule {
    HEAPF32: Float32Array;
    WasmProcessor: new (sampleRate: number) => WasmProcessor;
}

interface AudioCapture {
    context: AudioContext;
    stream?: MediaStream;
    source?: MediaStreamAudioSourceNode;
    worklet?: AudioWorkletNode;
    calibrationTimer?: number;
    processor?: WasmProcessor;
    buffer?: { ptr: number; length: number };
}

interface ModelSession {
    session: ort.InferenceSession;
    pending?: Promise<void>;
}

declare global {
    interface Window {
        Module?: () => Promise<VoxPathModule>;
    }
}

const EMPTY_FEATURES: VoxPathFeatures = {
    updated: false, levelDb: -120, f0: 0, valid: false, voicedSec: 0, numPeriods: 0, f0Mean: 0,
    jitter: 0, jitterAbs: 0, rap: 0, ppq5: 0, shimmer: 0, shimmerDb: 0, apq3: 0, apq5: 0, apq11: 0,
    nhr: 0, hnr: 0, modelInput: [],
};

// Disable browser processing that affects jitter, shimmer, and HNR.
const RAW_AUDIO: MediaStreamConstraints = {
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
};

let moduleLoad: Promise<VoxPathModule> | undefined;

export const useVoxPath = () => {
    const [isReady, setIsReady] = useState(false);
    const [isRecording, setIsRecording] = useState(false);
    const [isCalibrating, setIsCalibrating] = useState(false);
    const [features, setFeatures] = useState<VoxPathFeatures>(EMPTY_FEATURES);
    const [probability, setProbability] = useState<number | null>(null);
    const [rawData, setRawData] = useState<Float32Array | null>(null);
    const [error, setError] = useState<string | null>(null);

    const audioRef = useRef<AudioCapture | null>(null);
    const moduleRef = useRef<VoxPathModule | null>(null);
    const modelRef = useRef<ModelSession | null>(null);
    const noiseThresholdRef = useRef<number | null>(null);

    const releaseAudio = useCallback(() => {
        const capture = audioRef.current;
        if (!capture) return;
        audioRef.current = null;
        window.clearTimeout(capture.calibrationTimer);
        if (capture.worklet) {
            capture.worklet.port.onmessage = null;
            capture.worklet.port.close();
            capture.worklet.disconnect();
        }
        capture.source?.disconnect();
        capture.stream?.getTracks().forEach(track => track.stop());
        void capture.context.close().catch(console.error);
        if (capture.buffer) capture.processor?.freeBuffer(capture.buffer.ptr);
        capture.processor?.delete();
    }, []);

    useEffect(() => {
        let cancelled = false;
        const init = async () => {
            try {
                if (!window.Module) throw new Error('Could not load voxpath.js');
                moduleLoad ??= window.Module();
                const vox = await moduleLoad;
                if (cancelled) return;

                ort.env.wasm.numThreads = 1;
                const session = await ort.InferenceSession.create('/voxpath_model.onnx');
                if (cancelled) {
                    await session.release();
                    return;
                }
                modelRef.current = { session };
                moduleRef.current = vox;
                setIsReady(true);
            } catch (e) {
                if (!cancelled) setError(`Failed to load the extractor or model: ${String(e)}`);
            }
        };

        void init();
        return () => {
            cancelled = true;
            releaseAudio();
            const model = modelRef.current;
            modelRef.current = null;
            if (model) {
                void Promise.resolve(model.pending).then(() => model.session.release()).catch(console.error);
            }
        };
    }, [releaseAudio]);

    const openAudio = useCallback(async (mode: 'calibrate' | 'record') => {
        const vox = moduleRef.current;
        const model = modelRef.current;
        if (!vox || !model || audioRef.current) return;

        setError(null);
        let capture: AudioCapture | undefined;
        try {
            const ctx = new AudioContext({ sampleRate: 44100 });
            const active: AudioCapture = { context: ctx };
            capture = active;
            audioRef.current = active;
            if (mode === 'calibrate') setIsCalibrating(true);

            await Promise.all([ctx.audioWorklet.addModule('/audio-processor.js'), ctx.resume()]);
            if (audioRef.current !== active) return;
            const stream = await navigator.mediaDevices.getUserMedia(RAW_AUDIO);
            if (audioRef.current !== active) {
                stream.getTracks().forEach(track => track.stop());
                return;
            }
            active.stream = stream;
            for (const track of stream.getAudioTracks()) {
                track.addEventListener('ended', () => {
                    if (audioRef.current !== active) return;
                    releaseAudio();
                    setIsRecording(false);
                    setIsCalibrating(false);
                    setError('Microphone disconnected');
                }, { once: true });
            }
            const source = ctx.createMediaStreamSource(stream);
            active.source = source;
            const worklet = new AudioWorkletNode(ctx, 'voxpath-processor');
            active.worklet = worklet;

            if (mode === 'calibrate') {
                let maxRms: number | undefined;
                worklet.port.onmessage = ({ data }: MessageEvent<Float32Array>) => {
                    let sumSq = 0;
                    for (const sample of data) sumSq += sample * sample;
                    maxRms = Math.max(maxRms ?? 0, Math.sqrt(sumSq / data.length));
                };
                source.connect(worklet);
                worklet.connect(ctx.destination);
                active.calibrationTimer = window.setTimeout(() => {
                    if (maxRms === undefined) setError('Calibration received no microphone audio');
                    else noiseThresholdRef.current = 20 * Math.log10(maxRms + 1e-9) + 6;
                    releaseAudio();
                    setIsCalibrating(false);
                }, 1000);
                return;
            }

            const processor = new vox.WasmProcessor(ctx.sampleRate);
            active.processor = processor;
            if (noiseThresholdRef.current !== null) processor.setNoiseThreshold(noiseThresholdRef.current);
            setProbability(null);
            setFeatures(EMPTY_FEATURES);
            setRawData(null);

            let scoreVersion = 0;
            const runModel = async (input: number[], version: number) => {
                const { session } = model;
                try {
                    const tensor = new ort.Tensor('float32', Float32Array.from(input), [1, input.length]);
                    const results = await session.run({ [session.inputNames[0]]: tensor });
                    if (audioRef.current !== active || version !== scoreVersion) return;
                    const probs = results[session.outputNames[0]].data;
                    if (!(probs instanceof Float32Array) || probs.length !== 2) {
                        throw new Error('Expected two float32 probabilities');
                    }
                    setProbability(probs[1]);
                    setError(null);
                } catch (e) {
                    if (audioRef.current !== active || version !== scoreVersion) return;
                    setProbability(null);
                    setError(`Inference failed: ${String(e)}`);
                }
            };

            worklet.port.onmessage = ({ data }: MessageEvent<Float32Array>) => {
                setRawData(data);
                try {
                    if (active.buffer?.length !== data.length) {
                        const ptr = processor.allocBuffer(data.length);
                        if (!ptr) throw new Error('Could not allocate the audio buffer');
                        if (active.buffer) processor.freeBuffer(active.buffer.ptr);
                        active.buffer = { ptr, length: data.length };
                    }
                    const { ptr } = active.buffer;
                    vox.HEAPF32.set(data, ptr >>> 2);

                    const feats = processor.processPtr(ptr, data.length);
                    setFeatures(feats);
                    if (!feats.updated) return;
                    if (!feats.valid) {
                        scoreVersion++;
                        setProbability(null);
                        return;
                    }
                    if (model.pending) return;
                    model.pending = runModel(feats.modelInput, scoreVersion).finally(() => {
                        model.pending = undefined;
                    });
                } catch (e) {
                    releaseAudio();
                    setIsRecording(false);
                    setError(`Audio processing failed: ${String(e)}`);
                }
            };

            source.connect(worklet);
            worklet.connect(ctx.destination);
            setIsRecording(true);
        } catch (e) {
            if (capture && audioRef.current !== capture) return;
            releaseAudio();
            setIsCalibrating(false);
            setError(`Could not start the microphone: ${String(e)}`);
        }
    }, [releaseAudio]);

    const start = () => openAudio('record');
    const calibrate = () => openAudio('calibrate');

    const stop = useCallback(() => {
        releaseAudio();
        setIsRecording(false);
    }, [releaseAudio]);

    return { isReady, isRecording, isCalibrating, features, probability, rawData, error, start, stop, calibrate };
};
