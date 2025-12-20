import { useState, useRef, useEffect, useCallback } from 'react';
import * as ort from 'onnxruntime-web';

declare global {
    interface Window {
        Module: any;
    }
}

export interface VoxPathFeatures {
    f0: number;
    amplitude: number;
    jitter: number;
    shimmer: number;
}

export const useVoxPath = () => {
    const [isReady, setIsReady] = useState(false);
    const [isRecording, setIsRecording] = useState(false);
    const [features, setFeatures] = useState<VoxPathFeatures>({ f0: 0, amplitude: 0, jitter: 0, shimmer: 0 });
    const [probability, setProbability] = useState<number>(0);
    const [rawData, setRawData] = useState<Float32Array | null>(null);

    const audioContextRef = useRef<AudioContext | null>(null);
    const workletNodeRef = useRef<AudioWorkletNode | null>(null);
    const wasmProcessorRef = useRef<any>(null);
    const ortSessionRef = useRef<ort.InferenceSession | null>(null);
    const moduleRef = useRef<any>(null); // Store module instance

    // Initialize Wasm and Model
    useEffect(() => {
        const waitForModule = (): Promise<any> => {
            return new Promise((resolve) => {
                const check = () => {
                    console.log("[INIT] Checking for window.Module...", typeof window.Module);
                    if (typeof window.Module === 'function') {
                        resolve(window.Module);
                    } else if (window.Module && window.Module.WasmProcessor) {
                        // Already instantiated
                        resolve(window.Module);
                    } else {
                        setTimeout(check, 100); // Retry in 100ms
                    }
                };
                check();
            });
        };

        const init = async () => {
            try {
                console.log("[INIT] Starting initialization...");

                // Wait for the voxpath.js script to set window.Module
                const ModuleFactory = await waitForModule();
                console.log("[INIT] Module factory found, type:", typeof ModuleFactory);

                let moduleInstance;
                if (typeof ModuleFactory === 'function') {
                    console.log("[INIT] Calling Module() factory...");
                    moduleInstance = await ModuleFactory();
                } else {
                    moduleInstance = ModuleFactory;
                }

                if (moduleInstance) {
                    moduleRef.current = moduleInstance;
                    window.Module = moduleInstance; // Keep global reference

                    console.log("[INIT] Module HEAPF32 exists:", !!moduleInstance.HEAPF32);
                    console.log("[INIT] WasmProcessor class exists:", !!moduleInstance.WasmProcessor);

                    wasmProcessorRef.current = new moduleInstance.WasmProcessor(44100, 1024);
                    console.log("[INIT] WasmProcessor instance created");
                } else {
                    console.error("[INIT] Module not found!");
                }

                // TEMPORARILY DISABLED: ONNX loading has wasm issues with Vite
                // Will fix after verifying audio visualization works
                console.log("[INIT] Skipping ONNX for now (will add back)");
                /*
                try {
                    ortSessionRef.current = await ort.InferenceSession.create('/voxpath_model.onnx');
                    console.log("[INIT] ONNX Model Loaded");
                } catch (e) {
                    console.error("[INIT] ONNX load failed:", e);
                }
                */

                setIsReady(true);
                console.log("[INIT] Ready!");
            } catch (e) {
                console.error("[INIT] Failed:", e);
            }
        };

        init();

        return () => {
            if (audioContextRef.current) {
                audioContextRef.current.close();
            }
        };
    }, []);

    const start = useCallback(async () => {
        if (!isReady || isRecording) {
            console.log("[START] Blocked: isReady=", isReady, "isRecording=", isRecording);
            return;
        }

        try {
            console.log("[START] Creating AudioContext...");
            const ctx = new AudioContext({ sampleRate: 44100 });
            audioContextRef.current = ctx;
            console.log("[START] AudioContext state:", ctx.state);

            console.log("[START] Loading AudioWorklet module...");
            await ctx.audioWorklet.addModule('/audio-processor.js');
            console.log("[START] AudioWorklet loaded");

            console.log("[START] Requesting microphone...");
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            console.log("[START] Got stream, tracks:", stream.getAudioTracks().length);

            const source = ctx.createMediaStreamSource(stream);
            const worklet = new AudioWorkletNode(ctx, 'voxpath-processor');

            let messageCount = 0;
            worklet.port.onmessage = async (event) => {
                messageCount++;
                const inputData: Float32Array = event.data;

                // Log first few messages to avoid spam
                if (messageCount <= 5) {
                    console.log(`[MSG ${messageCount}] Received chunk, length:`, inputData.length, "sample[0]:", inputData[0]);
                }

                // Update raw data for visualization (this should trigger waveform)
                setRawData(new Float32Array(inputData));

                // Skip Wasm if not ready
                if (!wasmProcessorRef.current) {
                    console.warn("[MSG] Wasm processor not ready");
                    return;
                }

                try {
                    const ptr = wasmProcessorRef.current.allocBuffer(inputData.length);

                    if (moduleRef.current?.HEAPF32) {
                        moduleRef.current.HEAPF32.set(inputData, ptr >> 2);
                    } else {
                        console.error("[MSG] HEAPF32 not available!");
                        wasmProcessorRef.current.freeBuffer(ptr);
                        return;
                    }

                    const feats = wasmProcessorRef.current.processPtr(ptr, inputData.length);
                    wasmProcessorRef.current.freeBuffer(ptr);

                    if (messageCount <= 5) {
                        console.log(`[MSG ${messageCount}] Features:`, feats);
                    }

                    setFeatures(feats);

                    // TEMPORARILY DISABLED: ONNX inference
                    /*
                    if (feats.f0 > 0 && ortSessionRef.current) {
                        const normPitch = feats.f0 / 300.0;
                        const normAmp = feats.amplitude;
                        const tensor = new ort.Tensor('float32', [normPitch, normAmp], [1, 2]);
                        const results = await ortSessionRef.current.run({ input: tensor });
                        const prob = results.output.data[1] as number;
                        setProbability(prob);
                    }
                    */
                } catch (e) {
                    console.error("[MSG] Processing error:", e);
                }
            };

            source.connect(worklet);
            worklet.connect(ctx.destination);
            workletNodeRef.current = worklet;

            setIsRecording(true);
            console.log("[START] Recording started!");
        } catch (e) {
            console.error("[START] Error:", e);
        }
    }, [isReady, isRecording]);

    const stop = useCallback(() => {
        console.log("[STOP] Stopping...");
        if (audioContextRef.current) {
            audioContextRef.current.close();
            audioContextRef.current = null;
        }
        setIsRecording(false);
    }, []);

    return { isReady, isRecording, features, probability, rawData, start, stop };
};
