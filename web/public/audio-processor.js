class VoxPathProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        this.chunkSize = 1024;
        this.buffer = new Float32Array(this.chunkSize);
        this.index = 0;
    }

    process(inputs, outputs, parameters) {
        const input = inputs[0];
        if (input && input.length > 0) {
            const channelData = input[0];

            for (let i = 0; i < channelData.length; i++) {
                this.buffer[this.index] = channelData[i];
                this.index++;

                if (this.index >= this.chunkSize) {
                    // Send full chunk to main thread
                    console.log("[AudioWorklet] Sending chunk, sample[0]:", this.buffer[0]);
                    this.port.postMessage(this.buffer);
                    this.index = 0;
                }
            }
        }
        return true;
    }
}

registerProcessor('voxpath-processor', VoxPathProcessor);
