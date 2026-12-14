class PCMProcessor extends AudioWorkletProcessor {
    constructor() {
        super()
        this.chunk = new DataView(new ArrayBuffer(640))
        this.sampleCount = 0
    }

    process(inputs) {
        const samples = inputs[0]?.[0]
        if (!samples) return true

        for (const sample of samples) {
            const value = Math.max(-1, Math.min(1, sample))
            this.chunk.setInt16(this.sampleCount * 2, Math.round(value * 32767), true)
            this.sampleCount += 1

            if (this.sampleCount === 320) {
                this.port.postMessage(this.chunk.buffer)
                this.sampleCount = 0
            }
        }

        return true
    }
}

registerProcessor("pcm-processor", PCMProcessor)