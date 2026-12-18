// AudioWorklet: raw mic samples, untouched, in ~20 ms batches → main thread → WebSocket (binary) to the team recogniser server
class PcmUp extends AudioWorkletProcessor {
  constructor() { super(); this.n = 0; this.size = Math.max(128, Math.round(sampleRate * .02)); this.buf = new Float32Array(this.size); }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0]; if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.buf[this.n++] = ch[i];
      if (this.n === this.size) { this.port.postMessage(this.buf, [this.buf.buffer]); this.buf = new Float32Array(this.size); this.n = 0; }
    }
    return true;
  }
}
registerProcessor('pcm-up', PcmUp);
