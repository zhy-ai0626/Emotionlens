/* WebSocket connection + frame upload with backpressure.

   Frames are sent as one binary message: 8-byte little-endian float64
   timestamp followed by the JPEG bytes (see backend/server.py). The server
   answers every frame exactly once — a "result" or a "dropped" ack — and
   each answer frees one in-flight slot.                                    */

import { warnLimited } from './dom.js';

const RETRY_MIN_MS = 1000;
const RETRY_MAX_MS = 10000;
const REPLY_TIMEOUT_MS = 1000;   // no reply for this long → assume in-flight frames lost
const ENCODE_TIMEOUT_MS = 2000;  // a toBlob() that never calls back must not stall uploads

export class Transport {
  /**
   * @param {object} o
   * @param {string} o.url
   * @param {number} o.maxInflight      frames allowed to await a reply
   * @param {() => void} o.onOpen
   * @param {() => void} o.onClose
   * @param {(msg: object) => void} o.onMessage   every parsed JSON message
   */
  constructor({ url, maxInflight, onOpen, onClose, onMessage }) {
    Object.assign(this, { url, maxInflight, onOpen, onClose, onMessage });
    this.ws = null;
    this.inflight = 0;
    this.encoding = false;            // a JPEG encode (toBlob) is running
    this.encodingSince = 0;
    this.encodeId = 0;
    this.lastReplyTime = performance.now();
    this.retryDelay = RETRY_MIN_MS;
    this.retryTimer = null;
    this.latencyMs = null;            // smoothed frame round trip
  }

  get isOpen() {
    return !!this.ws && this.ws.readyState === WebSocket.OPEN;
  }

  connect() {
    clearTimeout(this.retryTimer);
    this.retryTimer = null;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN ||
                    this.ws.readyState === WebSocket.CONNECTING)) return;
    let ws;
    try {
      ws = new WebSocket(this.url);
    } catch (err) {
      console.warn('WebSocket could not be created:', err);
      this._scheduleReconnect();
      return;
    }
    this.ws = ws;
    ws.onopen = () => {
      this.inflight = 0;
      this.lastReplyTime = performance.now();
      this.retryDelay = RETRY_MIN_MS;
      this.onOpen();
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.inflight = 0;
      this.cancelEncode();
      this.latencyMs = null;
      this.onClose();
      this._scheduleReconnect();
    };
    ws.onerror = () => ws.close();
    ws.onmessage = (evt) => this._receive(evt);
  }

  /** Exponential backoff (1 s → 10 s), reset after a successful open. */
  _scheduleReconnect() {
    if (this.retryTimer) return;
    const delay = this.retryDelay;
    this.retryDelay = Math.min(this.retryDelay * 2, RETRY_MAX_MS);
    this.retryTimer = setTimeout(() => this.connect(), delay);
  }

  _receive(evt) {
    let msg;
    try {
      msg = JSON.parse(evt.data);
    } catch (err) {
      warnLimited('bad-json', 'Bad message from server:', err);
      return;
    }
    if (msg.type === 'result' || msg.type === 'dropped') {
      this.inflight = Math.max(0, this.inflight - 1);
      this.lastReplyTime = performance.now();
    }
    if (msg.type === 'result' && typeof msg.ts === 'number') {
      const rtt = Date.now() - msg.ts * 1000;
      if (rtt >= 0 && rtt < 60000) {
        this.latencyMs = this.latencyMs == null ? rtt : this.latencyMs * 0.8 + rtt * 0.2;
      }
    }
    try {
      this.onMessage(msg);
    } catch (err) {
      warnLimited(`handler:${msg.type}`, `Handler for "${msg.type}" failed:`, err);
    }
  }

  /** Send a control message. Returns false (message dropped) when offline. */
  sendJSON(obj) {
    if (!this.isOpen) return false;
    this.ws.send(JSON.stringify(obj));
    return true;
  }

  /** True if a new frame may be sent now (connection open, not encoding,
      fewer than maxInflight frames awaiting a reply). */
  canSend() {
    if (!this.isOpen) return false;
    const now = performance.now();
    if (this.encoding) {
      if (now - this.encodingSince < ENCODE_TIMEOUT_MS) return false;
      this.cancelEncode();
    }
    if (this.inflight >= this.maxInflight) {
      // Safety net: if replies stopped for a while, assume they're lost.
      if (now - this.lastReplyTime > REPLY_TIMEOUT_MS) this.inflight = 0;
      else return false;
    }
    return true;
  }

  // Ignore late toBlob callbacks after a stop, timeout or reconnection.
  cancelEncode() {
    this.encodeId++;
    if (this.encoding) this.inflight = Math.max(0, this.inflight - 1);
    this.encoding = false;
  }

  /** Encode `canvas` as JPEG and send it. Call only after canSend(). */
  sendFrame(canvas, quality) {
    const id = ++this.encodeId;
    const ts = Date.now() / 1000;
    this.encoding = true;
    this.encodingSince = performance.now();
    this.inflight++;
    const release = () => {
      this.encoding = false;
      this.inflight = Math.max(0, this.inflight - 1);
    };
    try {
      // toBlob encodes off the main thread; binary skips base64 + JSON.
      canvas.toBlob((blob) => {
        if (id !== this.encodeId) return;
        if (!blob || !this.isOpen) { release(); return; }
        this.encoding = false;
        const header = new ArrayBuffer(8);
        new DataView(header).setFloat64(0, ts, true);
        this.ws.send(new Blob([header, blob]));
      }, 'image/jpeg', quality);
    } catch (err) {
      release();
      warnLimited('encode', 'Frame encode failed:', err);
    }
  }
}
