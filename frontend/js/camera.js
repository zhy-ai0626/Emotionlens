/* Webcam access and frame capture.

   The capture keeps the camera's aspect ratio (short side scaled to
   CAPTURE_H, never upscaled). The old code always drew into a fixed
   640×480 canvas, which squashed 16:9 cameras horizontally before the
   faces reached the classifier.                                           */

import { CAPTURE_H, CAPTURE_W, FALLBACK_INTERVAL } from './config.js';

export function captureSize(vw, vh, shortSide = CAPTURE_H) {
  if (!(vw > 0 && vh > 0)) return { w: CAPTURE_W, h: CAPTURE_H };
  const scale = Math.min(1, shortSide / Math.min(vw, vh));
  return { w: Math.round(vw * scale), h: Math.round(vh * scale) };
}

/** Turn a getUserMedia failure into a message the user can act on. */
export function describeCameraError(err) {
  switch (err?.name) {
    case 'InsecureContextError':
      return 'The camera only works over HTTPS or on localhost. Open the page via http://localhost:8000 or the https:// share link.';
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Camera permission was denied. Allow the camera in the address bar (or system settings), then press Retry.';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'No usable camera was found. Connect a webcam, then press Retry.';
    case 'NotReadableError':
    case 'AbortError':
      return 'The camera is busy — close other apps that use it (Zoom, Teams, another tab), then press Retry.';
    case 'CameraEndedError':
      return 'The camera stopped (unplugged or turned off). Press Retry to reconnect.';
    default:
      return `Camera error: ${err?.message || err}`;
  }
}

export class Camera {
  /** @param {HTMLVideoElement} video */
  constructor(video) {
    this.video = video;
    this.stream = null;
    this.canvas = document.createElement('canvas');   // off-screen capture buffer
    this.ctx2d = null;
    this.onEnded = null;
    this.cancelLoop = null;
  }

  get ready() {
    return !!this.stream && this.video.readyState >= 2;   // HAVE_CURRENT_DATA
  }

  /** Native frame size of the running stream. */
  size() {
    const s = this.stream?.getVideoTracks()[0]?.getSettings?.() || {};
    return {
      width: this.video.videoWidth || s.width || CAPTURE_W,
      height: this.video.videoHeight || s.height || CAPTURE_H,
    };
  }

  async start() {
    if (!globalThis.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      throw Object.assign(new Error('insecure context'), { name: 'InsecureContextError' });
    }
    this.stop();
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: CAPTURE_W }, height: { ideal: CAPTURE_H }, facingMode: 'user' },
      audio: false,
    });
    this.stream = stream;
    this.video.srcObject = stream;
    await this.video.play();
    stream.getVideoTracks()[0]?.addEventListener('ended', () => {
      if (this.stream !== stream) return;
      this.stop();
      this.onEnded?.();
    });
    return this.size();
  }

  stop() {
    this.cancelLoop?.();
    this.cancelLoop = null;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  /** Draw the current video frame into the capture canvas and return it. */
  grab() {
    if (!this.ready) return null;
    const { width, height } = this.size();
    const { w, h } = captureSize(width, height);
    if (this.canvas.width !== w) this.canvas.width = w;
    if (this.canvas.height !== h) this.canvas.height = h;
    this.ctx2d ||= this.canvas.getContext('2d');
    this.ctx2d.drawImage(this.video, 0, 0, w, h);
    return this.canvas;
  }

  /** Call `cb` once per presented video frame (camera rate), or every
      FALLBACK_INTERVAL ms where requestVideoFrameCallback is missing. */
  startLoop(cb) {
    if (this.cancelLoop) return;
    if (this.video.requestVideoFrameCallback) {
      const stream = this.stream;
      let id;
      const tick = () => {
        if (stream !== this.stream) return;
        id = this.video.requestVideoFrameCallback(tick);
        cb();
      };
      id = this.video.requestVideoFrameCallback(tick);
      this.cancelLoop = () => this.video.cancelVideoFrameCallback?.(id);
    } else {
      const timer = setInterval(cb, FALLBACK_INTERVAL);
      this.cancelLoop = () => clearInterval(timer);
    }
  }
}
