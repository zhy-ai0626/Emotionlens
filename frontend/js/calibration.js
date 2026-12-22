/* Neutral baseline (settings drawer): correct one person's resting face.

   The server owns the state (NeutralCalibrator in backend/engine_fer.py) and
   sends it as neutral_calib messages; calibrationView() turns it into what
   the drawer shows. The main button becomes Cancel while collecting, so it
   keeps keyboard focus and there is always a way out.                      */

import { setText, setHidden } from './dom.js';

const IDLE = { status: 'idle', progress: 0, error: null };
const NOTE_MS = 2500;
const NOTES = {
  offline: 'Not connected to the server. Try again in a moment.',
  camera: 'The camera is not running.',
};

const ERRORS = {
  no_face: 'No steady face was found. Face the camera and try again.',
  left: 'The calibrated person left the picture, so their baseline was removed.',
  interrupted: 'Stopped because a recording started. Calibrate before you record.',
  recording: 'A recording is still running. Stop it first.',
};

/** Pure: server state → labels and visibility. */
export function calibrationView(state, { locked = false, note = null } = {}) {
  const collecting = state.status === 'collecting';
  const active = state.status === 'active';
  const error = ERRORS[state.error] || '';
  let text;
  if (note) text = NOTES[note];
  else if (collecting) {
    text = state.progress > 0 ? 'Keep a relaxed, neutral face…' : 'Looking for a face…';
  } else if (locked) text = 'Locked while a session is recording.';
  else if (error) text = error;
  else if (active) text = 'On for the calibrated person only. Other people are not affected.';
  else text = 'If your resting face reads as an emotion, hold a neutral face for 3 seconds. Uses the person you follow, or the largest face.';
  return {
    text,
    collecting,
    progress: state.progress || 0,
    button: collecting ? 'Cancel' : active ? 'Recalibrate' : 'Calibrate neutral face',
    action: collecting ? 'cancel' : 'start',
    disabled: locked && !collecting,
    canReset: active && !collecting,
  };
}

export class CalibrationControl {
  /**
   * @param {(msg: object) => boolean} send
   * @param {() => boolean} cameraReady  without frames the server can't calibrate
   */
  constructor(send, cameraReady) {
    this.send = send;
    this.cameraReady = cameraReady;
    this.state = IDLE;
    this.locked = false;
    this.note = null;
    const $ = (id) => document.getElementById(id);
    this.el = {
      button: $('calib-start'), reset: $('calib-reset'), bar: $('calib-progress'), text: $('calib-status'),
    };
    this.el.button.addEventListener('click', () => this.request(this.view.action));
    this.el.reset.addEventListener('click', () => {
      this.request('clear');
      this.el.button.focus();          // Reset is about to be hidden
    });
    this.render();
  }

  get view() { return calibrationView(this.state, this); }

  request(action) {
    this.note = action === 'start' && !this.cameraReady() ? 'camera'
      : this.send({ type: 'calibrate_neutral', action }) ? null : 'offline';
    this.render();
    clearTimeout(this.noteTimer);
    if (this.note) this.noteTimer = setTimeout(() => { this.note = null; this.render(); }, NOTE_MS);
  }

  /** The camera stopped: no more frames will arrive to finish or time out. */
  cameraEnded() {
    if (this.view.collecting) this.request('cancel');
  }

  /** neutral_calib message, or nothing after a disconnect (state is per connection). */
  update(msg = IDLE) {
    this.state = msg;
    this.render();
  }

  /** While the visible lens records. The server enforces this for hidden ones too. */
  setLocked(locked) {
    if (locked === this.locked) return;
    this.locked = locked;
    this.render();
  }

  render() {
    const { el, view } = this;
    setText(el.button, view.button);
    el.button.disabled = view.disabled;
    setHidden(el.reset, !view.canReset);
    el.reset.disabled = this.locked;
    setHidden(el.bar, !view.collecting);
    el.bar.value = view.progress;
    setText(el.text, view.text);
  }
}
