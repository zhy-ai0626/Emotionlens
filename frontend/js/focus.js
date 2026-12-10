/* Which face the user (or a lens) is following.

   One place owns the selection, the "Lost" timer and the set_focus messages.
   Previously this state lived in four loose variables mutated from six
   functions, including a sidebar *render* function that sent messages.

   Track IDs belong to one WebSocket connection (and one model: switching
   model gives the server a fresh tracker), so forget()/clear() must run on
   reconnect and model change.                                              */

export const LOST_TIMEOUT_MS = 5000;

const area = (f) => f.bbox[2] * f.bbox[3];

export class Focus {
  /** @param {(msg: object) => boolean} send */
  constructor(send) {
    this.send = send;
    this.changedAt = -Infinity;
    this.forget();
  }

  /** Drop the selection locally without telling the server. */
  forget() {
    this.selectedId = null;
    this.lostSince = null;
    this.face = null;          // last seen snapshot, shown while "Lost"
  }

  get active() { return this.selectedId !== null; }
  get isLost() { return this.active && this.lostSince !== null; }

  select(face) {
    this.selectedId = face.track_id;
    this.face = face;
    this.lostSince = null;
    this.changedAt = performance.now();
    this.send({ type: 'set_focus', track_id: face.track_id });
  }

  clear({ notify = true } = {}) {
    this.forget();
    this.changedAt = performance.now();
    if (notify) this.send({ type: 'set_focus', track_id: null });
  }

  /** Follow the selected face in a new result; auto-clear after it has
      been missing for LOST_TIMEOUT_MS. */
  sync(faces, now = performance.now()) {
    if (!this.active) return;
    const live = faces.find((f) => f.track_id === this.selectedId);
    if (live) {
      this.face = live;
      this.lostSince = null;
    } else if (this.lostSince === null) {
      this.lostSince = now;
    } else if (now - this.lostSince > LOST_TIMEOUT_MS) {
      this.clear();
    }
  }

  lostSeconds(now = performance.now()) {
    return this.isLost ? (now - this.lostSince) / 1000 : null;
  }

  /** Select the largest face; false when there is none. */
  autoFocusLargest(faces) {
    if (!faces.length) return false;
    this.select(faces.reduce((a, b) => (area(b) > area(a) ? b : a)));
    return true;
  }

  /** True shortly after a local change: results already on the wire were
      computed before the server saw it and must not undo it. */
  changedWithin(ms, now = performance.now()) {
    return now - this.changedAt < ms;
  }
}
