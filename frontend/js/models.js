/* Model registry (GET /models) and the header model picker.

   The model choice is per connection on the server. The picker:
     * fetches /models once (shared with the m7 lens, which used to fetch
       it again every time its panel was built);
     * shows "switching" until model_changed / model_error arrives, and
       reverts if neither arrives within 5 s (e.g. the socket dropped);
     * is locked while a lens session runs (a model switch gives the server
       a fresh face tracker, which would lose the followed person).        */

const PENDING_TIMEOUT_MS = 5000;

let modelsPromise = null;
export function fetchModels() {
  modelsPromise ||= fetch('/models')
    .then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    })
    .catch((err) => {
      modelsPromise = null;            // allow a later retry
      throw err;
    });
  return modelsPromise;
}

export class ModelPicker {
  /**
   * @param {HTMLSelectElement} select
   * @param {(msg: object) => boolean} send
   */
  constructor(select, send) {
    this.select = select;
    this.send = send;
    this.current = null;     // key the server is using for this connection
    this.pending = null;     // key requested, not yet confirmed
    this.pendingTimer = null;
    this.locked = false;
    this.loaded = false;
    select.addEventListener('change', () => this._onChange());
  }

  async init() {
    try {
      const data = await fetchModels();
      const models = Array.isArray(data.models) ? data.models : [];
      if (!models.length) throw new Error('empty model list');
      this.select.replaceChildren(...models.map((m) => {
        const opt = new Option(m.available ? m.label : `${m.label} (missing)`, m.key);
        opt.disabled = !m.available;
        return opt;
      }));
      this.current ??= data.active;
      this.select.value = this.current;
      this.loaded = true;
    } catch (err) {
      console.warn('Model list fetch failed:', err);
      this.select.replaceChildren(new Option('Unavailable', ''));
      this.select.title = 'Could not load the model list';
    }
    this._refresh();
  }

  _onChange() {
    const key = this.select.value;
    if (!key || key === this.current) return;
    if (!this.send({ type: 'set_model', key })) {
      this.select.value = this.current ?? '';
      this._flashError();
      return;
    }
    this.pending = key;
    clearTimeout(this.pendingTimer);
    this.pendingTimer = setTimeout(() => {
      if (!this.pending) return;
      console.warn('No reply to set_model; keeping', this.current);
      this.pending = null;
      this.select.value = this.current ?? '';
      this._flashError();
      this._refresh();
    }, PENDING_TIMEOUT_MS);
    this._refresh();
  }

  /** @returns {boolean} true if the server now uses a different model */
  handleChanged(msg) {
    clearTimeout(this.pendingTimer);
    const prev = this.current;
    if (msg.key) this.current = msg.key;
    this.pending = null;
    if (this.loaded && this.current) this.select.value = this.current;
    this._refresh();
    return prev !== null && prev !== this.current;
  }

  handleError(msg) {
    console.error('Model switch failed:', msg.error);
    clearTimeout(this.pendingTimer);
    this.pending = null;
    this.select.value = this.current ?? '';
    this._flashError();
    this._refresh();
  }

  /** After a reconnect: the new connection starts on the server default. */
  resend() {
    if (this.current) this.send({ type: 'set_model', key: this.current });
  }

  setLocked(locked) {
    if (locked === this.locked) return;
    this.locked = locked;
    this._refresh();
  }

  _refresh() {
    this.select.disabled = !this.loaded || this.locked || !!this.pending;
    this.select.title = this.locked ? 'Model is locked while a session is running'
      : this.pending ? 'Switching model…'
        : this.loaded ? 'Switch active emotion model' : this.select.title;
  }

  _flashError() {
    this.select.classList.remove('error');
    void this.select.offsetWidth;            // restart the animation
    this.select.classList.add('error');
    setTimeout(() => this.select.classList.remove('error'), 1200);
  }
}
