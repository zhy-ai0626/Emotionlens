/* Rebuilds delta-encoded time series sent by the server.
   Wire format and rules: backend/delta.py.
     {$delta: 1, reset: bool, items: [...new points], len: N}

   A series that did not change keeps the SAME array object, so views can
   skip redrawing a chart with a cheap identity check (arr === last).      */

export class DeltaDecoder {
  /** @param {() => void} onResync called when a rebuilt list has the wrong length */
  constructor(onResync) {
    this.onResync = onResync;
    this.reset();
  }

  /** Forget everything (new connection / mode switch). */
  reset() {
    this.cache = {};
    this.resyncPending = false;
  }

  _apply(key, d) {
    const items = Array.isArray(d.items) ? d.items : [];
    const prev = this.cache[key];
    let arr;
    if (d.reset) {
      arr = items.slice();
      this.resyncPending = false;
    } else if (!items.length && prev && prev.length === d.len) {
      return prev;                    // nothing new: keep the identity
    } else {
      arr = (prev || []).concat(items);
    }
    if (arr.length > d.len) arr = arr.slice(arr.length - d.len);
    if (arr.length !== d.len && !this.resyncPending) {
      this.resyncPending = true;      // we missed something: ask for full lists
      this.onResync();
    }
    this.cache[key] = arr;
    return arr;
  }

  /** Replace delta objects (top level and one level down) with full arrays, in place. */
  expand(mode, out) {
    if (!out || typeof out !== 'object') return out;
    for (const k of Object.keys(out)) {
      const v = out[k];
      if (v && v.$delta) {
        out[k] = this._apply(`${mode}.${k}`, v);
      } else if (v && typeof v === 'object' && !Array.isArray(v)) {
        for (const k2 of Object.keys(v)) {
          if (v[k2] && v[k2].$delta) v[k2] = this._apply(`${mode}.${k}.${k2}`, v[k2]);
        }
      }
    }
    return out;
  }
}
