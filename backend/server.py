"""EmotionLens · FastAPI WebSocket server.

Routes webcam frames through EngineFER, then dispatches to the active lens.

Client → server messages
  binary                 8-byte little-endian float64 client ts + JPEG bytes
  {"type":"frame", ts, data}           legacy: JPEG as a base64 data URL
  {"type":"control", mode, action, duration}   start / stop / reset a lens
  {"type":"set_mode", mode}            switch the active lens
  {"type":"set_model", key}            switch this connection's model
  {"type":"set_focus", track_id}       focus one face (null = none)
  {"type":"set_compare_personalized", key}     m7 column
  {"type":"camera_off"}                stop tracking and finish manual recordings
  {"type":"resync"}                    client lost a timeline delta
  {"type":"calibrate_neutral", action}  start (the focused person, else the
                         largest face) / cancel (keep the old baseline) / clear

Server → client messages
  {"type":"result", ts, server_ts, faces, mode, mode_output, frame_width,
   frame_height, model_key}           one per processed frame
  {"type":"snapshot", mode, mode_output} final state while the camera is off
  {"type":"dropped", ts}              a frame that was skipped (newer one queued)
  {"type":"model_changed", key, label} / {"type":"model_error", key, error}
  {"type":"neutral_calib", status, progress, samples, error}
                                      sent whenever it changes
"""
import asyncio
import base64
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from backend.config import EMO_CLASSES, LENS_DEFS, MODEL_REGISTRY, UNCERTAIN_CONF_THRESH
from backend.delta import DeltaState
from backend.engine_fer import EngineFER, FaceTracker, NeutralCalibrator, pick_device
from backend.lenses.l1_cafeteria import CafeteriaMoodLens
from backend.lenses.l2_code_red import CodeRedLens
from backend.lenses.l3_audience import AudienceReactionsLens
from backend.lenses.l4_speech import SpeechCoachLens
from backend.lenses.l5_mimic import MimicGameLens
from backend.lenses.l6_dining_group import DiningGroupLens
from backend.lenses.l7_compare import ModelCompareLens
from backend.log import log

_FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))

app = FastAPI()
app.mount("/frontend", StaticFiles(directory=_FRONTEND_DIR), name="frontend")


@app.middleware("http")
async def _revalidate_frontend(request, call_next):
    """Make browsers re-check every frontend file (cheap 304 when unchanged).
    Without this a cached index.html can be paired with a newer main.js /
    js/*.js module and the page fails to start."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/frontend/"):
        response.headers["Cache-Control"] = "no-cache"
    return response

# ── Global engine (shared, read-only resources) ────────────────
# Small depthwise convolutions on the Mac CPU spend more time synchronizing
# OpenMP workers than computing. Respect explicit settings and keep evaluation
# scripts, GPU backends and other platforms on their own defaults.
if pick_device() == "cpu":
    threads = os.getenv("EMO_CPU_THREADS")
    if threads:
        torch.set_num_threads(max(1, int(threads)))
    elif sys.platform == "darwin" and not os.getenv("OMP_NUM_THREADS"):
        torch.set_num_threads(1)
engine = EngineFER()

# All model / detector calls run on ONE worker thread:
#   * the event loop stays free to receive frames and control messages
#     (and to serve other connections) while a frame is being processed;
#   * MTCNN and the classifiers are never called concurrently, so the
#     engine needs no locking.
_INFER_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")

# Binary frame layout: 8-byte little-endian float64 client ts, then JPEG.
_TS_HEADER = struct.Struct("<d")

LENS_CLASSES = {
    "m1": CafeteriaMoodLens,
    "m2": CodeRedLens,
    "m3": AudienceReactionsLens,
    "m4": SpeechCoachLens,
    "m5": MimicGameLens,
    "m6": DiningGroupLens,
    "m7": ModelCompareLens,
}
# Recordings of one person. They get the selected face at Start and keep it
# (follow/pick), whatever is selected in another view meanwhile.
_PERSON_LENSES = ("m1", "m4")
# Lenses that record a session. They keep recording while another view is open,
# and the neutral baseline must not change while one of them runs, or a single
# result would mix two scales.
_RECORDING_LENSES = ("m1", "m4", "m6")


# ── HTTP ───────────────────────────────────────────────────────
@app.get("/")
def read_root():
    return RedirectResponse(url="/frontend/index.html")


@app.get("/config")
def get_config():
    """Class order, lens definitions, limits — the frontend's single source."""
    return {"emotions": EMO_CLASSES, "lenses": LENS_DEFS, "uncertain_below": UNCERTAIN_CONF_THRESH}


@app.get("/models")
def list_models():
    """Model registry for the frontend picker."""
    return {
        # Default for new connections; each connection may switch on its own.
        "active": engine.default_key,
        "active_label": engine.model_label(engine.default_key),
        "models": [
            {
                "key": k,
                "label": cfg["label"],
                "architecture": cfg["architecture"],
                "available": engine.has_model(k),
            }
            for k, cfg in MODEL_REGISTRY.items()
        ],
    }


# ── helpers ────────────────────────────────────────────────────
async def _run_inference(fn, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_INFER_POOL, fn, *args)


def _decode_and_detect(jpeg: bytes, tracker, model_key, calibrator, ts):
    """Worker-thread job: JPEG decode + detection + classification.
    Decoding here (not in the receive loop) means frames that get dropped
    from the queue are never decoded at all."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, []
    return img, engine.process_frame(img, tracker, model_key,
                                     neutral_calibrator=calibrator, ts=ts)


async def _finalize(lens):
    try:
        await lens.finalize()
    except Exception:
        log.exception("finalize failed for lens %s", lens.id)
        lens.state = "done"


# ── WebSocket ──────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    log.info("client connected")

    # Per-connection state: own lenses, track IDs, model, focus and deltas,
    # so two open tabs never interfere.
    lenses = {mode_id: cls() for mode_id, cls in LENS_CLASSES.items()}
    camera_off = False
    current_mode = "m0"
    revision = 0  # discard pre-switch frames, including A → B → A
    focus_track_id = None
    tracker = FaceTracker()
    calibrator = NeutralCalibrator()
    calib_sent = calibrator.state_dict()
    model_key = engine.default_key
    deltas = DeltaState()            # see backend/delta.py
    frame_queue: asyncio.Queue = asyncio.Queue(maxsize=1)   # newest frame only

    async def send_calib(force=False):
        nonlocal calib_sent
        state = calibrator.state_dict()
        if force or state != calib_sent:
            calib_sent = state
            await websocket.send_json({"type": "neutral_calib", **state})

    def recording():
        """Recordings a lost connection would discard, also in hidden views."""
        return [m for m in _RECORDING_LENSES if lenses[m].state in ("running", "generating")]

    async def send_snapshot():
        # No more frames will arrive to deliver the final report or acknowledge
        # a reset. Do not feed the last face through the lens again.
        deltas.clear()  # a last in-flight result may have been ignored after stop
        mode_out = {}
        if current_mode in ("m1", "m3", "m4", "m6"):
            mode_out = lenses[current_mode].get_output(time.time())
        await websocket.send_json({"type": "snapshot", "mode": current_mode,
                                   "mode_output": deltas.encode(current_mode, mode_out),
                                   "recording": recording()})

    async def enqueue_frame(jpeg: bytes, client_ts):
        """Keep only the newest frame. Every frame the client sent gets
        exactly one reply — a result, or a "dropped" ack — so the client's
        in-flight counter never leaks."""
        nonlocal camera_off
        camera_off = False
        ts = time.time()   # server clock: the single time base for lenses
        if frame_queue.full():
            try:
                old = frame_queue.get_nowait()
                await websocket.send_json({"type": "dropped", "ts": old[1]})
            except asyncio.QueueEmpty:
                pass
        frame_queue.put_nowait((ts, client_ts, jpeg, current_mode, revision))

    async def finish_and_notify(lens):
        await _finalize(lens)
        if camera_off and current_mode == lens.id:
            try:
                await send_snapshot()
            except (WebSocketDisconnect, RuntimeError, OSError):
                pass  # the user may have closed the tab while waiting for advice

    def feed(lens, ts, faces):
        """Give a lens the faces it works on and return its mode_output."""
        if lens.id in _PERSON_LENSES:
            lens.add_frame(ts, lens.pick(ts, faces))
        elif lens.id == "m5" and focus_track_id is not None:
            # Missing focused person → empty list (never substitute a bystander).
            lens.add_frame(ts, [f for f in faces if f["track_id"] == focus_track_id])
        else:
            lens.add_frame(ts, faces)
        out = lens.get_output(ts)
        if lens.claim_finalize():              # e.g. m4 timer ran out → LLM call
            asyncio.create_task(finish_and_notify(lens))
        return out

    async def run_lens(mode, ts, img, faces, frame_revision):
        """Feed the lenses and return the active one's mode_output."""
        nonlocal focus_track_id
        for other in _RECORDING_LENSES:        # recordings behind another view
            if other != mode and lenses[other].state == "running":
                feed(lenses[other], ts, faces)
        lens = lenses.get(mode)
        if lens is None:                       # m0 · Live: no lens
            return {}

        if mode == "m7":
            face = lens.due(ts, faces, focus_track_id)
            if face is not None:
                results = await _run_inference(
                    engine.compare_face, img, face["bbox"], lens.compare_keys())
                if revision != frame_revision:
                    return {}
                lens.set_results(ts, focus_track_id, results)
            if lens.focus_expired:
                focus_track_id = None
            return lens.get_output(ts)

        return feed(lens, ts, faces)

    async def process_one(ts, client_ts, jpeg, mode, frame_revision):
        if frame_revision != revision:
            return None
        active_key = model_key
        img, faces = await _run_inference(
            _decode_and_detect, jpeg, tracker, active_key, calibrator, ts)
        await send_calib()
        if img is None or frame_revision != revision:
            return None
        mode_out = await run_lens(mode, ts, img, faces, frame_revision)
        if frame_revision != revision:
            return None
        h, w = img.shape[:2]
        return {
            "type": "result", "ts": client_ts, "server_ts": ts,
            "faces": faces, "mode": mode, "model_key": active_key,
            "mode_output": deltas.encode(mode, mode_out),
            "recording": recording(),
            "frame_width": w, "frame_height": h,
        }

    async def frame_processor():
        while True:
            frame = await frame_queue.get()
            reply = None
            try:
                reply = await process_one(*frame)
            except WebSocketDisconnect:
                return
            except Exception:
                log.exception("frame processing failed (mode %s)", frame[3])
                deltas.clear()
            # A failed decode/inference must also release the client's slot.
            try:
                await websocket.send_json(reply or {"type": "dropped", "ts": frame[1]})
            except (WebSocketDisconnect, RuntimeError, OSError):
                return

    processor_task = asyncio.create_task(frame_processor())

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))

            raw = message.get("bytes")
            if raw is not None:                     # binary frame
                if len(raw) > _TS_HEADER.size:
                    (client_ts,) = _TS_HEADER.unpack_from(raw)
                    await enqueue_frame(raw[_TS_HEADER.size:], client_ts)
                continue

            try:
                data = json.loads(message.get("text") or "{}")
            except json.JSONDecodeError:
                log.warning("ignored non-JSON text message")
                continue
            kind = data.get("type")

            if kind == "control":                   # start / stop / reset
                lens = lenses.get(data.get("mode", current_mode))
                if lens is not None:
                    if (data.get("action") == "start" and lens.id in _RECORDING_LENSES
                            and calibrator.collecting):
                        await _run_inference(calibrator.cancel, "interrupted")
                        await send_calib()
                    revision += 1
                    lens.handle_control(data.get("action", ""), data.get("duration"))
                    if lens.id in _PERSON_LENSES and data.get("action") == "start":
                        lens.follow(focus_track_id)

                    if camera_off:
                        await send_snapshot()

            elif kind == "camera_off":
                revision += 1
                camera_off = True
                tracker = FaceTracker(start_id=tracker.next_id)
                focus_track_id = None
                calibrator = NeutralCalibrator()
                for mode, lens in lenses.items():
                    if lens.state == "running":
                        lens.handle_control("stop" if mode in ("m1", "m6") else "reset")
                lenses["m3"].add_frame(time.time(), [])
                lenses["m2"] = CodeRedLens()
                lenses["m7"].due(time.time(), [], None)
                await send_calib()
                await send_snapshot()

            elif kind == "set_model":               # this connection only
                key = data.get("key", "")
                try:
                    label = engine.check_model_key(key)
                    if key != model_key:
                        if any(lenses[m].state == "running" for m in _RECORDING_LENSES):
                            raise ValueError("Stop the current session before switching models.")
                        revision += 1
                        focus_track_id = None
                        model_key = key
                        # Fresh tracker so EMA buffers don't mix models. A new
                        # object (not reset()) because a frame may still be
                        # using the old one on the worker thread; IDs continue
                        # so a stale focus id can't hit a new face.
                        tracker = FaceTracker(start_id=tracker.next_id)
                        calibrator = NeutralCalibrator()   # offsets are per model
                        await send_calib()
                    await websocket.send_json(
                        {"type": "model_changed", "key": model_key, "label": label})
                except ValueError as e:
                    await websocket.send_json(
                        {"type": "model_error", "key": key, "error": str(e)})

            elif kind == "set_mode":
                mode = data.get("mode")
                if not isinstance(mode, str) or mode not in LENS_DEFS:
                    continue
                revision += 1
                current_mode = mode
                deltas.clear()                      # next timeline send is full
                if camera_off:
                    await send_snapshot()

            elif kind == "resync":
                deltas.clear()

            elif kind == "set_focus":
                revision += 1
                tid = data.get("track_id")
                try:
                    focus_track_id = int(tid) if tid is not None else None
                except (TypeError, ValueError):
                    focus_track_id = None
                if current_mode == "m4":
                    lenses["m4"].follow(focus_track_id)
                # A paused recording goes on with the face clicked in its view.
                if current_mode == "m1" and lenses["m1"].paused and focus_track_id is not None:
                    lenses["m1"].follow(focus_track_id)

            elif kind == "set_compare_personalized":
                key = data.get("key", "user1")
                if key in MODEL_REGISTRY:
                    revision += 1
                    lenses["m7"].set_personalized(key)

            elif kind == "calibrate_neutral":
                # On the worker thread, so it can't interleave with a frame.
                act = data.get("action", "start")
                if act != "cancel" and any(lenses[m].state == "running" for m in _RECORDING_LENSES):
                    await websocket.send_json(
                        {"type": "neutral_calib", **calibrator.state_dict(), "error": "recording"})
                    continue
                if act == "start":
                    await _run_inference(calibrator.start, focus_track_id)
                elif act == "cancel":
                    await _run_inference(calibrator.cancel)
                elif act == "clear":
                    await _run_inference(calibrator.clear)
                await send_calib(force=True)

            elif kind == "frame":                   # legacy base64 text frame
                try:
                    jpeg = base64.b64decode(data["data"].split(",", 1)[1])
                except (KeyError, IndexError, ValueError):
                    continue
                await enqueue_frame(jpeg, data.get("ts"))
    except WebSocketDisconnect:
        log.info("client disconnected")
    except Exception:
        log.exception("websocket error")
    finally:
        processor_task.cancel()
