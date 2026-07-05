"""EmotionLens · FastAPI WebSocket server.

Routes webcam frames through EngineFER, then dispatches to the active Lens.
Supports the shared control protocol: {type:"control", mode, action, duration}.
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
import asyncio
import json
import os
import base64
import numpy as np
import cv2

from backend.engine_fer import EngineFER
from backend.config import MODEL_REGISTRY
from backend.lenses.l1_cafeteria import CafeteriaMoodLens
from backend.lenses.l2_code_red import CodeRedLens
from backend.lenses.l3_audience import AudienceReactionsLens
from backend.lenses.l4_speech import SpeechCoachLens
from backend.lenses.l5_mimic import MimicGameLens
from backend.lenses.l6_dining_group import DiningGroupLens

# Resolve frontend directory relative to this file (not cwd)
_FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))

app = FastAPI()
app.mount("/frontend", StaticFiles(directory=_FRONTEND_DIR), name="frontend")


@app.get("/")
def read_root():
    return RedirectResponse(url="/frontend/index.html")


@app.get("/models")
def list_models():
    """Return the model registry so the frontend can build a picker."""
    return {
        "active": engine.model_key,
        "active_label": engine.model_name,
        "models": [
            {
                "key": k,
                "label": cfg["label"],
                "architecture": cfg["architecture"],
                "available": os.path.exists(os.path.abspath(cfg["path"])),
            }
            for k, cfg in MODEL_REGISTRY.items()
        ],
    }


# ── Global engine (shared across all connections) ──────────────
engine = EngineFER()

# ── Lens registry ──────────────────────────────────────────────
LENS_CLASSES = {
    "m1": CafeteriaMoodLens,
    "m2": CodeRedLens,
    "m3": AudienceReactionsLens,
    "m4": SpeechCoachLens,
    "m5": MimicGameLens,
    "m6": DiningGroupLens,
}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    # Each connection gets its own lens instances (per-mode state isolation)
    lenses: dict = {}
    for mode_id, cls in LENS_CLASSES.items():
        lenses[mode_id] = cls()

    current_mode = "m0"
    focus_track_id = None   # connection-level: which track the user has selected

    # m7 · Model Compare — connection state (bypasses lens contract)
    compare_personalized_key = "user1"
    m7_state = {"emit_ts": 0.0, "focus_seen": 0.0, "mode_out": {"status": "no_focus"}}

    # Frame-drop queue
    frame_queue: asyncio.Queue = asyncio.Queue(maxsize=1)

    async def frame_processor():
        """Background task: consume latest frame, run engine + active lens, send results."""
        nonlocal focus_track_id
        while True:
            ts, img, mode = await frame_queue.get()
            try:
                h, w = img.shape[:2]
                faces = engine.process_frame(img, mode)

                # Feed all lenses so their buffers stay in sync.
                # m4/m5 are single-subject lenses: filter to the focused track if set.
                mode_out = {}
                lens = None
                if mode == "m7":
                    # m7 · Model Compare — bypasses the lens contract entirely.
                    # No accumulation, throttled to 1s. When the focused track is
                    # visible: run engine.compare_face on the current bbox.
                    # When it disappears: keep the last payload for up to 5s, then
                    # clear focus_track_id and prompt the client to reselect.
                    focus = None
                    if focus_track_id is not None:
                        focus = next(
                            (f for f in faces if f["track_id"] == focus_track_id),
                            None,
                        )
                    if focus is not None:
                        m7_state["focus_seen"] = ts
                        if ts - m7_state["emit_ts"] >= 1.0:
                            keys = ["best", compare_personalized_key]
                            m7_state["mode_out"] = {
                                "status": "active",
                                "results": engine.compare_face(img, focus["bbox"], keys),
                                "focus_track_id": focus_track_id,
                                "compare_keys": keys,
                                "personalized_key": compare_personalized_key,
                            }
                            m7_state["emit_ts"] = ts
                        mode_out = m7_state["mode_out"]
                    else:
                        if focus_track_id is None:
                            mode_out = {"status": "no_focus"}
                            m7_state["mode_out"] = mode_out
                        elif ts - m7_state["focus_seen"] > 5.0:
                            focus_track_id = None
                            mode_out = {"status": "no_focus"}
                            m7_state["mode_out"] = mode_out
                        else:
                            mode_out = {
                                "status": "focus_lost",
                                "focus_track_id": focus_track_id,
                                "lost_seconds": round(ts - m7_state["focus_seen"], 1),
                            }
                            m7_state["mode_out"] = mode_out
                elif mode in lenses:
                    lens = lenses[mode]
                    if mode in ("m4", "m5") and focus_track_id is not None:
                        # Focused-subject lens: if the tracked person is missing
                        # this frame, feed an empty list rather than substituting
                        # a bystander. Prevents silent data contamination.
                        filtered = [f for f in faces if f["track_id"] == focus_track_id]
                        lens.add_frame(ts, filtered)
                    elif mode == "m1":
                        # m1 Dining Single: focus is set by the client before Start
                        # (auto-picks largest face if none clicked). Pass only the
                        # matching track's frames; empty list signals focus lost →
                        # lens pauses its timer (see l1_cafeteria._FOCUS_LOST_TIMEOUT).
                        if focus_track_id is not None:
                            filtered = [f for f in faces if f["track_id"] == focus_track_id]
                            lens.add_frame(ts, filtered)
                        else:
                            lens.add_frame(ts, [])
                    else:
                        lens.add_frame(ts, faces)
                    mode_out = lens.get_output(ts)

                # M4: auto-trigger LLM finalization when timer expires.
                # The flag prevents the per-frame poll from spawning duplicate
                # LLM tasks before the first one writes _result.
                if (mode == "m4"
                        and lens is not None
                        and lens.state == "generating"
                        and lens._result is None
                        and not lens._finalize_started):
                    lens._finalize_started = True
                    asyncio.create_task(_finalize_m4(lens))

                await websocket.send_json({
                    "type": "result",
                    "ts": ts,
                    "faces": faces,
                    "mode": mode,
                    "mode_output": mode_out,
                    "frame_width": w,
                    "frame_height": h,
                    "model_key": engine.model_key,
                })
            except WebSocketDisconnect:
                return
            except Exception as e:
                print(f"Processor error: {e}")

    processor_task = asyncio.create_task(frame_processor())

    try:
        while True:
            text_data = await websocket.receive_text()
            data = json.loads(text_data)

            # ── Control messages (start/stop/reset) ──
            if data.get("type") == "control":
                mode = data.get("mode", current_mode)
                action = data.get("action", "")
                duration = data.get("duration", None)
                if mode in lenses:
                    lenses[mode].handle_control(action, duration)
                    # M4: after timer expires, needs async LLM call
                    if mode == "m4" and action == "start":
                        pass  # Will be handled when timer expires in get_output
                continue

            # ── Model switch ──
            if data.get("type") == "set_model":
                key = data.get("key", "")
                try:
                    label = engine.switch_model(key)
                    await websocket.send_json({
                        "type": "model_changed",
                        "key": engine.model_key,
                        "label": label,
                    })
                except Exception as e:
                    await websocket.send_json({
                        "type": "model_error",
                        "key": key,
                        "error": str(e),
                    })
                continue

            # ── Mode switch ──
            if data.get("type") == "set_mode":
                current_mode = data["mode"]
                continue

            # ── Focus a specific track (for m1/m4/m5/m7 + sidebar) ──
            if data.get("type") == "set_focus":
                tid = data.get("track_id")
                focus_track_id = int(tid) if tid is not None else None
                continue

            # ── m7 · pick which Personalized model column shows (user1..user6) ──
            if data.get("type") == "set_compare_personalized":
                key = data.get("key", "user1")
                if key in MODEL_REGISTRY:
                    compare_personalized_key = key
                    # Force next m7 tick to recompute immediately
                    m7_state["emit_ts"] = 0.0
                continue

            # ── Frame ──
            if data.get("type") == "frame":
                ts = data["ts"]
                b64 = data["data"].split(",")[1]
                img_data = base64.b64decode(b64)
                np_arr = np.frombuffer(img_data, np.uint8)
                img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if img is not None:
                    # Drop stale frame, enqueue latest
                    if frame_queue.full():
                        try:
                            frame_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    frame_queue.put_nowait((ts, img, current_mode))
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"WS error: {e}")
    finally:
        processor_task.cancel()


async def _finalize_m4(lens: SpeechCoachLens):
    """Run M4 finalization (metrics + LLM) in background."""
    try:
        await lens.finalize()
    except Exception as e:
        print(f"M4 finalize error: {e}")
        lens.state = "done"
