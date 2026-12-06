"""FastAPI routes for local control, MJPEG video and SSE telemetry."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from detector import DrowsinessDetector

detector = DrowsinessDetector()


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    detector.pause()


app = FastAPI(title="VIGILANTE CV API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4321", "http://127.0.0.1:4321"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ControlRequest(BaseModel):
    action: Literal["start", "pause", "reset"]


class ConfigRequest(BaseModel):
    ear_threshold: float | None = Field(default=None, ge=0.15, le=0.35)
    mar_threshold: float | None = Field(default=None, ge=0.40, le=0.85)
    alarm_duration: float | None = Field(default=None, ge=0.5, le=5.0)
    rub_motion_threshold: float | None = Field(default=None, ge=0.35, le=1.20)
    show_landmarks: bool | None = None


@app.get("/health")
def health():
    return {"ok": True, **detector.snapshot()}


@app.post("/control")
def control(body: ControlRequest):
    if body.action == "start":
        return detector.start()
    if body.action == "pause":
        return detector.pause()
    return detector.reset()


@app.post("/config")
def config(body: ConfigRequest):
    changes = body.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=400, detail="Tidak ada konfigurasi yang dikirim.")
    return detector.configure(changes)


@app.get("/telemetry")
async def telemetry(request: Request):
    async def events():
        while not await request.is_disconnected():
            yield f"data: {json.dumps(detector.snapshot())}\n\n"
            await asyncio.sleep(0.05)

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/video_feed")
async def video_feed(request: Request):
    async def frames():
        last_id = -1
        while not await request.is_disconnected():
            frame_id, frame, state = await asyncio.to_thread(detector.wait_for_frame, last_id, 1.0)
            if state not in ("AWAKE", "DROWSY", "RUBBING"):
                await asyncio.sleep(0.1)
                continue
            if frame is None or frame_id == last_id:
                continue
            last_id = frame_id
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
