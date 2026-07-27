"""Humanizer API: adversarial paraphrase until the local detector scores low."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool

from backend.detectors import DETECTORS, load_detectors
from backend.loop import humanize_text, iter_humanize
from backend.paraphraser import MODEL_ID, load_model, pick_device

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

# Active stream jobs: job_id -> cancel Event
_ACTIVE_JOBS: dict[str, threading.Event] = {}
_JOBS_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    load_detectors()
    yield


app = FastAPI(title="Humanizer", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HumanizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Essay or paragraph to humanize")
    num_options: int = Field(
        8, ge=2, le=16, description="Paraphrase candidates per sampling batch"
    )
    seed: int | None = Field(None, description="Optional RNG seed")
    no_em_dashes: bool = Field(True, description="Strip em/en dashes from output")
    target_ai_score: float = Field(
        0.15,
        ge=0.01,
        le=100,
        description="AI probability target as 0–1 (e.g. 0.15) or percent (e.g. 15)",
    )
    max_rounds: int = Field(
        50,
        ge=1,
        le=100,
        description="Keep paraphrasing until target is hit or this many rounds",
    )

    def normalized_target(self) -> float:
        """Accept 0.15 or 15 (meaning 15%)."""
        v = float(self.target_ai_score)
        if v > 1.0:
            v = v / 100.0
        return min(max(v, 0.01), 1.0)


class HumanizeResponse(BaseModel):
    original: str
    result: str
    sentences: list[dict]
    device: str
    model: str
    no_em_dashes: bool = True
    detectors: list[dict]
    initial_scores: dict[str, float]
    final_scores: dict[str, float]
    best_scores: dict[str, float] | None = None
    target_ai_score: float
    passed: bool
    history: list[dict]
    rounds_run: int
    stopped_early: bool = False


def _validate_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Text is empty")
    if len(cleaned) > 8_000:
        raise HTTPException(
            status_code=400,
            detail="Text too long for the adversarial demo (max ~8k characters)",
        )
    return cleaned


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "device": pick_device(),
        "model": MODEL_ID,
        "detectors": [{"id": d["id"], "name": d["name"]} for d in DETECTORS],
    }


@app.post("/api/humanize", response_model=HumanizeResponse)
def humanize(req: HumanizeRequest) -> HumanizeResponse:
    text = _validate_text(req.text)
    target = req.normalized_target()

    try:
        out = humanize_text(
            text,
            num_options=req.num_options,
            seed=req.seed,
            no_em_dashes=req.no_em_dashes,
            target_ai_score=target,
            max_rounds=req.max_rounds,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Humanize failed: {exc}") from exc

    return HumanizeResponse(**out)


@app.post("/api/humanize/stream")
async def humanize_stream(req: HumanizeRequest) -> StreamingResponse:
    """NDJSON stream of progress events, then a final result event."""
    text = _validate_text(req.text)
    target = req.normalized_target()
    job_id = uuid.uuid4().hex
    cancel_event = threading.Event()
    with _JOBS_LOCK:
        _ACTIVE_JOBS[job_id] = cancel_event

    def generate() -> Iterator[str]:
        try:
            yield json.dumps({"type": "job", "job_id": job_id}) + "\n"
            for event in iter_humanize(
                text,
                num_options=req.num_options,
                seed=req.seed,
                no_em_dashes=req.no_em_dashes,
                target_ai_score=target,
                max_rounds=req.max_rounds,
                should_cancel=cancel_event.is_set,
            ):
                yield json.dumps(event, default=str) + "\n"
        except Exception as exc:  # noqa: BLE001
            yield json.dumps({"type": "error", "detail": f"Humanize failed: {exc}"}) + "\n"
        finally:
            with _JOBS_LOCK:
                _ACTIVE_JOBS.pop(job_id, None)

    return StreamingResponse(
        iterate_in_threadpool(generate()),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/humanize/cancel/{job_id}")
def cancel_humanize(job_id: str) -> dict:
    with _JOBS_LOCK:
        event = _ACTIVE_JOBS.get(job_id)
    if event is None:
        return {"ok": False, "detail": "Job not found or already finished"}
    event.set()
    return {"ok": True, "job_id": job_id}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
