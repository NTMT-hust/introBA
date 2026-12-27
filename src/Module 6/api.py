import json
from collections import deque
from pathlib import Path
from secrets import token_hex
from threading import Lock
from typing import Literal

import pandas as pd
import streamlit as st
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from monitoring import live_report, read_reference
from scoring import DEPLOY_DIR, TYPES, bundle, score

ROOT = Path(__file__).resolve().parent
examples = json.loads((DEPLOY_DIR / "examples.json").read_text(encoding="utf-8"))
reference = read_reference()
events = deque(maxlen=500)
lock = Lock()
dashboard = st.App(ROOT / "app.py") if hasattr(st, "App") else None


def lifespan(application):
    bundle()
    if dashboard is not None:
        return dashboard.lifespan()(application)
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _noop(_app):
        yield

    return _noop(application)


app = FastAPI(title="Payment review", lifespan=lifespan)


class Payment(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        json_schema_extra={"examples": examples},
    )
    step: int = Field(ge=1, le=1_000_000)
    type: Literal[*TYPES]
    amount: float = Field(ge=0, le=1e10)
    received_24h: int = Field(ge=0, le=1_000_000)
    origin_tx_24h: int = Field(default=0, ge=0, le=1_000_000)
    origin_amount_24h: float = Field(default=0.0, ge=0, le=1e11)
    time_since_last_tx_steps: int = Field(default=-1, ge=-1, le=1_000_000)
    channel: Literal["web", "mobile"]
    new_device: int = Field(ge=0, le=1)
    failed_attempts: int = Field(ge=0, le=5)
    address_mismatch_flag: int = Field(default=0, ge=0, le=1)


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    label: int = Field(ge=0, le=1, description="1 for fraud, 0 for legitimate")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score_payment(payment: Payment):
    result = score(payment.model_dump())
    event = payment.model_dump(include={"amount", "type", "new_device"})
    case_id = token_hex(16)
    event.update(case_id=case_id, alert=int(result["action"] == "review"), label=None)
    with lock:
        events.append(event)
    return {"case_id": case_id, **result}


@app.post("/feedback/{case_id}")
def feedback(case_id: str, outcome: Feedback):
    with lock:
        for event in reversed(events):
            if event["case_id"] == case_id:
                if event["label"] is not None:
                    raise HTTPException(409, "An outcome is already recorded.")
                event["label"] = outcome.label
                return {"case_id": case_id, "label": outcome.label}
    raise HTTPException(404, "This case is outside the live window or unknown.")


@app.get("/monitor")
def monitor():
    with lock:
        rows = [event.copy() for event in events]
    columns = ["amount", "type", "new_device", "alert", "label"]
    return live_report(pd.DataFrame(rows, columns=columns), reference)


if dashboard is not None:
    app.mount("/", dashboard)
