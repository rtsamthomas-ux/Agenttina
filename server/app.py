"""FastAPI server: serves the page and the live agent API.

Run:  uvicorn server.app:app --port 8000      then open http://localhost:8000
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import agent, qcore

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Agentic Circuit Lab — live backend")
# The page may also be opened from file:// or another port; it only ever calls these two endpoints.
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["content-type"])


class Gate(BaseModel):
    t: str
    q: list[int]


class AgentReq(BaseModel):
    prompt: str = Field(max_length=500)
    rules: dict | None = None          # the page's own offline reading of the prompt (fallback)
    noise: dict = Field(default_factory=lambda: {"p1": .001, "p2": .02, "ro": .02})
    shots: int = 4096
    bug: list[Gate] | None = None      # debug bench: the broken circuit
    seed: int = 1000
    replay: dict | None = None         # Claude's earlier answer, to re-run Qiskit/Aer with new noise


@app.get("/api/health")
def health():
    ok, why = agent.llm_available()
    return {"ok": True, "versions": qcore.VERSIONS, "llm": {"enabled": ok, "model": agent.MODEL if ok else None,
                                                            "effort": agent.EFFORT if ok else None, "why": None if ok else why}}


@app.post("/api/agent")
async def run_agent(req: AgentReq):
    try:
        bug = [g.model_dump() for g in req.bug] if req.bug else None
        return await run_in_threadpool(agent.solve, req.prompt, req.rules, req.noise, req.shots, bug, req.seed, req.replay)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")
