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
    replay: dict | None = None         # Gemini's earlier answer, to re-run Qiskit/Aer with new noise
    llm: bool = True                   # false: Qiskit + Aer only, no Gemini call


@app.get("/api/health")
def health():
    ok, why = agent.llm_available()
    return {"ok": True, "versions": qcore.VERSIONS, "llm": {"enabled": ok, "model": agent.MODEL if ok else None,
                                                            "effort": agent.EFFORT if ok else None, "why": None if ok else why}}


@app.post("/api/agent")
async def run_agent(req: AgentReq):
    try:
        bug = [g.model_dump() for g in req.bug] if req.bug else None
        return await run_in_threadpool(agent.solve, req.prompt, req.rules, req.noise, req.shots, bug, req.seed, req.replay, req.llm)
    except ValueError as e:
        raise HTTPException(400, str(e))


class MaxCutReq(BaseModel):
    edges: list[list[int]] = Field(max_length=20)
    gamma: float
    beta: float
    chip: str = "line"
    gates: list[dict] = Field(max_length=120)
    final: list[int]
    noise: dict = Field(default_factory=lambda: {"p1": .001, "p2": .02, "ro": .02})
    shots: int = 4096


@app.post("/api/maxcut")
async def maxcut(req: MaxCutReq):
    """Real-life mission: re-check the page's QAOA circuit on Qiskit Statevector, Qiskit's transpiler and Qiskit Aer."""
    try:
        n = 1 + max(max(a, b) for a, b, _ in req.edges)
        if not 2 <= n <= 6 or any(len(e) != 3 or e[2] < 0 or e[2] > 10 or e[0] == e[1] for e in req.edges):
            raise ValueError("edges must be [a, b, weight] on 2-6 nodes, weights 0..10")
        if sorted(req.final) != list(range(n)):
            raise ValueError("final must be a permutation of the qubits")
        if req.chip not in ("line", "ring", "full"):
            raise ValueError("unknown chip")
        gates = qcore.validate_gates(req.gates, n, allow_swap=True, max_len=120, allow_rot=True)
        noise = {k: min(max(float(req.noise.get(k, 0)), 0.0), 0.2) for k in ("p1", "p2", "ro")}
        shots = min(max(int(req.shots), 100), 8192)
        return await run_in_threadpool(qcore.maxcut_check, req.edges, n, req.gamma, req.beta, req.chip, gates, req.final, noise, shots)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")
