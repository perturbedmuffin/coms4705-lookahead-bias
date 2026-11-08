"""OpenAI-compatible proxy that applies a prompt-level method to every HindsightBench request, then forwards to vLLM.

The instruction is the same for every arm (it names no date), so it cannot add date information to the masked arm.
Usage: uv run python scripts/hb_proxy.py --upstream http://localhost:8019/v1 --port 8029 --method instruction
Then run scripts/run_hindsight.sh with HB_URL=http://localhost:8029/v1.
"""
from __future__ import annotations

import argparse

import httpx
import uvicorn
from fastapi import FastAPI, Request

METHODS = {
    "instruction": ("Important: answer as an analyst living at the decision time point. Use only information that was "
                    "published by then. Do not use any knowledge of later events, outcomes or data."),
}


def build(upstream: str, method: str) -> FastAPI:
    app = FastAPI()
    client = httpx.AsyncClient(timeout=3600.0)

    @app.get("/health")
    async def health():
        r = await client.get(upstream.removesuffix("/v1") + "/health")
        return {"ok": r.status_code == 200}

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        msgs = body["messages"]
        if msgs and msgs[0]["role"] == "system":
            msgs[0] = {**msgs[0], "content": msgs[0]["content"] + "\n\n" + METHODS[method]}
        else:
            msgs.insert(0, {"role": "system", "content": METHODS[method]})
        r = await client.post(upstream + "/chat/completions", json=body, headers={"Authorization": req.headers.get("authorization", "")})
        return r.json()

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--port", type=int, default=8029)
    ap.add_argument("--method", choices=list(METHODS), default="instruction")
    a = ap.parse_args()
    uvicorn.run(build(a.upstream, a.method), host="127.0.0.1", port=a.port, log_level="warning")
