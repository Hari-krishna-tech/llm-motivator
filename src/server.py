"""Local web UI for the motivational coach.

    python src/server.py

Serves a single-page chat client at http://127.0.0.1:8000 and lazily loads
ckpt/chat_best.pt once at startup.
"""
from __future__ import annotations

import argparse
import os
import threading
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from chat import CRISIS_TERMS, pick_device, respond
from model import GPT, GPTConfig
from tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "web" / "index.html"

app = FastAPI(title="mini-motivator")
lock = threading.Lock()

device: torch.device | None = None
model: GPT | None = None
tokenizer = None
checkpoint: dict = {}


def load_model(ckpt: str, vocab: str) -> None:
    global device, model, tokenizer, checkpoint
    device = pick_device("auto")
    checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokenizer = load_tokenizer(vocab)
    print(
        f"loaded {ckpt} on {device} | step {checkpoint.get('step', '?')} "
        f"| val {checkpoint.get('val_loss', float('nan')):.3f}"
    )


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    temperature: float = Field(default=0.8, ge=0.4, le=1.3)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX)


@app.get("/api/health")
def health() -> JSONResponse:
    return JSONResponse(
        {
            "ok": model is not None,
            "step": checkpoint.get("step"),
            "val_loss": checkpoint.get("val_loss"),
            "device": str(device),
        }
    )


@app.post("/api/chat")
def chat(request: ChatRequest) -> JSONResponse:
    if model is None or tokenizer is None or device is None:
        return JSONResponse({"error": "model not loaded"}, status_code=503)

    message = " ".join(request.message.split())
    if not message:
        return JSONResponse({"error": "empty message"}, status_code=400)

    crisis = any(term in message.lower() for term in CRISIS_TERMS)
    with lock:
        reply = respond(
            model,
            tokenizer,
            message,
            device,
            temp=request.temperature,
            top_k=50,
            max_new_tokens=220,
        )
    return JSONResponse({"reply": reply, "crisis": crisis})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ckpt", default=str(ROOT / "ckpt" / "chat_best.pt"))
    parser.add_argument("--vocab", default=str(ROOT / "data" / "chat_tokenizer.json"))
    parser.add_argument("--open", action="store_true", help="open the browser on start")
    args = parser.parse_args()

    load_model(args.ckpt, args.vocab)

    if args.open:
        import webbrowser

        threading.Timer(
            1.0, lambda: webbrowser.open(f"http://{args.host}:{args.port}")
        ).start()

    import uvicorn

    print(f"chat UI: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
