# mini-motivator

A small motivational coach you can type to. Say "my day is bad", "I keep procrastinating", "I want to get fit", or "I am scared to start a business" and it replies with a short push and a next step.

It is a **9.7M-parameter byte-level BPE GPT** trained from scratch on a clean synthetic coach corpus plus hand-written prompts. Runs on Apple Silicon (MPS). It is a toy, not a therapist.

## Setup

Python 3.11–3.13 (no torch wheels for 3.14 yet).

```sh
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.backends.mps.is_available())"
```

## Web UI

```sh
.venv/bin/python src/server.py --open
```

Opens http://127.0.0.1:8000. The model loads once and stays warm. Change port with `--port 8001`; bind on your network with `--host 0.0.0.0` (no auth, local use only).

## Chat

```sh
.venv/bin/python src/chat.py --prompt "I had a bad day"
.venv/bin/python src/chat.py --prompt "I keep procrastinating on my goals" --temp 0.9
.venv/bin/python src/chat.py --interactive
```

The checkpoint is `ckpt/chat_best.pt` (already trained, val loss 0.37). The model is sharp; `--temp 0.8` is a good default, `0.9` adds variety.

Crisis language ("kill myself", "want to die", etc.) bypasses the model and prints real helpline information. That path is deterministic on purpose.

## Build the chat data

No downloads. Generates varied user/reply pairs from topic banks in `src/build_synthetic_chat.py` plus `data/chat_seeds.jsonl`, trains a 2048-token BPE tokenizer, and writes the caches.

```sh
.venv/bin/python src/build_synthetic_chat.py
```

Format per dialog: `<|user|>[topic] message<|bot|>[topic] reply<|end|>`. The topic tag is also predicted at inference and stripped from the output, which keeps replies on-topic.

## Train the coach

```sh
.venv/bin/python src/train.py \
  --data-dir data --prefix chat_ --dtype uint16 --vocab-size 2048 \
  --out ckpt/chat_best.pt \
  --iters 900 --eval-interval 100 --eval-iters 50 \
  --lr 6e-4 --warmup 100 --dropout 0.1 \
  --n-embd 352 --n-head 8 --n-layer 6 \
  --batch-size 32 --block-size 256
```

~9.7M params, ~12 min on an M1. Best checkpoint is usually around 600–700 iters. Saves `ckpt/chat_best.pt` and `ckpt/last.pt`.

## Add your own topics

- `src/topics.py` — keyword classifier that maps a message to a topic hint.
- `src/build_synthetic_chat.py` — per-topic user phrasings, reframes, and actions. Add entries to `TOPICS`, then rebuild and retrain.
- `data/chat_seeds.jsonl` — hand-written `{"user": ..., "bot": ...}` pairs for exact scenarios and tone.

Keep replies short and concrete. The model is small; consistency beats cleverness.

## Base prose model (optional)

The original char-level model (`ckpt/best.pt`) still exists for open-ended motivational prose:

```sh
.venv/bin/python src/build_data.py      # downloads Gutenberg texts
.venv/bin/python src/train.py           # 4000 iters, ~20 min
.venv/bin/python src/sample.py --prompt "Keep going,"
```

## Model weights

`ckpt/chat_best.pt` (~39 MB) is committed so a fresh clone can run `src/server.py` and `src/chat.py` without retraining. `ckpt/last.pt` and the base `ckpt/best.pt` remain ignored build artifacts.

The coach checkpoint is committed directly because it is under GitHub's 100 MB file limit and keeps setup dependency-free. If the repo starts carrying several checkpoints, move them to Git LFS or GitHub Releases.

A retrain reproduces the setup but not necessarily bit-identical weights (MPS and library versions).

## Files

```
src/chat.py                 chat CLI + crisis guard
src/server.py               local web server (FastAPI)
web/index.html              chat UI
src/train.py                shared training loop
src/build_synthetic_chat.py coach corpus + BPE cache
src/topics.py               message -> topic classifier
src/model.py                GPT (tied embeddings, SDPA)
src/tokenizer.py            char + BPE tokenizers
src/build_data.py           base prose corpus
src/sample.py               base prose CLI
data/chat_seeds.jsonl       hand-written coach pairs
ckpt/chat_best.pt           trained coach
```

## Honest expectation

It handles common motivation topics with grammatical, supportive, actionable replies. It has no memory, cannot reason deeply, and will sometimes give a generic or mismatched answer. Do not use it for mental-health or medical advice.
