"""Train the char-level GPT on data/train.bin."""
from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from model import GPT, GPTConfig


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_tokens(path: Path, dtype: str = "uint8") -> np.ndarray:
    if not path.exists():
        raise SystemExit(f"missing {path}; run the data builder first")
    return np.fromfile(path, dtype=dtype)


def get_batch(
    data: np.ndarray, block_size: int, batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix]
    )
    if device.type == "mps":
        return x.to(device), y.to(device)
    return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
        device, non_blocking=True
    )


@torch.no_grad()
def estimate_loss(model: GPT, data: np.ndarray, args, device: torch.device) -> float:
    model.eval()
    losses = torch.zeros(args.eval_iters)
    for k in range(args.eval_iters):
        x, y = get_batch(data, args.block_size, args.batch_size, device)
        _, loss = model(x, y)
        losses[k] = loss.item()
    model.train()
    return losses.mean().item()


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.iters - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--prefix", default="", help="bin file prefix, e.g. 'chat_' for chat_train.bin")
    parser.add_argument("--dtype", default="uint8", help="token dtype in .bin files (chat uses uint16)")
    parser.add_argument("--vocab-size", type=int, default=0, help="override vocab size (0 = infer)")
    parser.add_argument("--out", default="ckpt/best.pt")
    parser.add_argument("--iters", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=192)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--init", default=None, help="checkpoint to warm-start from")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)

    data_dir = Path(args.data_dir)
    train_data = load_tokens(data_dir / f"{args.prefix}train.bin", args.dtype)
    val_data = load_tokens(data_dir / f"{args.prefix}val.bin", args.dtype)

    vocab_size = args.vocab_size or int(max(train_data.max(), val_data.max())) + 1
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", weights_only=False)
        old_state = checkpoint["model"]
        old_vocab = checkpoint["config"]["vocab_size"]
        new_state = model.state_dict()
        for key, value in old_state.items():
            if key in ("transformer.wte.weight", "lm_head.weight"):
                continue
            if key in new_state and new_state[key].shape == value.shape:
                new_state[key] = value
        model.load_state_dict(new_state)
        with torch.no_grad():
            old_emb = old_state["transformer.wte.weight"]
            new_emb = model.transformer["wte"].weight
            new_emb[:old_vocab].copy_(old_emb)
            if new_emb.shape[0] > old_vocab:
                new_emb[old_vocab:].copy_(old_emb.mean(0, keepdim=True))
        print(f"warm start: {args.init} (vocab {old_vocab} -> {vocab_size})")
    print(f"device {device} | params {model.num_params():,} | vocab {vocab_size}")
    print(f"train {len(train_data):,} chars | val {len(val_data):,} chars")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    last_val = float("inf")
    step = -1
    start = time.time()

    def save(path: Path, step: int, val_loss: float) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "config": asdict(config),
                "step": step,
                "val_loss": val_loss,
            },
            path,
        )

    try:
        for step in range(args.iters):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step, args)

            x, y = get_batch(train_data, args.block_size, args.batch_size, device)
            _, loss = model(x, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step % 10 == 0 or step == args.iters - 1:
                elapsed = time.time() - start
                tps = (step + 1) * args.batch_size * args.block_size / max(elapsed, 1e-9)
                print(
                    f"step {step:5d}/{args.iters} | loss {loss.item():.4f} "
                    f"| lr {optimizer.param_groups[0]['lr']:.2e} | {tps:,.0f} tok/s"
                )

            if (step + 1) % args.eval_interval == 0 or step == args.iters - 1:
                val_loss = estimate_loss(model, val_data, args, device)
                last_val = val_loss
                marker = ""
                if val_loss < best_val:
                    best_val = val_loss
                    save(out_path, step + 1, val_loss)
                    marker = " *best*"
                print(f"  eval @ {step + 1}: val loss {val_loss:.4f}{marker}")
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        save(out_path.with_name("last.pt"), step + 1, last_val)
        elapsed = time.time() - start
        print(f"done in {elapsed / 60:.1f} min | best val {best_val:.4f} | {out_path}")


if __name__ == "__main__":
    main()
