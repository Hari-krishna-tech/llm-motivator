"""Generate motivational text from a trained checkpoint."""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from model import GPT, GPTConfig
from tokenizer import load_tokenizer


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="ckpt/best.pt")
    parser.add_argument("--vocab", default="data/vocab.json")
    parser.add_argument("--prompt", default="Keep going,")
    parser.add_argument("--max-new-tokens", type=int, default=400)
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = pick_device(args.device)
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["config"])
    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer = load_tokenizer(args.vocab)
    prompt_ids = tokenizer.encode(args.prompt) or tokenizer.encode("\n")
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    print(
        f"ckpt step {checkpoint.get('step', '?')} | val loss "
        f"{checkpoint.get('val_loss', float('nan')):.4f} | temp {args.temp} | top-k {args.top_k}\n"
    )
    for i in range(args.samples):
        out = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temp,
            top_k=args.top_k,
        )
        text = tokenizer.decode(out[0].tolist())
        if args.samples > 1:
            print(f"--- sample {i + 1} ---")
        print(text.strip())
        print()


if __name__ == "__main__":
    main()
