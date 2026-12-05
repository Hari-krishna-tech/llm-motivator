"""Talk to the motivational coach checkpoint.

Usage:
    python src/chat.py --prompt "I keep procrastinating on my goals"
    python src/chat.py --interactive
"""
from __future__ import annotations

import argparse
import os
import re

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from model import GPT, GPTConfig
from tokenizer import load_tokenizer
from topics import classify

CRISIS_TERMS = (
    "suicide", "kill myself", "killing myself", "end my life", "want to die",
    "self harm", "self-harm", "hurt myself", "cut myself", "no reason to live",
)
CRISIS_REPLY = (
    "I am really sorry you are feeling this. This is bigger than a motivation talk, "
    "and you deserve real support right now.\n"
    "  US: call or text 988 (Suicide and Crisis Lifeline)\n"
    "  US: text HOME to 741741 (Crisis Text Line)\n"
    "  Anywhere: https://findahelpline.com\n"
    "  If you are in immediate danger, call your local emergency number.\n"
    "Please reach out to a person you trust or a professional today."
)


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load(path: str, vocab: str, device: torch.device) -> tuple[GPT, object, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = GPTConfig(**checkpoint["config"])
    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, load_tokenizer(vocab), checkpoint


@torch.no_grad()
def respond(
    model: GPT,
    tokenizer,
    user: str,
    device: torch.device,
    temp: float,
    top_k: int,
    max_new_tokens: int,
) -> str:
    user = " ".join(user.split())[:400]
    if any(term in user.lower() for term in CRISIS_TERMS):
        return CRISIS_REPLY

    label = classify(user)
    prompt_ids = [tokenizer.user_id] + tokenizer.encode(f"[{label}] {user}") + [tokenizer.bot_id]
    prompt_ids = prompt_ids[-model.config.block_size :]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    end_id = tokenizer.end_id
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temp,
        top_k=top_k,
        stop_token=end_id,
    )
    new_ids = out[0].tolist()[len(prompt_ids) :]
    finished = bool(new_ids) and new_ids[-1] == end_id
    text = tokenizer.decode([i for i in new_ids if i != end_id]).strip()
    for special in ("<|user|>", "<|bot|>", "<|end|>", "\x01", "\x02", "\x03"):
        text = text.replace(special, "")
    text = re.sub(r"^\s*\[[^\]]{1,30}\]\s*", "", text).strip()
    if not finished:
        boundary = max(text.rfind(". "), text.rfind("! "), text.rfind("? "))
        if boundary > len(text) * 0.5:
            text = text[: boundary + 1]
    return text or "Say a little more about what is going on, and we will find one next step."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="ckpt/chat_best.pt")
    parser.add_argument("--vocab", default="data/chat_tokenizer.json")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = pick_device(args.device)
    model, tokenizer, checkpoint = load(args.ckpt, args.vocab, device)
    print(
        f"coach ckpt step {checkpoint.get('step', '?')} | val loss "
        f"{checkpoint.get('val_loss', float('nan')):.4f} | temp {args.temp}\n"
    )

    def reply(text: str) -> None:
        print(f"you> {text}")
        print(f"bot> {respond(model, tokenizer, text, device, args.temp, args.top_k, args.max_new_tokens)}\n")

    if args.interactive:
        print("Type a message. Ctrl-C or 'quit' to exit.\n")
        while True:
            try:
                text = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if text.lower() in {"quit", "exit"}:
                break
            if text:
                print(f"bot> {respond(model, tokenizer, text, device, args.temp, args.top_k, args.max_new_tokens)}\n")
    else:
        reply(args.prompt or "I need some motivation today.")


if __name__ == "__main__":
    main()
