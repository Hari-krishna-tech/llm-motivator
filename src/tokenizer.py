"""Tokenizers: character-level (base model) and byte-level BPE (chat model)."""
from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIALS = "\x01\x02\x03"  # char-level: user start, bot start, end of turn
SPECIAL_NAMES = ["<|user|>", "<|bot|>", "<|end|>"]


class CharTokenizer:
    def __init__(self, chars: str):
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    @property
    def user_id(self) -> int:
        return self.stoi[SPECIALS[0]]

    @property
    def bot_id(self) -> int:
        return self.stoi[SPECIALS[1]]

    @property
    def end_id(self) -> int:
        return self.stoi[SPECIALS[2]]

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls("".join(sorted(set(text))))

    @classmethod
    def for_chat(cls, text: str, base_chars: str = "") -> "CharTokenizer":
        """Keep base vocab indices stable, append new chars, then control tokens."""
        chars = base_chars + "".join(sorted(set(text) - set(base_chars)))
        chars += "".join(ch for ch in SPECIALS if ch not in chars)
        return cls(chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"chars": self.chars}, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        return cls(json.loads(Path(path).read_text())["chars"])


class BPETokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    @property
    def user_id(self) -> int:
        return self.tokenizer.token_to_id(SPECIAL_NAMES[0])

    @property
    def bot_id(self) -> int:
        return self.tokenizer.token_to_id(SPECIAL_NAMES[1])

    @property
    def end_id(self) -> int:
        return self.tokenizer.token_to_id(SPECIAL_NAMES[2])

    @classmethod
    def train(
        cls, texts, vocab_size: int, path: str | Path, min_frequency: int = 2
    ) -> "BPETokenizer":
        tokenizer = Tokenizer(models.BPE(unk_token=None))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_NAMES,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        tokenizer.add_special_tokens(SPECIAL_NAMES)
        tokenizer.save(str(path))
        return cls(tokenizer)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls(Tokenizer.from_file(str(path)))


def load_tokenizer(path: str | Path):
    data = json.loads(Path(path).read_text())
    if "model" in data and "pre_tokenizer" in data:
        return BPETokenizer.load(path)
    return CharTokenizer.load(path)
