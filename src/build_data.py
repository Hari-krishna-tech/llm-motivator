"""Build data/train.txt, data/val.txt (and .bin caches) from public-domain sources.

Sources are Project Gutenberg texts plus data/seeds.txt. Everything is cleaned,
reflowed into paragraphs, deduplicated, shuffled, and split 90/10.
"""
from __future__ import annotations

import argparse
import html
import random
import re
import string
import unicodedata
import urllib.request
from pathlib import Path

from tokenizer import CharTokenizer

SOURCES: list[tuple[str, str]] = [
    ("Meditations - Marcus Aurelius", "https://www.gutenberg.org/cache/epub/2680/pg2680.txt"),
    ("Walden - Thoreau", "https://www.gutenberg.org/cache/epub/205/pg205.txt"),
    ("Essays, First Series - Emerson", "https://www.gutenberg.org/cache/epub/16643/pg16643.txt"),
    ("As a Man Thinketh - Allen", "https://www.gutenberg.org/cache/epub/4507/pg4507.txt"),
    ("Enchiridion - Epictetus", "https://www.gutenberg.org/cache/epub/451/pg451.txt"),
    ("Tao Te Ching - Laozi", "https://www.gutenberg.org/cache/epub/216/pg216.txt"),
    ("Autobiography - Franklin", "https://www.gutenberg.org/cache/epub/148/pg148.txt"),
    ("The Art of War - Sun Tzu", "https://www.gutenberg.org/cache/epub/132/pg132.txt"),
    ("Moral Letters - Seneca", "https://www.gutenberg.org/cache/epub/56075/pg56075.txt"),
]

START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
TAG_RE = re.compile(r"<[^>]+>")
DOT_LEADER_RE = re.compile(r"(?:\.\s*){4,}")
WS_RE = re.compile(r"\s+")
TRANS = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"',
        "\u2013": "-", "\u2014": "-", "\u2212": "-",
        "\u2026": "...", "\u00a0": " ", "\ufeff": "", "\u00ad": "",
    }
)
BAD_PARA = ("project gutenberg", "gutenberg-tm", "gutenberg ebook", "transcriber", "produced by", "www.gutenberg")
ALLOWED = set(string.printable) - set("\t\r\x0b\x0c")


def to_ascii(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    return "".join(ch for ch in text if ch in ALLOWED)


def fetch(url: str) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": "mini-motivator/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 - network sources are best-effort
        print(f"  skip ({exc})")
        return None


def strip_boilerplate(text: str) -> str:
    m = START_RE.search(text)
    if m:
        text = text[m.end() :]
    m = END_RE.search(text)
    if m:
        text = text[: m.start()]
    return text


def clean_paragraphs(raw: str) -> list[str]:
    raw = strip_boilerplate(raw)
    text = html.unescape(TAG_RE.sub(" ", raw)).translate(TRANS)
    text = to_ascii(text.replace("\r\n", "\n").replace("\r", "\n"))

    out: list[str] = []
    for chunk in re.split(r"\n\s*\n", text):
        para = WS_RE.sub(" ", chunk).strip()
        if not (25 <= len(para) <= 2500):
            continue
        low = para.lower()
        if any(bad in low for bad in BAD_PARA):
            continue
        if DOT_LEADER_RE.search(para):
            continue
        letters = sum(ch.isalpha() for ch in para)
        if letters / len(para) < 0.55:
            continue
        if para.isupper():
            continue
        out.append(para)
    return out


def dedupe(paragraphs: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for para in paragraphs:
        key = re.sub(r"[^a-z0-9]", "", para.lower())
        if len(key) < 20 or key in seen:
            continue
        seen.add(key)
        out.append(para)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="use only data/seeds.txt")
    parser.add_argument("--max-chars", type=int, default=4_500_000)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    seeds = data_dir.joinpath("seeds.txt")
    paragraphs: list[str] = []
    if seeds.exists():
        paragraphs += [line.strip() for line in seeds.read_text().splitlines() if line.strip()]

    if not args.offline:
        for name, url in SOURCES:
            print(f"fetch: {name}")
            raw = fetch(url)
            if not raw:
                continue
            got = dedupe(clean_paragraphs(raw))
            print(f"  {len(got):,} paragraphs")
            source_chars = sum(len(p) for p in got)
            if source_chars > 900_000:
                got = got[: int(900_000 * len(got) / source_chars)]
            paragraphs += got

    paragraphs = dedupe(paragraphs)
    random.Random(1337).shuffle(paragraphs)

    kept: list[str] = []
    total = 0
    for para in paragraphs:
        if total + len(para) > args.max_chars:
            break
        kept.append(para)
        total += len(para) + 1

    body = "\n".join(kept) + "\n"
    split = body.rfind("\n", 0, int(len(body) * 0.9)) + 1
    train_text, val_text = body[:split], body[split:]
    if len(val_text) < 10_000:
        split = max(1, len(body) - 10_000)
        train_text, val_text = body[:split], body[split:]

    (data_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (data_dir / "val.txt").write_text(val_text, encoding="utf-8")

    tok = CharTokenizer.from_text(body)
    tok.save(data_dir / "vocab.json")
    (data_dir / "train.bin").write_bytes(bytes(tok.encode(train_text)))
    (data_dir / "val.bin").write_bytes(bytes(tok.encode(val_text)))

    print(f"\nparagraphs: {len(kept):,}")
    print(f"chars: {len(body):,} (train {len(train_text):,} / val {len(val_text):,})")
    print(f"vocab: {tok.vocab_size} -> {data_dir / 'vocab.json'}")


if __name__ == "__main__":
    main()
