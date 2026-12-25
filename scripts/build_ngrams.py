"""Build offline frequency-ranked English bigram, trigram, and 2-4 word sentence-starter lists."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "ngrams"

NORVIG_2W_URL = "https://norvig.com/ngrams/count_2w.txt"
ALPACA_URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
DOLLY_URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def clean_word_tokens(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


def is_clean_alpha(w: str) -> bool:
    return bool(w) and w.isascii() and w.replace("'", "").isalpha() and not w.startswith("'") and not w.endswith("'")


def build() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(follow_redirects=True, timeout=60.0)

    # 1. Google Web 1T bigrams from Peter Norvig (sort by frequency descending!)
    print("Downloading Norvig Google Web 1T bigrams...")
    r = client.get(NORVIG_2W_URL)
    r.raise_for_status()
    bigram_counts: Counter[str] = Counter()
    for line in r.text.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        words = parts[0].strip().lower().split()
        if len(words) == 2 and all(is_clean_alpha(w) for w in words):
            try:
                cnt = int(parts[1].strip())
            except ValueError:
                continue
            bigram_counts[f"{words[0]} {words[1]}"] += cnt
    bigrams = [k for k, _ in bigram_counts.most_common(50000)]
    (OUT_DIR / "bigrams.txt").write_text("\n".join(bigrams), encoding="utf-8")
    print(f"Saved {len(bigrams)} bigrams -> bigrams.txt (top 8: {bigrams[:8]})")

    # 2. Collect real English responses from Alpaca + Dolly for trigrams & 2/3/4-word sentence starters
    texts: list[str] = []

    print("Downloading Stanford Alpaca responses...")
    r_alp = client.get(ALPACA_URL)
    r_alp.raise_for_status()
    for item in r_alp.json():
        out = (item.get("output") or "").strip()
        if out:
            texts.append(out)

    print("Downloading Dolly-15k human responses...")
    try:
        r_dol = client.get(DOLLY_URL)
        r_dol.raise_for_status()
        for line in r_dol.text.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            out = (item.get("response") or "").strip()
            if out:
                texts.append(out)
    except Exception as exc:
        print(f"Skipping Dolly (optional): {exc}")

    client.close()
    print(f"Collected {len(texts)} English response documents.")

    trigram_counts: Counter[str] = Counter()
    start2_counts: Counter[str] = Counter()
    start3_counts: Counter[str] = Counter()
    start4_counts: Counter[str] = Counter()

    for doc in texts:
        # Weight the very first sentence of a response 3x higher for natural response openers
        sentences = [s.strip() for s in SENT_SPLIT_RE.split(doc) if s.strip()]
        for s_idx, sent in enumerate(sentences):
            toks = clean_word_tokens(sent)
            if len(toks) < 2:
                continue
            w = 3 if s_idx == 0 else 1
            start2_counts[f"{toks[0]} {toks[1]}"] += w
            if len(toks) >= 3:
                start3_counts[f"{toks[0]} {toks[1]} {toks[2]}"] += w
            if len(toks) >= 4:
                start4_counts[f"{toks[0]} {toks[1]} {toks[2]} {toks[3]}"] += w
            for i in range(len(toks) - 2):
                trigram_counts[f"{toks[i]} {toks[i+1]} {toks[i+2]}"] += 1

    def write_top(counter: Counter[str], filename: str, limit: int) -> None:
        items = [k for k, _ in counter.most_common(limit)]
        (OUT_DIR / filename).write_text("\n".join(items), encoding="utf-8")
        print(f"Saved {len(items)} entries -> {filename} (top 6: {items[:6]})")

    write_top(trigram_counts, "trigrams.txt", 50000)
    write_top(start2_counts, "starters_2.txt", 20000)
    write_top(start3_counts, "starters_3.txt", 20000)
    write_top(start4_counts, "starters_4.txt", 20000)


if __name__ == "__main__":
    build()
