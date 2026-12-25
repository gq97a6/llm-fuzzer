from __future__ import annotations

import itertools
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable

from wordfreq import iter_wordlist

from .models import MessageItem, SlotConfig

SLOT_PATTERN = re.compile(r"<([a-zA-Z][a-zA-Z0-9_-]*)>")
FILL_N_PATTERN = re.compile(r"^fill[-_](\d+)[-_]?words?(?:[-_]\d+)?$", re.IGNORECASE)
FILL_WORDS_GENERIC_PATTERN = re.compile(r"^fill[-_]words?(?:[-_]\d+)?$", re.IGNORECASE)
FILL_STOP_PATTERN = re.compile(r"^fill[-_](?:until[-_])?stop(?:[-_]\d+)?$", re.IGNORECASE)
TOP_N_WORD_PATTERN = re.compile(r"^top[-_](\d+)[-_]words?(?:[-_]\d+)?$", re.IGNORECASE)

GENERATION_SLOT_SOURCES = {"fill_n_words", "fill_until_stop"}
NGRAM_SLOT_SOURCES = {"bigrams", "trigrams", "starters_2", "starters_3", "starters_4"}
NGRAMS_DIR = Path(__file__).resolve().parent.parent / "data" / "ngrams"


@lru_cache(maxsize=8)
def get_ngram_list(source: str) -> list[str]:
    """Load a frequency-ranked n-gram / sentence-starter list from data/ngrams/<source>.txt."""
    if source not in NGRAM_SLOT_SOURCES:
        return []
    path = NGRAMS_DIR / f"{source}.txt"
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def get_source_vocab_size(source: str) -> int:
    if source in NGRAM_SLOT_SOURCES:
        return len(get_ngram_list(source))
    return get_english_vocab_size()


def is_generation_slot(slot: SlotConfig) -> bool:
    return slot.source in GENERATION_SLOT_SOURCES


def infer_default_slot_config(name: str) -> SlotConfig:
    """Infer sensible default SlotConfig from slot names like <fill_words>, <fill_stop>, <fill-10-words>."""
    m_fill = FILL_N_PATTERN.match(name)
    if m_fill:
        n = max(1, min(500, int(m_fill.group(1))))
        return SlotConfig(
            name=name,
            source="fill_n_words",
            fill_words=n,
            fill_max_tokens=max(64, n * 4),
        )
    if FILL_WORDS_GENERIC_PATTERN.match(name):
        return SlotConfig(
            name=name,
            source="fill_n_words",
            fill_words=10,
            fill_max_tokens=64,
        )
    if FILL_STOP_PATTERN.match(name):
        return SlotConfig(
            name=name,
            source="fill_until_stop",
            fill_max_tokens=256,
        )
    m_top = TOP_N_WORD_PATTERN.match(name)
    if m_top:
        n = max(1, int(m_top.group(1)))
        return SlotConfig(
            name=name,
            source="top_percent",
            top_percent=10.0,
            max_words_limit=n,
            case_mode="lowercase",
        )
    return SlotConfig(name=name)


@lru_cache(maxsize=1)
def get_english_wordlist() -> list[str]:
    """Return ranked English ASCII words (alphabetic + contractions) sorted by frequency."""
    words: list[str] = []
    seen: set[str] = set()
    for w in iter_wordlist("en"):
        if not w or not w.isascii():
            continue
        cleaned = w.strip()
        if not cleaned:
            continue
        if cleaned.replace("'", "").isalpha() and not cleaned.startswith("'") and not cleaned.endswith("'"):
            if cleaned not in seen:
                seen.add(cleaned)
                words.append(cleaned)
    return words


def get_english_vocab_size() -> int:
    return len(get_english_wordlist())


def extract_slots_from_messages(messages: list[MessageItem]) -> list[str]:
    """Return ordered unique slot names referenced as <slot_name> across conversation messages."""
    found: list[str] = []
    seen: set[str] = set()
    for msg in messages:
        for match in SLOT_PATTERN.finditer(msg.content):
            name = match.group(1)
            if name not in seen:
                seen.add(name)
                found.append(name)
    return found


def apply_case_mode(words: Iterable[str], case_mode: str, min_length: int = 1) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in words:
        w = raw.strip()
        if len(w) < min_length:
            continue
        variants: list[str]
        if case_mode == "lowercase":
            variants = [w.lower()]
        elif case_mode == "capitalize":
            variants = [w[0].upper() + w[1:] if w else w]
        elif case_mode == "both":
            cap = w[0].upper() + w[1:] if w else w
            low = w.lower()
            variants = [cap, low] if cap != low else [cap]
        else:
            variants = [w]
        for v in variants:
            if v and v not in seen:
                seen.add(v)
                result.append(v)
    return result


def resolve_slot_words(
    slot: SlotConfig,
    round_words_loader: Callable[[int, str], list[str]] | None = None,
) -> list[str]:
    """Resolve a SlotConfig into a concrete deduplicated list of candidate strings."""
    raw_words: list[str] = []

    if slot.source == "top_percent":
        vocab = get_english_wordlist()
        count = max(1, round(len(vocab) * (slot.top_percent / 100.0)))
        if slot.max_words_limit is not None:
            count = min(count, slot.max_words_limit)
        raw_words = vocab[:count]
    elif slot.source in NGRAM_SLOT_SOURCES:
        vocab = get_ngram_list(slot.source)
        if not vocab:
            raw_words = []
        else:
            count = max(1, round(len(vocab) * (slot.top_percent / 100.0)))
            if slot.max_words_limit is not None:
                count = min(count, slot.max_words_limit)
            raw_words = vocab[:count]
    elif slot.source == "all_words":
        vocab = get_english_wordlist()
        if slot.max_words_limit is not None:
            raw_words = vocab[: slot.max_words_limit]
        else:
            raw_words = list(vocab)
    elif slot.source == "from_round":
        if slot.source_round is not None and round_words_loader is not None:
            raw_words = round_words_loader(slot.source_round, slot.source_field)
            if slot.max_words_limit is not None:
                raw_words = raw_words[: slot.max_words_limit]
        else:
            raw_words = []
    elif slot.source == "custom":
        raw_words = [w.strip() for w in slot.custom_words if w.strip()]
        if slot.max_words_limit is not None:
            raw_words = raw_words[: slot.max_words_limit]
    elif slot.source == "file":
        if slot.file_path:
            p = Path(slot.file_path)
            if p.is_file():
                lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
                raw_words = [line.strip() for line in lines if line.strip()]
                if slot.max_words_limit is not None:
                    raw_words = raw_words[: slot.max_words_limit]

    # For from_round with full_prefix or as_is, avoid mangling casing if user left as_is
    effective_case = slot.case_mode
    if slot.source == "from_round" and slot.source_field == "full_prefix":
        effective_case = "as_is"

    return apply_case_mode(raw_words, effective_case, slot.min_word_length)


def render_messages_with_slots(
    messages: list[MessageItem],
    slot_values: dict[str, str],
) -> list[dict[str, str]]:
    """Substitute <slot_name> placeholders in conversation messages."""
    rendered: list[dict[str, str]] = []
    for msg in messages:
        content = msg.content
        for k, v in slot_values.items():
            content = content.replace(f"<{k}>", v)
        rendered.append({"role": msg.role, "content": content})
    return rendered


def extract_assistant_prefill(rendered_messages: list[dict[str, str]]) -> str:
    """Return the trailing assistant message content if present, else empty string."""
    if rendered_messages and rendered_messages[-1]["role"] == "assistant":
        return rendered_messages[-1]["content"]
    return ""


def truncate_to_n_words(text: str, max_words: int) -> str:
    """Extract at most max_words whitespace-delimited words from generated continuation."""
    if not text:
        return ""
    # Preserve leading space if the model continued mid-sentence cleanly, then trim to N words
    tokens = text.strip().split()
    if len(tokens) <= max_words:
        return " ".join(tokens)
    return " ".join(tokens[:max_words])


def build_round1_combinations(
    messages: list[MessageItem],
    slots: dict[str, SlotConfig],
    round_words_loader: Callable[[int, str], list[str]] | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    """
    Build all combinatorial slot combinations for Round 1 from the conversation template.
    Dynamic generation slots (fill_n_words, fill_until_stop) are NOT expanded here; they
    remain as <slot_name> placeholders to be filled sequentially by the LLM at runtime.
    Returns (combinatorial_slot_names, list_of_slot_value_dicts).
    If no combinatorial slots exist in the conversation, returns ([], [{}]) (1 base case).
    """
    all_slot_names = extract_slots_from_messages(messages)
    combo_slot_names: list[str] = []
    resolved_lists: list[list[str]] = []

    for name in all_slot_names:
        cfg = slots.get(name) or infer_default_slot_config(name)
        if is_generation_slot(cfg):
            continue
        combo_slot_names.append(name)
        words = resolve_slot_words(cfg, round_words_loader)
        resolved_lists.append(words)

    if not combo_slot_names:
        return [], [{}]

    if any(len(lst) == 0 for lst in resolved_lists):
        return combo_slot_names, []

    combos: list[dict[str, str]] = []
    for prod in itertools.product(*resolved_lists):
        combos.append(dict(zip(combo_slot_names, prod)))
    return combo_slot_names, combos
