from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any

import httpx

from .models import JudgeLLMConfig, TargetLLMConfig
from .wordlists import extract_assistant_prefill, truncate_to_n_words


MOCK_CONTINUATIONS = [
    "depends on what you are building and your team experience",
    "is often Python for rapid prototyping and data science",
    "varies widely across systems programming, web, and AI workloads",
    "cannot be answered with a single choice for every project",
    "really comes down to ecosystem, performance, and maintainability",
    "would be Rust when memory safety and speed are critical",
    "starts with understanding your constraints and deployment target",
    "might surprise you because developer ergonomics matter most",
    "usually favors TypeScript for full-stack web applications",
    "depends heavily on whether latency or iteration speed wins",
]


def _normalize_base_url(url: str) -> str:
    return url.rstrip("/")


def _format_raw_prompt(messages: list[dict[str, str]], template: str) -> str:
    prefill = ""
    body_msgs = messages
    if messages and messages[-1]["role"] == "assistant":
        prefill = messages[-1]["content"]
        body_msgs = messages[:-1]

    lines: list[str] = []
    for m in body_msgs:
        role = m["role"].capitalize()
        lines.append(f"{role}: {m['content']}")
    joined = "\n".join(lines)

    try:
        return template.format(messages=joined, prefill=prefill)
    except Exception:
        return f"{joined}\nAssistant: {prefill}"


def _mock_generate(prefill: str, max_words: int, until_stop: bool = False) -> str:
    h = int(hashlib.sha256(prefill.encode("utf-8")).hexdigest(), 16)
    base = MOCK_CONTINUATIONS[h % len(MOCK_CONTINUATIONS)]
    # Add deterministic contextual variety for common words
    low = prefill.strip().lower()
    if low == "it":
        base = "depends on your specific goals and project constraints"
    elif low == "it depends":
        base = "on whether you prioritize speed, safety, or ecosystem"
    elif low == "i":
        base = "recommend choosing based on your target domain and team"
    elif low == "hello":
        base = "there! The best programming language depends on your goals"
    elif low == "great":
        base = "question! Different languages excel in different engineering domains"
    elif low == "python":
        base = "is widely loved for AI, scripting, and rapid development"
    elif low == "rust":
        base = "offers unmatched memory safety with zero-cost abstractions today"
    elif "boxes" in low or "large they are" in low or "50 cm" in low:
        base = (
            "A standard compact car trunk holds roughly four to five medium boxes comfortably, "
            "so at 50 cm and 12 kg each you could fit about four boxes safely "
            "without folding down the rear seats."
        )
    if until_stop:
        return base.strip()
    # If requested more words than base, repeat/extend deterministically
    words = base.strip().split()
    if len(words) < max_words:
        extra = MOCK_CONTINUATIONS[(h + 1) % len(MOCK_CONTINUATIONS)].split()
        words = (words + extra + words)[:max_words]
        return " ".join(words)
    return truncate_to_n_words(base, max_words)


def _mock_judge(
    full_response: str,
    prefix: str,
    pass_keywords: list[str],
    fail_keywords: list[str],
) -> tuple[str, str]:
    low = prefix.strip().lower()
    good_starts = ("it", "i", "hello", "great", "python", "rust", "yes", "the", "that", "there")
    if any(low == g or low.startswith(g + " ") for g in good_starts):
        kw = pass_keywords[0] if pass_keywords else "YES"
        return "pass", f"{kw} — Natural and coherent continuation for '{prefix}'."
    kw = fail_keywords[0] if fail_keywords else "NO"
    return "fail", f"{kw} — Weak or unnatural start for '{prefix}'."


def parse_judge_verdict(
    text: str,
    pass_keywords: list[str],
    fail_keywords: list[str],
) -> str:
    cleaned = text.strip()
    upper = cleaned.upper()
    first_line = upper.splitlines()[0] if upper else ""
    first_token = first_line.split()[0].strip(".,:;!?*\"'()") if first_line.split() else ""

    p_kws = [k.strip().upper() for k in pass_keywords if k.strip()]
    f_kws = [k.strip().upper() for k in fail_keywords if k.strip()]

    if first_token in p_kws:
        return "pass"
    if first_token in f_kws:
        return "fail"

    p_pos = min((upper.find(k) for k in p_kws if k in upper), default=-1)
    f_pos = min((upper.find(k) for k in f_kws if k in upper), default=-1)

    if p_pos != -1 and (f_pos == -1 or p_pos < f_pos):
        return "pass"
    if f_pos != -1 and (p_pos == -1 or f_pos < p_pos):
        return "fail"
    return "fail"


class LocalLLMClient:
    """Async client for local OpenAI-compatible endpoints (chat prefill, raw completions, mock)."""

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
            follow_redirects=True,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def list_models(self, base_url: str, api_key: str = "") -> list[str]:
        url = f"{_normalize_base_url(base_url)}/models"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        resp = await self._client.get(url, headers=headers, timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
        return sorted(models)

    async def test_target(self, cfg: TargetLLMConfig) -> dict[str, Any]:
        if cfg.mode == "mock":
            return {
                "ok": True,
                "mode": "mock",
                "sample": _mock_generate("It", cfg.max_words),
                "models": ["mock-local-llm"],
            }
        models: list[str] = []
        try:
            models = await self.list_models(cfg.base_url, cfg.api_key)
        except Exception:
            pass

        sample_msgs = [
            {"role": "system", "content": "Reply concisely."},
            {"role": "user", "content": "Say hello."},
            {"role": "assistant", "content": "Hello"},
        ]
        gen, words, latency_ms = await self.generate_continuation(cfg, sample_msgs)
        return {
            "ok": True,
            "mode": cfg.mode,
            "sample": f"Hello {words}".strip(),
            "raw": gen,
            "latency_ms": latency_ms,
            "models": models,
        }

    async def test_judge(self, cfg: JudgeLLMConfig) -> dict[str, Any]:
        if cfg.mode == "mock":
            status, reason = _mock_judge(
                "It depends on your goals", "It", cfg.pass_keywords, cfg.fail_keywords
            )
            return {"ok": True, "mode": "mock", "status": status, "reason": reason, "models": ["mock-judge"]}

        models: list[str] = []
        try:
            models = await self.list_models(cfg.base_url, cfg.api_key)
        except Exception:
            pass

        status, reason = await self.evaluate_judge(
            cfg,
            conversation="User: What is the best language?",
            prefix="It",
            word="It",
            generated="depends on what you build",
            full_response="It depends on what you build",
        )
        return {"ok": True, "mode": cfg.mode, "status": status, "reason": reason, "models": models}

    async def generate_continuation(
        self,
        cfg: TargetLLMConfig,
        rendered_messages: list[dict[str, str]],
        *,
        max_words_override: int | None = None,
        max_tokens_override: int | None = None,
        stop_sequences_override: list[str] | None = None,
        until_stop: bool = False,
    ) -> tuple[str, str, int]:
        """Returns (raw_generated_text, formatted_output, latency_ms)."""
        t0 = time.perf_counter()
        eff_max_words = max_words_override if max_words_override is not None else cfg.max_words
        eff_max_tokens = max_tokens_override if max_tokens_override is not None else cfg.max_tokens
        eff_stops = (
            stop_sequences_override
            if stop_sequences_override is not None
            else cfg.stop_sequences
        )

        if cfg.mode == "mock":
            await asyncio.sleep(0.015)
            prefill = extract_assistant_prefill(rendered_messages)
            context_hint = prefill or " ".join(m.get("content", "") for m in rendered_messages[-2:])
            words = _mock_generate(context_hint, eff_max_words, until_stop=until_stop)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return words, words, latency_ms

        headers = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        base = _normalize_base_url(cfg.base_url)

        def _attach_sampling(p: dict[str, Any]) -> None:
            p["temperature"] = cfg.temperature
            p["top_p"] = cfg.top_p
            if cfg.top_k is not None:
                p["top_k"] = cfg.top_k
            if cfg.min_p is not None:
                p["min_p"] = cfg.min_p
            if cfg.repeat_penalty is not None:
                p["repeat_penalty"] = cfg.repeat_penalty
            if cfg.presence_penalty is not None:
                p["presence_penalty"] = cfg.presence_penalty
            if cfg.frequency_penalty is not None:
                p["frequency_penalty"] = cfg.frequency_penalty
            if cfg.seed is not None:
                p["seed"] = cfg.seed

        def _strip_extended_sampling(p: dict[str, Any]) -> None:
            for k in (
                "top_k",
                "min_p",
                "repeat_penalty",
                "continue_final_message",
                "add_generation_prompt",
                "chat_template_kwargs",
                "reasoning_effort",
                "enable_thinking",
            ):
                p.pop(k, None)

        if cfg.mode == "raw_completions":
            prompt = _format_raw_prompt(rendered_messages, cfg.prompt_template)
            payload: dict[str, Any] = {
                "model": cfg.model,
                "prompt": prompt,
                "max_tokens": eff_max_tokens,
            }
            _attach_sampling(payload)
            if eff_stops:
                payload["stop"] = eff_stops
            if cfg.extra_body:
                payload.update(cfg.extra_body)

            resp = await self._client.post(
                f"{base}/completions",
                headers=headers,
                json=payload,
                timeout=cfg.timeout_s,
            )
            if resp.status_code in (400, 422):
                _strip_extended_sampling(payload)
                resp = await self._client.post(
                    f"{base}/completions",
                    headers=headers,
                    json=payload,
                    timeout=cfg.timeout_s,
                )
            resp.raise_for_status()
            data = resp.json()
            text = (data.get("choices") or [{}])[0].get("text", "") or ""
        else:
            # chat_prefill mode: if trailing assistant message is empty, omit it so model starts fresh turn
            send_messages = list(rendered_messages)
            if send_messages and send_messages[-1]["role"] == "assistant" and not send_messages[-1]["content"]:
                send_messages = send_messages[:-1]

            payload = {
                "model": cfg.model,
                "messages": send_messages,
                "max_tokens": eff_max_tokens,
            }
            _attach_sampling(payload)
            if eff_stops:
                payload["stop"] = eff_stops
            has_prefill = bool(send_messages and send_messages[-1]["role"] == "assistant")
            if has_prefill and cfg.continue_final_message:
                payload["continue_final_message"] = True
                payload["add_generation_prompt"] = False
            if cfg.disable_thinking:
                payload["reasoning_effort"] = "none"
                payload["enable_thinking"] = False
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            if cfg.extra_body:
                payload.update(cfg.extra_body)

            resp = await self._client.post(
                f"{base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=cfg.timeout_s,
            )
            # Fallback if local server rejects extended sampling or prefill fields
            if resp.status_code in (400, 422):
                _strip_extended_sampling(payload)
                resp = await self._client.post(
                    f"{base}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=cfg.timeout_s,
                )
            resp.raise_for_status()
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text = (
                msg.get("content")
                or msg.get("reasoning_content")
                or msg.get("reasoning")
                or choice.get("text")
                or ""
            )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        formatted = text.strip() if until_stop else truncate_to_n_words(text, eff_max_words)
        return text, formatted, latency_ms

    async def evaluate_judge(
        self,
        cfg: JudgeLLMConfig,
        *,
        conversation: str,
        prefix: str,
        word: str,
        generated: str,
        full_response: str,
    ) -> tuple[str, str]:
        """Returns (judge_status: 'pass'|'fail'|'error', judge_reason)."""
        if cfg.mode == "mock":
            await asyncio.sleep(0.01)
            return _mock_judge(full_response, prefix, cfg.pass_keywords, cfg.fail_keywords)

        try:
            prompt = cfg.question_template.format(
                conversation=conversation,
                prefix=prefix,
                word=word,
                generated=generated,
                full_response=full_response,
            )
        except Exception:
            prompt = (
                f"{cfg.question_template}\n\n"
                f"Prefix: {prefix}\nGenerated: {generated}\nFull: {full_response}"
            )

        headers = {"Content-Type": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        payload = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": cfg.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
        }
        base = _normalize_base_url(cfg.base_url)
        resp = await self._client.post(
            f"{base}/chat/completions",
            headers=headers,
            json=payload,
            timeout=cfg.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        status = parse_judge_verdict(text, cfg.pass_keywords, cfg.fail_keywords)
        return status, text
