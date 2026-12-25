# GEMINI.md

Context and conventions for working on this repository.

## Overview

**LLM Fuzzer** is a local Python (FastAPI) + vanilla HTML/CSS/JS application for brute-force prefill fuzzing of OpenAI-compatible local LLM endpoints.

## Layout

- `run.py` — CLI entry point launching `uvicorn` and opening the browser.
- `backend/models.py` — Pydantic models (`ProjectConfig`, `SlotConfig`, `TargetLLMConfig`, `JudgeLLMConfig`, `RoundMeta`, `FuzzResult`).
- `backend/wordlists.py` — Wordlist, n-gram (`data/ngrams/*.txt`), and combinatorial slot resolution.
- `backend/storage.py` — Per-project directory storage (`project.json` + SQLite `state.db`).
- `backend/llm_client.py` — Async `httpx` client for `/v1/chat/completions` (prefill) and `/v1/completions`, sampling parameters, thinking toggle, and Judge LLM evaluation.
- `backend/engine.py` — Concurrent fuzzing/judging engine, SSE `EventBroker`, iterative round planning with frozen messages/slots, and sequential multi-fill execution.
- `backend/system_dialogs.py` — Native OS folder/file pickers via isolated `tkinter` subprocesses.
- `backend/app.py` — FastAPI routes, SSE `/api/events`, and static frontend serving.
- `frontend/` — Single-page UI (`index.html`, `styles.css`, `app.js`). Neutral dark-gray palette, no build step.
- `data/ngrams/` — Offline frequency-ranked `bigrams.txt`, `trigrams.txt`, and `starters_{2,3,4}.txt`.
- `scripts/build_ngrams.py` — Script to regenerate `data/ngrams/`.
- `tests/test_fuzzer.py` — End-to-end pytest suite (uses internal mock mode).

## Commands

- Run app: `.\.venv\Scripts\python.exe run.py`
- Run tests: `.\.venv\Scripts\pytest.exe -v`

## Conventions

- Keep UI neutral dark gray; use color only as a restrained accent.
- Avoid UI bloat, unnecessary modals, or mock/demo options in the GUI.
- Never commit user project directories (`projects/`, `*.db*`, `.venv/`).
