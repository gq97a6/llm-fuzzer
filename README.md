# LLM Fuzzer

Local web tool for brute-force prefill fuzzing and mapping LLM responses across OpenAI-compatible endpoints (LM Studio, Ollama, llama.cpp, vLLM).

## What it does

- **Conversation builder**: Build multi-turn `system` / `user` / `assistant` messages and insert slots:
  - **Word slots**: English top words, 2–4 word sentence starters, bigrams, trigrams, words from a previous round, custom lists, or a wordlist file.
  - **Fill slots**: `Fill N Words` or `Fill until stop token`, executed sequentially left-to-right per word combination.
- **Iterative rounds**: Run a round, select the responses you want to keep, and commit to the next round. Previous messages and slots freeze so you can append new turns or slots on top of the selected branches.
- **Concurrency & Judge LLM**: Run requests in parallel with full sampling controls (including presets for Qwen, Gemma, Mistral, Llama 3, DeepSeek) and optional automated filtering with a Judge LLM.
- **Project folders**: Save and open self-contained project directories (`project.json` + SQLite `state.db`).

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
python run.py
```

Opens the UI at `http://127.0.0.1:8765`. Options: `--host`, `--port`, `--no-browser`.

## Tests

```bash
pytest -v
```
