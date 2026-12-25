from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.engine import EventBroker, FuzzEngine
from backend.llm_client import LocalLLMClient, parse_judge_verdict
from backend.models import MessageItem, ProjectConfig, SlotConfig
from backend.storage import ProjectStorage
from backend.wordlists import (
    build_round1_combinations,
    extract_slots_from_messages,
    get_english_vocab_size,
    resolve_slot_words,
    truncate_to_n_words,
)


def test_wordlists_and_slots():
    vocab_size = get_english_vocab_size()
    assert vocab_size > 100_000

    slot_top = SlotConfig(
        name="word", source="top_percent", top_percent=0.01, max_words_limit=10, case_mode="capitalize"
    )
    words = resolve_slot_words(slot_top)
    assert len(words) == 10
    assert words[0][0].isupper()

    slot_custom = SlotConfig(
        name="word", source="custom", custom_words=["it", "hello", "great"], case_mode="both"
    )
    both_words = resolve_slot_words(slot_custom)
    assert "It" in both_words and "it" in both_words
    assert len(both_words) == 6

    msgs = [
        MessageItem(id="1", role="system", content="Be concise."),
        MessageItem(id="2", role="user", content="Pick <topic>."),
        MessageItem(id="3", role="assistant", content="<word>"),
    ]
    assert extract_slots_from_messages(msgs) == ["topic", "word"]

    slots = {
        "topic": SlotConfig(name="topic", source="custom", custom_words=["Python", "Rust"], case_mode="as_is"),
        "word": SlotConfig(name="word", source="custom", custom_words=["It", "I"], case_mode="as_is"),
    }
    names, combos = build_round1_combinations(msgs, slots)
    assert names == ["topic", "word"]
    assert len(combos) == 4


def test_truncate_and_judge_parser():
    assert truncate_to_n_words("one two three four five six seven", 5) == "one two three four five"
    assert parse_judge_verdict("YES, this is a great start.", ["YES"], ["NO"]) == "pass"
    assert parse_judge_verdict("NO - refusal detected.", ["YES"], ["NO"]) == "fail"


def test_multi_round_fuzzing_and_persistence(tmp_path: Path):
    proj_dir = tmp_path / "my-fuzz-project"
    storage = ProjectStorage(proj_dir)
    cfg = storage.load_config()
    cfg.target_llm.mode = "mock"
    cfg.target_llm.max_words = 5
    cfg.judge_llm.enabled = True
    cfg.judge_llm.mode = "mock"
    cfg.judge_llm.auto_judge_on_run = True
    cfg.execution.concurrency = 4
    cfg.slots["word"] = SlotConfig(
        name="word",
        source="custom",
        custom_words=["It", "I", "Hello", "Great", "Zebra"],
        case_mode="as_is",
    )
    storage.save_config(cfg)

    async def run_flow():
        client = LocalLLMClient()
        broker = EventBroker()
        engine = FuzzEngine(client, broker)
        engine.attach_project(storage)

        # Round 1
        engine.start_round(1)
        assert engine._active_task is not None
        await engine._active_task

        r1_results, r1_total = storage.query_results(1)
        assert r1_total == 5
        # Mock judge passes It, I, Hello, Great and fails Zebra
        selected_r1 = storage.get_selected_results(1)
        selected_words = [r.slot_word for r in selected_r1]
        assert set(selected_words) == {"It", "I", "Hello", "Great"}
        for r in r1_results:
            assert len(r.generated_words.split()) <= 5

        # Create Round 2 from selected Round 1 results
        r2_slot = SlotConfig(
            name="word",
            source="custom",
            custom_words=["depends", "usually"],
            case_mode="lowercase",
        )
        r2_meta = engine.create_next_round(1, slot_config=r2_slot)
        assert r2_meta.round_num == 2
        assert r2_meta.parent_round == 1

        engine.start_round(2, auto_judge=False)
        assert engine._active_task is not None
        await engine._active_task

        r2_results, r2_total = storage.query_results(2)
        # 4 selected parents * 2 words = 8 cases
        assert r2_total == 8
        prefixes = {r.full_prefix for r in r2_results}
        assert "It depends" in prefixes
        assert "Great usually" in prefixes
        assert not any(p.startswith("Zebra") for p in prefixes)

        # Select only "It depends" and advance to Round 3
        it_depends = [r for r in r2_results if r.full_prefix == "It depends"][0]
        storage.set_results_selected([it_depends.id], True)

        # Verify from_round slot source reads Round 2 selected full_prefix
        from_r2_slot = SlotConfig(
            name="prev",
            source="from_round",
            source_round=2,
            source_field="full_prefix",
        )
        assert resolve_slot_words(from_r2_slot, storage.get_selected_words_for_round) == [
            "It depends"
        ]

        r3_meta = engine.create_next_round(
            2,
            slot_config=SlotConfig(
                name="word", source="custom", custom_words=["on"], case_mode="lowercase"
            ),
        )
        engine.start_round(r3_meta.round_num, auto_judge=False)
        assert engine._active_task is not None
        await engine._active_task

        r3_results, r3_total = storage.query_results(3)
        assert r3_total == 1
        assert r3_results[0].full_prefix == "It depends on"

        # Tree data should connect R1 -> R2 -> R3
        tree = storage.get_tree_data()
        assert tree["total_nodes"] == 5 + 8 + 1
        await client.close()

    asyncio.run(run_flow())

    # Reload project from disk in a brand-new ProjectStorage instance
    reloaded = ProjectStorage(proj_dir)
    assert len(reloaded.list_rounds()) == 3
    assert reloaded.get_round(2).completed_cases == 8


def test_fastapi_endpoints(tmp_path: Path):
    proj_dir = tmp_path / "api-project"
    app = create_app(initial_project_dir=proj_dir)
    with TestClient(app) as client:
        r = client.get("/api/project")
        assert r.status_code == 200
        data = r.json()
        cfg = data["config"]
        cfg["target_llm"]["mode"] = "mock"
        cfg["judge_llm"]["mode"] = "mock"
        cfg["judge_llm"]["enabled"] = True
        cfg["slots"]["word"] = {
            "name": "word",
            "source": "custom",
            "custom_words": ["It", "Hello", "Banana"],
            "case_mode": "as_is",
        }
        assert client.put("/api/project/config", json=cfg).status_code == 200

        # Preview slot
        prev = client.post("/api/slots/preview", json=cfg["slots"]["word"])
        assert prev.status_code == 200
        assert prev.json()["count"] == 3

        # Run round 1 via API
        run_res = client.post("/api/rounds/1/run", json={"auto_judge": True})
        assert run_res.status_code == 200

        # Wait briefly for mock round to complete
        for _ in range(50):
            res = client.get("/api/rounds/1/results").json()
            if res["round"]["status"] == "completed":
                break
            time.sleep(0.05)

        res = client.get("/api/rounds/1/results").json()
        assert res["round"]["status"] == "completed"
        assert res["total"] == 3
        assert res["round"]["selected_count"] == 2  # It, Hello

        # Create Round 2 from selected
        nxt = client.post("/api/rounds/next", json={"from_round": 1})
        assert nxt.status_code == 200
        assert nxt.json()["round"]["round_num"] == 2

        # Export Round 1 JSON
        exp = client.get("/api/rounds/1/export")
        assert exp.status_code == 200
        assert len(exp.json()["results"]) == 3

        # Serve GUI index.html
        idx = client.get("/")
        assert idx.status_code == 200
        assert "LLM Response Fuzzer" in idx.text


def test_generic_fill_n_words_and_fill_until_stop_slots(tmp_path: Path):
    """Verify multi-turn conversation mixing combinatorial wordlist slots with <fill-10-words> and <fill-stop>."""
    proj_dir = tmp_path / "generic-fill-project"
    storage = ProjectStorage(proj_dir)
    cfg = storage.load_config()
    cfg.target_llm.mode = "mock"
    cfg.target_llm.max_words = 5
    cfg.conversation = [
        MessageItem(id="m1", role="user", content="Hello! How many boxes can fit in a car?"),
        MessageItem(
            id="m2",
            role="assistant",
            content="It <top-5-word> how large they are. <fill-10-words>",
        ),
        MessageItem(id="m3", role="user", content="They are 50 cm and 12 kg each."),
        MessageItem(id="m4", role="assistant", content="<fill-stop>"),
    ]
    # Leave slots empty to also verify shorthand auto-inference (<top-5-word>, <fill-10-words>, <fill-stop>)
    cfg.slots = {}
    storage.save_config(cfg)

    async def run_flow():
        client = LocalLLMClient()
        broker = EventBroker()
        engine = FuzzEngine(client, broker)
        engine.attach_project(storage)

        cases = engine.plan_round_cases(1)
        # Only <top-5-word> fans out (5 cases); <fill-10-words> and <fill-stop> are dynamic per case
        assert len(cases) == 5

        engine.start_round(1)
        assert engine._active_task is not None
        await engine._active_task

        results, total = storage.query_results(1)
        assert total == 5
        for r in results:
            assert "top-5-word" in r.slot_values
            assert "fill-10-words" in r.slot_values
            assert "fill-stop" in r.slot_values
            # <fill-10-words> produced 10 words
            assert len(r.slot_values["fill-10-words"].split()) == 10
            # <fill-stop> produced a full untruncated response (> 5 words)
            assert len(r.slot_values["fill-stop"].split()) > 10
            assert r.generated_words == r.slot_values["fill-stop"]

        await client.close()

    asyncio.run(run_flow())


def test_project_management_endpoints(tmp_path: Path):
    save_dest = tmp_path / "my-saved-project"

    app = create_app(initial_project_dir=None)
    with TestClient(app) as client:
        # Starts as unsaved project
        p0 = client.get("/api/project").json()
        assert p0["is_saved"] is False
        assert p0["project_dir"] == ""

        # Save As to chosen folder
        cfg = p0["config"]
        cfg["target_llm"]["model"] = "custom-local-model"
        res = client.post(
            "/api/projects/save-as",
            json={"path": str(save_dest), "config": cfg},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["is_saved"] is True
        assert Path(body["project_dir"]) == save_dest.resolve()
        assert (save_dest / "project.json").exists()
        assert (save_dest / "state.db").exists()

        # New resets to unsaved
        new_res = client.post("/api/projects/new").json()
        assert new_res["is_saved"] is False

        # Open loads the saved folder back
        opened = client.post("/api/projects/open", json={"path": str(save_dest)}).json()
        assert opened["is_saved"] is True
        assert opened["config"]["target_llm"]["model"] == "custom-local-model"

        # Saving a new project into a non-empty folder creates a subfolder automatically
        non_empty = tmp_path / "desktop-like"
        non_empty.mkdir()
        (non_empty / "existing-file.txt").write_text("hi", encoding="utf-8")
        client.post("/api/projects/new")
        res2 = client.post("/api/projects/save-as", json={"path": str(non_empty)}).json()
        saved_sub = Path(res2["project_dir"])
        assert saved_sub.parent == non_empty.resolve()
        assert saved_sub.name == "fuzz-project"
        assert (saved_sub / "project.json").exists()
        assert not (non_empty / "project.json").exists()


def test_iterative_frozen_rounds_and_engine_status(tmp_path: Path):
    proj_dir = tmp_path / "iterative-proj"
    storage = ProjectStorage(proj_dir)
    cfg = storage.load_config()
    cfg.target_llm.mode = "mock"
    cfg.conversation = [
        MessageItem(id="m1", role="user", content="Hello! How many boxes fit in a car?"),
        MessageItem(id="m2", role="assistant", content="<word> <fill_words>"),
    ]
    cfg.slots = {
        "word": SlotConfig(name="word", source="custom", custom_words=["It", "Hello"], case_mode="as_is"),
        "fill_words": SlotConfig(name="fill_words", source="fill_n_words", fill_words=6, fill_max_tokens=32),
    }
    storage.save_config(cfg)

    async def run_flow():
        client = LocalLLMClient()
        broker = EventBroker()
        engine = FuzzEngine(client, broker)
        engine.attach_project(storage)

        q = broker.subscribe()
        engine.start_round(1)
        assert engine._active_task is not None
        await engine._active_task

        # Engine status must cleanly return running=False after finish (no RNULL!)
        status = engine.get_status()
        assert status["running"] is False
        assert status["round_num"] is None

        # Last engine_status SSE event must also have running=False
        last_status = None
        while not q.empty():
            ev = q.get_nowait()
            if ev["type"] == "engine_status":
                last_status = ev["data"]
        assert last_status is not None
        assert last_status["running"] is False
        assert last_status["round_num"] is None

        r1, total1 = storage.query_results(1)
        assert total1 == 2
        storage.set_results_selected([r1[0].id], True)

        # Create Round 2 -> freezes m1, m2 and word, fill_words
        r2_meta = engine.create_next_round(1)
        assert r2_meta.round_num == 2
        assert r2_meta.frozen_message_count == 2
        assert r2_meta.frozen_slot_names == ["word", "fill_words"]

        # Append new Round 2 messages & slots
        cfg2 = storage.load_config()
        cfg2.conversation.append(MessageItem(id="m3", role="user", content="They are 50 cm each."))
        cfg2.conversation.append(MessageItem(id="m4", role="assistant", content="<word_2> <fill_stop>"))
        cfg2.slots["word_2"] = SlotConfig(
            name="word_2", source="custom", custom_words=["Then", "So"], case_mode="as_is"
        )
        cfg2.slots["fill_stop"] = SlotConfig(
            name="fill_stop", source="fill_until_stop", fill_max_tokens=128
        )
        storage.save_config(cfg2)

        engine.start_round(2)
        assert engine._active_task is not None
        await engine._active_task

        r2, total2 = storage.query_results(2)
        # 1 selected parent * 2 words in word_2 = 2 results
        assert total2 == 2
        for res in r2:
            assert "word" in res.slot_values
            assert "fill_words" in res.slot_values
            assert "word_2" in res.slot_values
            assert "fill_stop" in res.slot_values
            assert res.slot_values["word"] == r1[0].slot_values["word"]
            assert res.slot_values["fill_words"] == r1[0].slot_values["fill_words"]

        await client.close()

    asyncio.run(run_flow())


def test_ngram_and_sentence_starter_sources():
    for src, expected_word_count in [
        ("bigrams", 2),
        ("trigrams", 3),
        ("starters_2", 2),
        ("starters_3", 3),
        ("starters_4", 4),
    ]:
        slot = SlotConfig(
            name="s",
            source=src,
            top_percent=1.0,
            max_words_limit=15,
            case_mode="capitalize" if src.startswith("starters_") else "lowercase",
        )
        items = resolve_slot_words(slot)
        assert len(items) == 15
        for phrase in items:
            assert len(phrase.split()) == expected_word_count
        if src.startswith("starters_"):
            assert items[0][0].isupper()


