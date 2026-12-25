from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .engine import EventBroker, FuzzEngine
from .llm_client import LocalLLMClient
from .models import JudgeLLMConfig, ProjectConfig, SlotConfig, TargetLLMConfig
from .storage import ProjectStorage, create_temp_storage
from .system_dialogs import pick_file_native, pick_folder_native
from .wordlists import (
    get_english_vocab_size,
    get_source_vocab_size,
    is_generation_slot,
    resolve_slot_words,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class OpenProjectRequest(BaseModel):
    path: str


class SaveAsProjectRequest(BaseModel):
    path: str
    config: ProjectConfig | None = None


class PickDialogRequest(BaseModel):
    title: str = "Select Folder"
    initial_dir: str | None = None


class CreateNextRoundRequest(BaseModel):
    from_round: int
    name: str | None = None
    slot_config: SlotConfig | None = None


class RunRoundRequest(BaseModel):
    auto_judge: bool | None = None
    auto_advance_rounds: int = 0


class JudgeRoundRequest(BaseModel):
    only_pending: bool = True


class SelectResultsRequest(BaseModel):
    result_ids: list[int]
    selected: bool


class BulkSelectRequest(BaseModel):
    action: str  # select_all | deselect_all | select_judge_pass | invert
    search: str = ""
    judge_filter: str = "all"


def _sanitize_dirname(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-.")
    return cleaned or "fuzz-project"


def create_app(initial_project_dir: str | Path | None = None) -> FastAPI:
    llm_client = LocalLLMClient()
    broker = EventBroker()
    engine = FuzzEngine(llm_client, broker)

    project_state = {"is_saved": False}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if initial_project_dir is not None:
            storage = ProjectStorage(initial_project_dir)
            storage.load_config()
            storage.ensure_round_exists(1, name="Round 1", parent_round=None)
            engine.attach_project(storage)
            project_state["is_saved"] = True
        else:
            storage = create_temp_storage()
            engine.attach_project(storage)
            project_state["is_saved"] = False
        try:
            yield
        finally:
            engine.stop()
            await llm_client.close()

    app = FastAPI(title="LLM Response Fuzzer", lifespan=lifespan)
    app.state.engine = engine
    app.state.broker = broker
    app.state.llm_client = llm_client

    def require_storage() -> ProjectStorage:
        if engine.storage is None:
            raise HTTPException(status_code=400, detail="No project loaded")
        return engine.storage

    @app.post("/api/system/pick-folder")
    async def api_pick_folder(req: PickDialogRequest) -> dict[str, Any]:
        init = req.initial_dir or (
            str(engine.storage.project_dir.parent)
            if engine.storage and project_state["is_saved"]
            else str(Path.home() / "Desktop")
        )
        try:
            picked = await pick_folder_native(title=req.title, initial_dir=init)
            return {"cancelled": picked is None, "path": picked}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/api/system/pick-file")
    async def api_pick_file(req: PickDialogRequest) -> dict[str, Any]:
        init = req.initial_dir or (
            str(engine.storage.project_dir)
            if engine.storage and project_state["is_saved"]
            else str(Path.home() / "Desktop")
        )
        try:
            picked = await pick_file_native(title=req.title, initial_dir=init)
            return {"cancelled": picked is None, "path": picked}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/api/projects/new")
    async def api_new_project() -> dict[str, Any]:
        storage = create_temp_storage()
        engine.attach_project(storage)
        project_state["is_saved"] = False
        cfg = storage.load_config()
        return {
            "project_dir": "",
            "is_saved": False,
            "config": cfg.model_dump(),
            "rounds": [r.model_dump() for r in storage.list_rounds()],
            "engine": engine.get_status(),
        }

    @app.post("/api/projects/open")
    async def api_open_project(req: OpenProjectRequest) -> dict[str, Any]:
        target_dir = Path(req.path.strip()).expanduser().resolve()
        storage = ProjectStorage(target_dir)
        cfg = storage.load_config()
        storage.ensure_round_exists(1, name="Round 1", parent_round=None)
        engine.attach_project(storage)
        project_state["is_saved"] = True
        return {
            "project_dir": str(storage.project_dir),
            "is_saved": True,
            "config": cfg.model_dump(),
            "rounds": [r.model_dump() for r in storage.list_rounds()],
            "engine": engine.get_status(),
        }

    @app.post("/api/projects/save-as")
    async def api_save_as_project(req: SaveAsProjectRequest) -> dict[str, Any]:
        current = require_storage()
        if req.config is not None:
            current.save_config(req.config)
        target_dir = Path(req.path.strip()).expanduser().resolve()

        # If the selected folder is not empty, create a new project subfolder inside it
        if target_dir != current.project_dir and target_dir.exists() and any(target_dir.iterdir()):
            raw_name = (req.config.name if req.config else "") or ""
            if raw_name.strip().lower() in ("", "unsaved project", "untitled fuzz project"):
                base_name = "fuzz-project"
            else:
                base_name = _sanitize_dirname(raw_name)
            candidate = target_dir / base_name
            idx = 2
            while candidate.exists() and any(candidate.iterdir()):
                candidate = target_dir / f"{base_name}-{idx}"
                idx += 1
            target_dir = candidate.resolve()

        if target_dir == current.project_dir:
            new_storage = current
        else:
            new_storage = current.copy_to(target_dir)
            engine.attach_project(new_storage)
        project_state["is_saved"] = True
        cfg = new_storage.load_config()
        return {
            "project_dir": str(new_storage.project_dir),
            "is_saved": True,
            "config": cfg.model_dump(),
            "rounds": [r.model_dump() for r in new_storage.list_rounds()],
            "engine": engine.get_status(),
        }

    @app.get("/api/project")
    async def api_get_project() -> dict[str, Any]:
        storage = require_storage()
        cfg = storage.load_config()
        return {
            "project_dir": str(storage.project_dir) if project_state["is_saved"] else "",
            "is_saved": project_state["is_saved"],
            "config": cfg.model_dump(),
            "rounds": [r.model_dump() for r in storage.list_rounds()],
            "engine": engine.get_status(),
            "english_vocab_size": get_english_vocab_size(),
        }

    @app.put("/api/project/config")
    async def api_save_config(cfg: ProjectConfig) -> dict[str, Any]:
        storage = require_storage()
        saved = storage.save_config(cfg)
        return {"config": saved.model_dump()}

    @app.post("/api/slots/preview")
    async def api_preview_slot(slot: SlotConfig) -> dict[str, Any]:
        storage = require_storage()
        if is_generation_slot(slot):
            desc = (
                f"Generates {slot.fill_words} words"
                if slot.source == "fill_n_words"
                else f"Generates until stop token (up to ~{max(1, round(slot.fill_max_tokens / 1.8))} words)"
            )
            return {
                "dynamic": True,
                "count": 1,
                "sample": [desc],
                "english_vocab_size": get_english_vocab_size(),
            }
        words = resolve_slot_words(
            slot, round_words_loader=storage.get_selected_words_for_round
        )
        return {
            "dynamic": False,
            "count": len(words),
            "sample": words[:40],
            "dataset_size": get_source_vocab_size(slot.source),
            "english_vocab_size": get_english_vocab_size(),
        }

    @app.post("/api/llm/test-target")
    async def api_test_target(cfg: TargetLLMConfig) -> dict[str, Any]:
        try:
            return await llm_client.test_target(cfg)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @app.post("/api/llm/test-judge")
    async def api_test_judge(cfg: JudgeLLMConfig) -> dict[str, Any]:
        try:
            return await llm_client.test_judge(cfg)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @app.get("/api/rounds")
    async def api_list_rounds() -> dict[str, Any]:
        storage = require_storage()
        return {"rounds": [r.model_dump() for r in storage.list_rounds()]}

    @app.get("/api/rounds/{round_num}/plan")
    async def api_plan_round(round_num: int) -> dict[str, Any]:
        storage = require_storage()
        meta = storage.ensure_round_exists(round_num)
        rounds = storage.list_rounds()
        committed = any(r.parent_round == round_num for r in rounds)
        if committed:
            return {
                "round_num": round_num,
                "total": meta.total_cases or meta.completed_cases,
                "already_completed": meta.completed_cases,
                "pending": 0,
                "sample_prefixes": [],
            }
        cases = engine.plan_round_cases(round_num)
        existing = storage.get_existing_case_keys(round_num)
        pending = [c for c in cases if c.case_key not in existing]
        return {
            "round_num": round_num,
            "total": len(cases),
            "already_completed": len(cases) - len(pending),
            "pending": len(pending),
            "sample_prefixes": [c.full_prefix for c in cases[:15]],
        }

    @app.post("/api/rounds/next")
    async def api_create_next_round(req: CreateNextRoundRequest) -> dict[str, Any]:
        try:
            meta = engine.create_next_round(
                req.from_round, slot_config=req.slot_config, name=req.name
            )
            return {"round": meta.model_dump()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.put("/api/rounds/{round_num}/slot")
    async def api_update_round_slot(round_num: int, slot: SlotConfig) -> dict[str, Any]:
        storage = require_storage()
        meta = storage.update_round(round_num, slot_config=slot)
        return {"round": meta.model_dump()}

    @app.delete("/api/rounds/{round_num}")
    async def api_delete_round(round_num: int) -> dict[str, Any]:
        if round_num == 1:
            raise HTTPException(status_code=400, detail="Cannot delete Round 1; use Clear instead.")
        storage = require_storage()
        storage.delete_round(round_num)
        return {"ok": True, "rounds": [r.model_dump() for r in storage.list_rounds()]}

    @app.post("/api/rounds/{round_num}/clear")
    async def api_clear_round(round_num: int) -> dict[str, Any]:
        if engine.is_running() and engine.get_status().get("round_num") == round_num:
            raise HTTPException(status_code=409, detail="Stop the running task first.")
        storage = require_storage()
        storage.clear_round_results(round_num)
        return {"round": storage.get_round(round_num).model_dump()}

    @app.post("/api/rounds/{round_num}/run")
    async def api_run_round(round_num: int, req: RunRoundRequest) -> dict[str, Any]:
        try:
            status = engine.start_round(
                round_num,
                auto_judge=req.auto_judge,
                auto_advance_rounds=req.auto_advance_rounds,
            )
            return {"engine": status}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/rounds/{round_num}/judge")
    async def api_judge_round(round_num: int, req: JudgeRoundRequest) -> dict[str, Any]:
        try:
            status = engine.start_judge_round(round_num, only_pending=req.only_pending)
            return {"engine": status}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/engine/pause")
    async def api_pause() -> dict[str, Any]:
        engine.pause()
        return {"engine": engine.get_status()}

    @app.post("/api/engine/resume")
    async def api_resume() -> dict[str, Any]:
        engine.resume()
        return {"engine": engine.get_status()}

    @app.post("/api/engine/stop")
    async def api_stop() -> dict[str, Any]:
        engine.stop()
        return {"engine": engine.get_status()}

    @app.get("/api/rounds/{round_num}/results")
    async def api_get_results(
        round_num: int,
        search: str = Query(default=""),
        selected_only: bool = Query(default=False),
        judge_filter: str = Query(default="all"),
        parent_prefix: str = Query(default=""),
        sort_by: str = Query(default="id"),
        sort_dir: str = Query(default="asc"),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=200, ge=1, le=2000),
    ) -> dict[str, Any]:
        storage = require_storage()
        meta = storage.ensure_round_exists(round_num)
        results, total = storage.query_results(
            round_num,
            search=search,
            selected_only=selected_only,
            judge_filter=judge_filter,
            parent_prefix=parent_prefix,
            sort_by=sort_by,
            sort_dir=sort_dir,
            offset=offset,
            limit=limit,
        )
        # Distinct parent prefixes for quick filter dropdown on Round 2+
        parent_prefixes: list[str] = []
        if meta.parent_round is not None:
            parent_prefixes = [
                r.full_prefix for r in storage.get_selected_results(meta.parent_round)
            ]
        return {
            "round": meta.model_dump(),
            "total": total,
            "offset": offset,
            "limit": limit,
            "parent_prefixes": parent_prefixes,
            "results": [r.model_dump() for r in results],
        }

    @app.post("/api/results/select")
    async def api_select_results(req: SelectResultsRequest) -> dict[str, Any]:
        storage = require_storage()
        rounds = storage.list_rounds()
        committed_rounds = {r.parent_round for r in rounds if r.parent_round is not None}
        if committed_rounds and req.result_ids:
            with storage._connect() as conn:
                placeholders = ",".join("?" for _ in req.result_ids)
                rnums = {
                    row["round_num"]
                    for row in conn.execute(
                        f"SELECT DISTINCT round_num FROM results WHERE id IN ({placeholders})",
                        req.result_ids,
                    ).fetchall()
                }
            if rnums & committed_rounds:
                raise HTTPException(
                    status_code=400,
                    detail="Cannot change selections on a round that has already committed to a next round.",
                )
        updated = storage.set_results_selected(req.result_ids, req.selected)
        return {
            "updated": updated,
            "rounds": [r.model_dump() for r in storage.list_rounds()],
        }

    @app.post("/api/rounds/{round_num}/bulk-select")
    async def api_bulk_select(round_num: int, req: BulkSelectRequest) -> dict[str, Any]:
        storage = require_storage()
        rounds = storage.list_rounds()
        if any(r.parent_round == round_num for r in rounds):
            raise HTTPException(
                status_code=400,
                detail="Cannot change selections on a round that has already committed to a next round.",
            )
        updated = storage.bulk_select_round(
            round_num,
            req.action,
            search=req.search,
            judge_filter=req.judge_filter,
        )
        return {
            "updated": updated,
            "round": storage.get_round(round_num).model_dump(),
        }

    @app.get("/api/rounds/{round_num}/export")
    async def api_export_round(round_num: int) -> JSONResponse:
        storage = require_storage()
        payload = storage.export_round_json(round_num)
        return JSONResponse(
            content=payload,
            headers={
                "Content-Disposition": f'attachment; filename="round_{round_num}_results.json"'
            },
        )

    @app.get("/api/tree")
    async def api_get_tree() -> dict[str, Any]:
        storage = require_storage()
        return storage.get_tree_data()

    @app.get("/api/events")
    async def api_events() -> StreamingResponse:
        q = broker.subscribe()

        async def event_stream():
            try:
                yield f"event: connected\ndata: {json.dumps(engine.get_status())}\n\n"
                while True:
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"event: {msg['type']}\ndata: {json.dumps(msg['data'])}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                broker.unsubscribe(q)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/")
        async def serve_index() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "index.html")

    return app


app = create_app()
