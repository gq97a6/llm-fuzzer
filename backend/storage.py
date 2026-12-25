from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from .models import FuzzResult, ProjectConfig, RoundMeta, SlotConfig, utc_now_iso


class ProjectStorage:
    """Manages a single project directory containing project.json and state.db."""

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir).resolve()
        self.config_path = self.project_dir / "project.json"
        self.db_path = self.project_dir / "state.db"
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS rounds (
                    round_num INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    parent_round INTEGER,
                    status TEXT NOT NULL DEFAULT 'idle',
                    slot_config_json TEXT,
                    frozen_message_count INTEGER NOT NULL DEFAULT 0,
                    frozen_slot_names_json TEXT NOT NULL DEFAULT '[]',
                    total_cases INTEGER NOT NULL DEFAULT 0,
                    completed_cases INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    round_num INTEGER NOT NULL,
                    parent_result_id INTEGER,
                    case_key TEXT NOT NULL,
                    base_prefix TEXT NOT NULL DEFAULT '',
                    slot_word TEXT NOT NULL DEFAULT '',
                    slot_values_json TEXT NOT NULL DEFAULT '{}',
                    full_prefix TEXT NOT NULL DEFAULT '',
                    generated_text TEXT NOT NULL DEFAULT '',
                    generated_words TEXT NOT NULL DEFAULT '',
                    full_text TEXT NOT NULL DEFAULT '',
                    selected INTEGER NOT NULL DEFAULT 0,
                    judge_status TEXT NOT NULL DEFAULT 'pending',
                    judge_reason TEXT NOT NULL DEFAULT '',
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    UNIQUE(round_num, case_key),
                    FOREIGN KEY(round_num) REFERENCES rounds(round_num) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_results_round ON results(round_num);
                CREATE INDEX IF NOT EXISTS idx_results_round_selected ON results(round_num, selected);
                CREATE INDEX IF NOT EXISTS idx_results_round_judge ON results(round_num, judge_status);
                """
            )
            # Safe migration for existing databases
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(rounds)").fetchall()
            }
            if "frozen_message_count" not in cols:
                conn.execute(
                    "ALTER TABLE rounds ADD COLUMN frozen_message_count INTEGER NOT NULL DEFAULT 0"
                )
            if "frozen_slot_names_json" not in cols:
                conn.execute(
                    "ALTER TABLE rounds ADD COLUMN frozen_slot_names_json TEXT NOT NULL DEFAULT '[]'"
                )

    def load_config(self) -> ProjectConfig:
        if self.config_path.exists():
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            return ProjectConfig.model_validate(data)
        cfg = ProjectConfig(name=self.project_dir.name)
        self.save_config(cfg)
        self.ensure_round_exists(1, name="Round 1", parent_round=None)
        return cfg

    def save_config(self, config: ProjectConfig) -> ProjectConfig:
        config.updated_at = utc_now_iso()
        self.config_path.write_text(
            config.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return config

    def ensure_round_exists(
        self,
        round_num: int,
        name: str | None = None,
        parent_round: int | None = None,
        slot_config: SlotConfig | None = None,
        frozen_message_count: int = 0,
        frozen_slot_names: list[str] | None = None,
    ) -> RoundMeta:
        now = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM rounds WHERE round_num = ?", (round_num,)
            ).fetchone()
            if row is None:
                slot_json = slot_config.model_dump_json() if slot_config else None
                frozen_slots_json = json.dumps(frozen_slot_names or [])
                conn.execute(
                    """
                    INSERT INTO rounds (
                        round_num, name, parent_round, status, slot_config_json,
                        frozen_message_count, frozen_slot_names_json,
                        total_cases, completed_cases, created_at, updated_at
                    )
                    VALUES (?, ?, ?, 'idle', ?, ?, ?, 0, 0, ?, ?)
                    """,
                    (
                        round_num,
                        name or f"Round {round_num}",
                        parent_round,
                        slot_json,
                        frozen_message_count,
                        frozen_slots_json,
                        now,
                        now,
                    ),
                )
        return self.get_round(round_num)

    def update_round(
        self,
        round_num: int,
        *,
        name: str | None = None,
        status: str | None = None,
        slot_config: SlotConfig | None = None,
        total_cases: int | None = None,
        completed_cases: int | None = None,
    ) -> RoundMeta:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [utc_now_iso()]
        if name is not None:
            fields.append("name = ?")
            values.append(name)
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if slot_config is not None:
            fields.append("slot_config_json = ?")
            values.append(slot_config.model_dump_json())
        if total_cases is not None:
            fields.append("total_cases = ?")
            values.append(total_cases)
        if completed_cases is not None:
            fields.append("completed_cases = ?")
            values.append(completed_cases)

        values.append(round_num)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE rounds SET {', '.join(fields)} WHERE round_num = ?",
                values,
            )
        return self.get_round(round_num)

    def delete_round(self, round_num: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM results WHERE round_num = ?", (round_num,))
            conn.execute("DELETE FROM rounds WHERE round_num = ?", (round_num,))

    def clear_round_results(self, round_num: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM results WHERE round_num = ?", (round_num,))
            conn.execute(
                "UPDATE rounds SET status = 'idle', total_cases = 0, completed_cases = 0, updated_at = ? WHERE round_num = ?",
                (utc_now_iso(), round_num),
            )

    def _row_to_round_meta(self, conn: sqlite3.Connection, row: sqlite3.Row) -> RoundMeta:
        rnum = row["round_num"]
        stats = conn.execute(
            """
            SELECT
                COUNT(*) AS cnt,
                SUM(CASE WHEN selected = 1 THEN 1 ELSE 0 END) AS sel_cnt,
                SUM(CASE WHEN judge_status = 'pass' THEN 1 ELSE 0 END) AS jp_cnt,
                SUM(CASE WHEN judge_status = 'fail' THEN 1 ELSE 0 END) AS jf_cnt,
                SUM(CASE WHEN error != '' THEN 1 ELSE 0 END) AS err_cnt
            FROM results WHERE round_num = ?
            """,
            (rnum,),
        ).fetchone()
        slot_cfg = (
            SlotConfig.model_validate_json(row["slot_config_json"])
            if row["slot_config_json"]
            else None
        )
        return RoundMeta(
            round_num=rnum,
            name=row["name"],
            parent_round=row["parent_round"],
            status=row["status"],
            slot_config=slot_cfg,
            frozen_message_count=row["frozen_message_count"] or 0,
            frozen_slot_names=json.loads(row["frozen_slot_names_json"] or "[]"),
            total_cases=row["total_cases"],
            completed_cases=max(row["completed_cases"], stats["cnt"] or 0),
            selected_count=stats["sel_cnt"] or 0,
            judge_passed_count=stats["jp_cnt"] or 0,
            judge_failed_count=stats["jf_cnt"] or 0,
            error_count=stats["err_cnt"] or 0,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_round(self, round_num: int) -> RoundMeta:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM rounds WHERE round_num = ?", (round_num,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Round {round_num} not found")
            return self._row_to_round_meta(conn, row)

    def list_rounds(self) -> list[RoundMeta]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM rounds ORDER BY round_num ASC"
            ).fetchall()
            if not rows:
                self.ensure_round_exists(1, name="Round 1", parent_round=None)
                rows = conn.execute(
                    "SELECT * FROM rounds ORDER BY round_num ASC"
                ).fetchall()
            return [self._row_to_round_meta(conn, r) for r in rows]

    def get_existing_case_keys(self, round_num: int) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT case_key FROM results WHERE round_num = ?", (round_num,)
            ).fetchall()
            return {r["case_key"] for r in rows}

    def upsert_result(
        self,
        *,
        round_num: int,
        parent_result_id: int | None,
        case_key: str,
        base_prefix: str,
        slot_word: str,
        slot_values: dict[str, str],
        full_prefix: str,
        generated_text: str,
        generated_words: str,
        full_text: str,
        selected: bool = False,
        judge_status: str = "pending",
        judge_reason: str = "",
        latency_ms: int = 0,
        error: str = "",
    ) -> FuzzResult:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO results (
                    round_num, parent_result_id, case_key, base_prefix, slot_word,
                    slot_values_json, full_prefix, generated_text, generated_words,
                    full_text, selected, judge_status, judge_reason, latency_ms, error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(round_num, case_key) DO UPDATE SET
                    generated_text = excluded.generated_text,
                    generated_words = excluded.generated_words,
                    full_text = excluded.full_text,
                    judge_status = excluded.judge_status,
                    judge_reason = excluded.judge_reason,
                    latency_ms = excluded.latency_ms,
                    error = excluded.error,
                    selected = CASE WHEN excluded.selected = 1 THEN 1 ELSE results.selected END
                """,
                (
                    round_num,
                    parent_result_id,
                    case_key,
                    base_prefix,
                    slot_word,
                    json.dumps(slot_values),
                    full_prefix,
                    generated_text,
                    generated_words,
                    full_text,
                    1 if selected else 0,
                    judge_status,
                    judge_reason,
                    latency_ms,
                    error,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM results WHERE round_num = ? AND case_key = ?",
                (round_num, case_key),
            ).fetchone()
            return self._row_to_result(row)

    def _row_to_result(self, row: sqlite3.Row) -> FuzzResult:
        return FuzzResult(
            id=row["id"],
            round_num=row["round_num"],
            parent_result_id=row["parent_result_id"],
            case_key=row["case_key"],
            base_prefix=row["base_prefix"],
            slot_word=row["slot_word"],
            slot_values=json.loads(row["slot_values_json"] or "{}"),
            full_prefix=row["full_prefix"],
            generated_text=row["generated_text"],
            generated_words=row["generated_words"],
            full_text=row["full_text"],
            selected=bool(row["selected"]),
            judge_status=row["judge_status"],
            judge_reason=row["judge_reason"],
            latency_ms=row["latency_ms"],
            error=row["error"],
            created_at=row["created_at"],
        )

    def query_results(
        self,
        round_num: int,
        *,
        search: str = "",
        selected_only: bool = False,
        judge_filter: str = "all",
        parent_prefix: str = "",
        sort_by: str = "id",
        sort_dir: str = "asc",
        offset: int = 0,
        limit: int = 200,
    ) -> tuple[list[FuzzResult], int]:
        where = ["round_num = ?"]
        params: list[Any] = [round_num]

        if selected_only:
            where.append("selected = 1")
        if judge_filter in ("pending", "pass", "fail", "error"):
            where.append("judge_status = ?")
            params.append(judge_filter)
        if parent_prefix:
            where.append("base_prefix = ?")
            params.append(parent_prefix)
        if search:
            like = f"%{search}%"
            where.append(
                "(slot_word LIKE ? OR full_prefix LIKE ? OR generated_words LIKE ? OR judge_reason LIKE ?)"
            )
            params.extend([like, like, like, like])

        allowed_sort = {
            "id": "id",
            "slot_word": "slot_word",
            "full_prefix": "full_prefix",
            "latency_ms": "latency_ms",
            "judge_status": "judge_status",
            "selected": "selected",
        }
        col = allowed_sort.get(sort_by, "id")
        direction = "DESC" if sort_dir.lower() == "desc" else "ASC"

        where_sql = " AND ".join(where)
        with self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM results WHERE {where_sql}", params
            ).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM results WHERE {where_sql} ORDER BY {col} {direction} LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            return [self._row_to_result(r) for r in rows], total

    def get_selected_results(self, round_num: int) -> list[FuzzResult]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM results WHERE round_num = ? AND selected = 1 ORDER BY id ASC",
                (round_num,),
            ).fetchall()
            return [self._row_to_result(r) for r in rows]

    def get_selected_words_for_round(self, round_num: int, field: str = "word") -> list[str]:
        selected = self.get_selected_results(round_num)
        out: list[str] = []
        seen: set[str] = set()
        for r in selected:
            if field == "full_prefix":
                val = r.full_prefix.strip()
            elif field == "first_generated_word":
                parts = r.generated_words.strip().split()
                val = parts[0] if parts else ""
            else:
                val = r.slot_word.strip()
            if val and val not in seen:
                seen.add(val)
                out.append(val)
        return out

    def set_results_selected(self, result_ids: list[int], selected: bool) -> int:
        if not result_ids:
            return 0
        placeholders = ",".join("?" for _ in result_ids)
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE results SET selected = ? WHERE id IN ({placeholders})",
                [1 if selected else 0, *result_ids],
            )
            return cur.rowcount

    def bulk_select_round(
        self,
        round_num: int,
        action: str,
        *,
        search: str = "",
        judge_filter: str = "all",
    ) -> int:
        where = ["round_num = ?"]
        params: list[Any] = [round_num]
        if judge_filter in ("pending", "pass", "fail", "error"):
            where.append("judge_status = ?")
            params.append(judge_filter)
        if search:
            like = f"%{search}%"
            where.append(
                "(slot_word LIKE ? OR full_prefix LIKE ? OR generated_words LIKE ? OR judge_reason LIKE ?)"
            )
            params.extend([like, like, like, like])
        where_sql = " AND ".join(where)

        with self._connect() as conn:
            if action == "select_all":
                cur = conn.execute(f"UPDATE results SET selected = 1 WHERE {where_sql}", params)
            elif action == "deselect_all":
                cur = conn.execute(f"UPDATE results SET selected = 0 WHERE {where_sql}", params)
            elif action == "select_judge_pass":
                cur = conn.execute(
                    f"UPDATE results SET selected = CASE WHEN judge_status = 'pass' THEN 1 ELSE 0 END WHERE {where_sql}",
                    params,
                )
            elif action == "invert":
                cur = conn.execute(
                    f"UPDATE results SET selected = CASE WHEN selected = 1 THEN 0 ELSE 1 END WHERE {where_sql}",
                    params,
                )
            else:
                return 0
            return cur.rowcount

    def update_judge_result(
        self,
        result_id: int,
        judge_status: str,
        judge_reason: str,
        auto_select: bool = False,
    ) -> FuzzResult | None:
        with self._connect() as conn:
            if auto_select:
                sel = 1 if judge_status == "pass" else 0
                conn.execute(
                    "UPDATE results SET judge_status = ?, judge_reason = ?, selected = ? WHERE id = ?",
                    (judge_status, judge_reason, sel, result_id),
                )
            else:
                conn.execute(
                    "UPDATE results SET judge_status = ?, judge_reason = ? WHERE id = ?",
                    (judge_status, judge_reason, result_id),
                )
            row = conn.execute("SELECT * FROM results WHERE id = ?", (result_id,)).fetchone()
            return self._row_to_result(row) if row else None

    def get_tree_data(self) -> dict[str, Any]:
        """Build a hierarchical response map across all rounds for visualization."""
        rounds = self.list_rounds()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, round_num, parent_result_id, base_prefix, slot_word, full_prefix, generated_words, selected, judge_status FROM results ORDER BY round_num ASC, id ASC"
            ).fetchall()

        nodes_by_id: dict[int, dict[str, Any]] = {}
        roots: list[dict[str, Any]] = []
        for r in rows:
            node = {
                "id": r["id"],
                "round_num": r["round_num"],
                "parent_result_id": r["parent_result_id"],
                "slot_word": r["slot_word"],
                "full_prefix": r["full_prefix"],
                "generated_words": r["generated_words"],
                "selected": bool(r["selected"]),
                "judge_status": r["judge_status"],
                "children": [],
            }
            nodes_by_id[r["id"]] = node

        for node in nodes_by_id.values():
            pid = node["parent_result_id"]
            if pid and pid in nodes_by_id:
                nodes_by_id[pid]["children"].append(node)
            else:
                roots.append(node)

        return {
            "rounds": [r.model_dump() for r in rounds],
            "roots": roots,
            "total_nodes": len(nodes_by_id),
        }

    def export_round_json(self, round_num: int) -> dict[str, Any]:
        meta = self.get_round(round_num)
        results, _ = self.query_results(round_num, limit=1_000_000)
        return {
            "round": meta.model_dump(),
            "results": [r.model_dump() for r in results],
        }


    def copy_to(self, destination_dir: str | Path) -> "ProjectStorage":
        """Copy this project's config and SQLite database cleanly into destination_dir."""
        dest = Path(destination_dir).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        # Checkpoint WAL before copying SQLite file
        with self._connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        if self.config_path.exists():
            shutil.copy2(self.config_path, dest / "project.json")
        if self.db_path.exists():
            shutil.copy2(self.db_path, dest / "state.db")
        new_storage = ProjectStorage(dest)
        cfg = new_storage.load_config()
        cfg.name = dest.name
        new_storage.save_config(cfg)
        return new_storage


def create_temp_storage() -> ProjectStorage:
    tmp_dir = Path(tempfile.mkdtemp(prefix="llm-fuzzer-unsaved-"))
    storage = ProjectStorage(tmp_dir)
    cfg = storage.load_config()
    cfg.name = "Unsaved Project"
    storage.save_config(cfg)
    storage.ensure_round_exists(1, name="Round 1", parent_round=None)
    return storage
