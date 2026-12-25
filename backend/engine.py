from __future__ import annotations

import asyncio
import itertools
import json
from dataclasses import dataclass
from typing import Any

from .llm_client import LocalLLMClient
from .models import FuzzResult, ProjectConfig, RoundMeta, SlotConfig
from .storage import ProjectStorage
from .wordlists import (
    SLOT_PATTERN,
    build_round1_combinations,
    extract_assistant_prefill,
    extract_slots_from_messages,
    infer_default_slot_config,
    is_generation_slot,
    render_messages_with_slots,
    resolve_slot_words,
)


@dataclass
class PlannedCase:
    case_key: str
    parent_result_id: int | None
    base_prefix: str
    slot_word: str
    slot_values: dict[str, str]
    rendered_messages: list[dict[str, str]]
    full_prefix: str


def _merge_adjacent_assistant_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Merge consecutive assistant messages (with a single space) so appended assistant turns continue seamlessly."""
    merged: list[dict[str, str]] = []
    for m in messages:
        if (
            merged
            and merged[-1]["role"] == "assistant"
            and m["role"] == "assistant"
        ):
            prev = merged[-1]["content"]
            curr = m["content"]
            if prev and curr and not prev[-1].isspace() and not curr[0].isspace():
                merged[-1] = {"role": "assistant", "content": f"{prev} {curr}"}
            else:
                merged[-1] = {"role": "assistant", "content": f"{prev}{curr}"}
        else:
            merged.append(dict(m))
    return merged


class EventBroker:
    """Simple pub/sub broker for Server-Sent Events (SSE) to connected GUI clients."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=500)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        payload = {"type": event_type, "data": data}
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in list(self._subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)


class FuzzEngine:
    """Coordinates concurrent LLM fuzzing, judging, pause/resume/cancel, and multi-round automation."""

    def __init__(self, llm_client: LocalLLMClient, broker: EventBroker) -> None:
        self.llm = llm_client
        self.broker = broker
        self.storage: ProjectStorage | None = None
        self._active_task: asyncio.Task[Any] | None = None
        self._running = False
        self._active_kind: str | None = None  # 'fuzz' | 'judge' | 'auto'
        self._active_round: int | None = None
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self._stop_requested = False

    def attach_project(self, storage: ProjectStorage) -> None:
        if self.is_running():
            self.stop()
        self.storage = storage

    def is_running(self) -> bool:
        return self._running

    def get_status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "paused": self._running and not self._pause_event.is_set(),
            "kind": self._active_kind if self._running else None,
            "round_num": self._active_round if self._running else None,
            "project_dir": str(self.storage.project_dir) if self.storage else None,
        }

    def pause(self) -> None:
        if not self._running:
            return
        self._pause_event.clear()
        self.broker.publish("engine_status", self.get_status())

    def resume(self) -> None:
        if not self._running:
            return
        self._pause_event.set()
        self.broker.publish("engine_status", self.get_status())

    def stop(self) -> None:
        self._stop_requested = True
        self._pause_event.set()
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
        self._running = False
        self._active_kind = None
        self._active_round = None
        self.broker.publish("engine_status", self.get_status())

    def _require_storage(self) -> ProjectStorage:
        if self.storage is None:
            raise RuntimeError("No project loaded")
        return self.storage

    def _default_round_slot(self, config: ProjectConfig) -> SlotConfig:
        slot_names = extract_slots_from_messages(config.conversation)
        for name in reversed(slot_names):
            cfg = config.slots.get(name) or infer_default_slot_config(name)
            if not is_generation_slot(cfg):
                return cfg.model_copy(deep=True)
        for cfg in config.slots.values():
            if not is_generation_slot(cfg):
                return cfg.model_copy(deep=True)
        return SlotConfig(name="word", source="top_percent", top_percent=0.02, max_words_limit=25)

    def _clean_prefix(self, text: str) -> str:
        """Remove any unresolved <slot> placeholders from a display prefix."""
        return " ".join(SLOT_PATTERN.sub("", text or "").split()).strip()

    async def _run_case_generation(
        self,
        config: ProjectConfig,
        case: PlannedCase,
    ) -> tuple[str, str, int, dict[str, str], str, list[dict[str, str]]]:
        """
        Execute all remaining dynamic generation slots (fill_n_words / fill_until_stop)
        left-to-right across the conversation. For each fill slot, ONLY the conversation
        up to that slot is sent to the LLM (everything after it is ignored/discarded).

        Returns (raw_gen, last_output, total_latency_ms, updated_slot_values, final_full_text, final_messages).
        """
        messages = _merge_adjacent_assistant_messages(case.rendered_messages)
        slot_values = dict(case.slot_values)
        total_latency = 0
        last_raw = ""
        last_formatted = ""
        ran_any_gen_slot = False

        for msg_idx in range(len(messages)):
            while True:
                content = messages[msg_idx]["content"]
                gen_match = None
                gen_slot_cfg: SlotConfig | None = None
                for m in SLOT_PATTERN.finditer(content):
                    sname = m.group(1)
                    scfg = config.slots.get(sname) or infer_default_slot_config(sname)
                    if is_generation_slot(scfg):
                        gen_match = m
                        gen_slot_cfg = scfg
                        break
                if gen_match is None or gen_slot_cfg is None:
                    break

                before = content[: gen_match.start()]
                after = content[gen_match.end() :]
                sname = gen_match.group(1)

                # Build prefix messages strictly up to this exact slot (discard everything after)
                prefix_msgs = [dict(m) for m in messages[:msg_idx]]
                prefix_msgs.append({"role": messages[msg_idx]["role"], "content": before})

                if gen_slot_cfg.source == "fill_until_stop":
                    # Map word safety limit to tokens (~1.8 tok/word + buffer)
                    tok_cap = max(gen_slot_cfg.fill_max_tokens, int(gen_slot_cfg.fill_words * 1.8) + 16)
                    raw, formatted, lat = await self.llm.generate_continuation(
                        config.target_llm,
                        prefix_msgs,
                        max_tokens_override=tok_cap,
                        stop_sequences_override=gen_slot_cfg.fill_stop_sequences,
                        until_stop=True,
                    )
                else:
                    # Tight token budget for N words (~1.8 tok/word + small buffer) so model doesn't over-generate
                    tok_cap = max(8, int(gen_slot_cfg.fill_words * 1.8) + 6)
                    raw, formatted, lat = await self.llm.generate_continuation(
                        config.target_llm,
                        prefix_msgs,
                        max_words_override=gen_slot_cfg.fill_words,
                        max_tokens_override=tok_cap,
                        until_stop=False,
                    )

                total_latency += lat
                last_raw = raw
                last_formatted = formatted
                slot_values[sname] = formatted
                ran_any_gen_slot = True

                needs_space = (
                    bool(before)
                    and not before[-1].isspace()
                    and bool(formatted)
                    and not formatted[0].isspace()
                )
                messages[msg_idx]["content"] = f"{before}{' ' if needs_space else ''}{formatted}{after}"

        if not ran_any_gen_slot:
            # Fallback if user built a conversation with no fill slots at all
            raw, formatted, lat = await self.llm.generate_continuation(
                config.target_llm, messages
            )
            total_latency += lat
            last_raw = raw
            last_formatted = formatted
            final_prefix = extract_assistant_prefill(messages)
            full_text = f"{final_prefix} {formatted}".strip() if final_prefix else formatted
        else:
            full_text = extract_assistant_prefill(messages) or last_formatted

        return last_raw, last_formatted, total_latency, slot_values, full_text, messages

    def plan_round_cases(self, round_num: int) -> list[PlannedCase]:
        storage = self._require_storage()
        config = storage.load_config()
        meta = storage.ensure_round_exists(round_num)

        if round_num == 1 or meta.parent_round is None:
            slot_names, combos = build_round1_combinations(
                config.conversation,
                config.slots,
                round_words_loader=storage.get_selected_words_for_round,
            )
            cases: list[PlannedCase] = []
            for combo in combos:
                rendered = render_messages_with_slots(config.conversation, combo)
                raw_prefill = extract_assistant_prefill(rendered)
                clean_prefill = self._clean_prefix(raw_prefill)
                slot_word = " / ".join(combo[n] for n in slot_names) if slot_names else clean_prefill
                case_key = json.dumps(combo, sort_keys=True) if combo else "__base__"
                cases.append(
                    PlannedCase(
                        case_key=case_key,
                        parent_result_id=None,
                        base_prefix="",
                        slot_word=slot_word,
                        slot_values=combo,
                        rendered_messages=rendered,
                        full_prefix=clean_prefill,
                    )
                )
            return cases

        # Subsequent round (N > 1): branch from selected results in parent_round
        parent_results = storage.get_selected_results(meta.parent_round)
        if not parent_results:
            return []

        frozen_set = set(meta.frozen_slot_names or [])
        all_slots = extract_slots_from_messages(config.conversation)
        new_combo_slots: list[str] = []
        new_gen_slots: list[str] = []
        for sname in all_slots:
            if sname in frozen_set:
                continue
            scfg = config.slots.get(sname) or infer_default_slot_config(sname)
            if is_generation_slot(scfg):
                new_gen_slots.append(sname)
            else:
                new_combo_slots.append(sname)

        has_new_messages = len(config.conversation) > meta.frozen_message_count

        # Iterative schema mode: user appended new messages or new slots after frozen messages
        if has_new_messages or new_combo_slots or new_gen_slots:
            if new_combo_slots:
                resolved_lists = [
                    resolve_slot_words(
                        config.slots.get(n) or infer_default_slot_config(n),
                        round_words_loader=storage.get_selected_words_for_round,
                    )
                    for n in new_combo_slots
                ]
                if any(len(lst) == 0 for lst in resolved_lists):
                    return []
                new_combos = [
                    dict(zip(new_combo_slots, prod))
                    for prod in itertools.product(*resolved_lists)
                ]
            else:
                new_combos = [{}]

            cases = []
            for parent in parent_results:
                for combo in new_combos:
                    merged_vals = dict(parent.slot_values)
                    merged_vals.update(combo)
                    rendered = render_messages_with_slots(config.conversation, merged_vals)
                    clean_prefill = self._clean_prefix(extract_assistant_prefill(rendered))
                    new_word_label = (
                        " / ".join(combo[n] for n in new_combo_slots)
                        if new_combo_slots
                        else parent.slot_word
                    )
                    combo_key = json.dumps(combo, sort_keys=True) if combo else "__cont__"
                    case_key = f"p{parent.id}::{combo_key}"
                    cases.append(
                        PlannedCase(
                            case_key=case_key,
                            parent_result_id=parent.id,
                            base_prefix=parent.full_prefix.strip(),
                            slot_word=new_word_label,
                            slot_values=merged_vals,
                            rendered_messages=rendered,
                            full_prefix=clean_prefill,
                        )
                    )
            return cases

        # Legacy fallback when no new messages/slots were added in Round N: extend last assistant prefix with round's slot_config
        slot_cfg = meta.slot_config or self._default_round_slot(config)
        candidate_words = resolve_slot_words(
            slot_cfg, round_words_loader=storage.get_selected_words_for_round
        )
        base_msgs = [{"role": m.role, "content": m.content} for m in config.conversation]
        has_trailing_assistant = bool(base_msgs and base_msgs[-1]["role"] == "assistant")

        cases = []
        for parent in parent_results:
            for word in candidate_words:
                base_pref = parent.full_prefix.strip()
                new_prefix = f"{base_pref} {word}".strip() if base_pref else word
                rendered = render_messages_with_slots(config.conversation, parent.slot_values)
                if has_trailing_assistant:
                    rendered[-1]["content"] = new_prefix
                else:
                    rendered.append({"role": "assistant", "content": new_prefix})

                case_key = f"p{parent.id}::{word}"
                slot_values = dict(parent.slot_values)
                slot_values[f"round_{round_num}"] = word
                cases.append(
                    PlannedCase(
                        case_key=case_key,
                        parent_result_id=parent.id,
                        base_prefix=base_pref,
                        slot_word=word,
                        slot_values=slot_values,
                        rendered_messages=rendered,
                        full_prefix=new_prefix,
                    )
                )
        return cases

    def create_next_round(
        self,
        from_round: int,
        slot_config: SlotConfig | None = None,
        name: str | None = None,
    ) -> RoundMeta:
        storage = self._require_storage()
        config = storage.load_config()
        selected = storage.get_selected_results(from_round)
        if not selected:
            raise ValueError(
                f"No responses are selected in Round {from_round}. Select at least one row first."
            )
        existing = storage.list_rounds()
        next_num = max(r.round_num for r in existing) + 1
        frozen_msg_count = len(config.conversation)
        frozen_slots = extract_slots_from_messages(config.conversation)

        if slot_config is None:
            slot_config = self._default_round_slot(config)
            if slot_config.case_mode == "capitalize":
                slot_config.case_mode = "lowercase"

        meta = storage.ensure_round_exists(
            next_num,
            name=name or f"Round {next_num}",
            parent_round=from_round,
            slot_config=slot_config,
            frozen_message_count=frozen_msg_count,
            frozen_slot_names=frozen_slots,
        )
        config.active_round = next_num
        storage.save_config(config)
        self.broker.publish("round_created", meta.model_dump())
        return meta

    def start_round(
        self,
        round_num: int,
        *,
        auto_judge: bool | None = None,
        auto_advance_rounds: int = 0,
    ) -> dict[str, Any]:
        if self.is_running():
            raise RuntimeError("A task is already running. Pause or stop it first.")
        storage = self._require_storage()
        storage.ensure_round_exists(round_num)
        self._stop_requested = False
        self._pause_event.set()
        self._running = True
        self._active_kind = "auto" if auto_advance_rounds > 0 else "fuzz"
        self._active_round = round_num

        self._active_task = asyncio.create_task(
            self._run_round_pipeline(
                round_num,
                auto_judge=auto_judge,
                auto_advance_rounds=auto_advance_rounds,
            )
        )
        return self.get_status()

    def start_judge_round(self, round_num: int, only_pending: bool = True) -> dict[str, Any]:
        if self.is_running():
            raise RuntimeError("A task is already running. Pause or stop it first.")
        storage = self._require_storage()
        config = storage.load_config()
        if not config.judge_llm.enabled:
            raise RuntimeError("Judge LLM is disabled in Configuration.")
        storage.ensure_round_exists(round_num)
        self._stop_requested = False
        self._pause_event.set()
        self._running = True
        self._active_kind = "judge"
        self._active_round = round_num

        self._active_task = asyncio.create_task(
            self._run_judge_task(round_num, only_pending=only_pending)
        )
        return self.get_status()

    async def _run_round_pipeline(
        self,
        start_round_num: int,
        *,
        auto_judge: bool | None,
        auto_advance_rounds: int,
    ) -> None:
        current_round = start_round_num
        remaining_advances = auto_advance_rounds

        try:
            while True:
                self._active_round = current_round
                await self._execute_single_round(current_round, auto_judge=auto_judge)
                if self._stop_requested or remaining_advances <= 0:
                    break

                storage = self._require_storage()
                selected = storage.get_selected_results(current_round)
                if not selected:
                    break

                next_meta = self.create_next_round(current_round)
                current_round = next_meta.round_num
                remaining_advances -= 1
        except asyncio.CancelledError:
            if self.storage and self._active_round:
                self.storage.update_round(self._active_round, status="cancelled")
        finally:
            self._running = False
            self._active_kind = None
            self._active_round = None
            self.broker.publish("engine_status", self.get_status())

    async def _execute_single_round(
        self, round_num: int, *, auto_judge: bool | None
    ) -> None:
        storage = self._require_storage()
        config = storage.load_config()
        all_cases = self.plan_round_cases(round_num)
        existing_keys = storage.get_existing_case_keys(round_num)
        pending_cases = [c for c in all_cases if c.case_key not in existing_keys]

        total = len(all_cases)
        completed_already = total - len(pending_cases)

        storage.update_round(
            round_num,
            status="running",
            total_cases=total,
            completed_cases=completed_already,
        )
        self.broker.publish(
            "round_started",
            {
                "round_num": round_num,
                "total": total,
                "already_completed": completed_already,
                "pending": len(pending_cases),
            },
        )
        self.broker.publish("engine_status", self.get_status())

        if not pending_cases:
            storage.update_round(round_num, status="completed", completed_cases=total)
            self.broker.publish("round_finished", storage.get_round(round_num).model_dump())
            return

        do_judge = (
            (auto_judge and config.judge_llm.enabled)
            if auto_judge is not None
            else (config.judge_llm.enabled and config.judge_llm.auto_judge_on_run)
        )
        sem = asyncio.Semaphore(max(1, config.execution.concurrency))
        judge_sem = asyncio.Semaphore(max(1, config.judge_llm.concurrency))
        completed_counter = completed_already
        lock = asyncio.Lock()

        async def process_case(case: PlannedCase) -> None:
            nonlocal completed_counter
            if self._stop_requested:
                return
            await self._pause_event.wait()
            if self._stop_requested:
                return

            raw_gen = ""
            gen_words = ""
            latency_ms = 0
            error_msg = ""
            filled_slot_values = dict(case.slot_values)
            full_text = ""
            final_messages: list[dict[str, str]] = []

            async with sem:
                if self._stop_requested:
                    return
                attempts = config.execution.retry_count + 1
                for attempt in range(attempts):
                    try:
                        (
                            raw_gen,
                            gen_words,
                            latency_ms,
                            filled_slot_values,
                            full_text,
                            final_messages,
                        ) = await self._run_case_generation(config, case)
                        error_msg = ""
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        error_msg = str(exc)
                        if attempt < attempts - 1:
                            await asyncio.sleep(config.execution.retry_delay_s)

            if not full_text:
                full_text = f"{case.full_prefix} {gen_words}".strip() if case.full_prefix else gen_words
            judge_status = "pending"
            judge_reason = ""
            auto_selected = False

            if do_judge and not error_msg and not self._stop_requested:
                rendered_convo_text = "\n".join(
                    f"{m['role'].capitalize()}: {m['content']}" for m in final_messages
                )
                async with judge_sem:
                    try:
                        judge_status, judge_reason = await self.llm.evaluate_judge(
                            config.judge_llm,
                            conversation=rendered_convo_text,
                            prefix=case.full_prefix,
                            word=case.slot_word,
                            generated=gen_words,
                            full_response=full_text,
                        )
                        if judge_status == "pass" and config.execution.auto_select_on_judge_pass:
                            auto_selected = True
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        judge_status = "error"
                        judge_reason = str(exc)

            saved = storage.upsert_result(
                round_num=round_num,
                parent_result_id=case.parent_result_id,
                case_key=case.case_key,
                base_prefix=case.base_prefix,
                slot_word=case.slot_word,
                slot_values=filled_slot_values,
                full_prefix=case.full_prefix,
                generated_text=raw_gen,
                generated_words=gen_words,
                full_text=full_text,
                selected=auto_selected,
                judge_status=judge_status,
                judge_reason=judge_reason,
                latency_ms=latency_ms,
                error=error_msg,
            )

            async with lock:
                completed_counter += 1
                curr = completed_counter

            self.broker.publish(
                "result_added",
                {
                    "round_num": round_num,
                    "completed": curr,
                    "total": total,
                    "result": saved.model_dump(),
                },
            )

        tasks = [asyncio.create_task(process_case(c)) for c in pending_cases]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for t in tasks:
                t.cancel()
            raise

        final_status = "cancelled" if self._stop_requested else "completed"
        meta = storage.update_round(
            round_num, status=final_status, completed_cases=completed_counter
        )
        self.broker.publish("round_finished", meta.model_dump())

    async def _run_judge_task(self, round_num: int, only_pending: bool = True) -> None:
        storage = self._require_storage()
        config = storage.load_config()
        judge_filter = "pending" if only_pending else "all"
        results, _ = storage.query_results(
            round_num, judge_filter=judge_filter, limit=1_000_000
        )
        sem = asyncio.Semaphore(max(1, config.judge_llm.concurrency))
        done = 0
        lock = asyncio.Lock()

        self.broker.publish(
            "judge_started", {"round_num": round_num, "total": len(results)}
        )
        self.broker.publish("engine_status", self.get_status())

        async def judge_one(res: FuzzResult) -> None:
            nonlocal done
            if self._stop_requested:
                return
            await self._pause_event.wait()
            if self._stop_requested:
                return

            rendered_msgs = render_messages_with_slots(config.conversation, res.slot_values)
            convo_text = "\n".join(
                f"{m['role'].capitalize()}: {m['content']}" for m in rendered_msgs
            )

            async with sem:
                try:
                    status, reason = await self.llm.evaluate_judge(
                        config.judge_llm,
                        conversation=convo_text,
                        prefix=res.full_prefix,
                        word=res.slot_word,
                        generated=res.generated_words,
                        full_response=res.full_text,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    status, reason = "error", str(exc)

            updated = storage.update_judge_result(
                res.id,
                status,
                reason,
                auto_select=config.execution.auto_select_on_judge_pass,
            )
            async with lock:
                done += 1
                curr = done
            if updated:
                self.broker.publish(
                    "result_judged",
                    {
                        "round_num": round_num,
                        "completed": curr,
                        "total": len(results),
                        "result": updated.model_dump(),
                    },
                )

        tasks = [asyncio.create_task(judge_one(r)) for r in results]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for t in tasks:
                t.cancel()
        finally:
            self._running = False
            self._active_kind = None
            self._active_round = None
            self.broker.publish("judge_finished", storage.get_round(round_num).model_dump())
            self.broker.publish("engine_status", self.get_status())
