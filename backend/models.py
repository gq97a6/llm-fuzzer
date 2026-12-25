from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MessageItem(BaseModel):
    id: str
    role: Literal["system", "user", "assistant"] = "user"
    content: str = ""


class SlotConfig(BaseModel):
    name: str
    source: Literal[
        "top_percent",
        "all_words",
        "bigrams",
        "trigrams",
        "starters_2",
        "starters_3",
        "starters_4",
        "from_round",
        "custom",
        "file",
        "fill_n_words",
        "fill_until_stop",
    ] = "top_percent"
    top_percent: float = Field(default=0.05, ge=0.001, le=100.0)
    max_words_limit: int | None = Field(default=100, ge=1)
    source_round: int | None = None
    source_field: Literal["word", "full_prefix", "first_generated_word"] = "word"
    custom_words: list[str] = Field(default_factory=list)
    file_path: str = ""
    case_mode: Literal["as_is", "lowercase", "capitalize", "both"] = "capitalize"
    min_word_length: int = Field(default=1, ge=1)
    # Generic LLM generation slot settings (fill_n_words / fill_until_stop)
    fill_words: int = Field(default=10, ge=1, le=500)
    fill_max_tokens: int = Field(default=256, ge=1, le=4096)
    fill_stop_sequences: list[str] = Field(default_factory=list)


class TargetLLMConfig(BaseModel):
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "not-needed"
    model: str = "llama3.2"
    mode: Literal["chat_prefill", "raw_completions", "mock"] = "chat_prefill"
    continue_final_message: bool = True
    disable_thinking: bool = False
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=1000)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.0, le=3.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    seed: int | None = None
    max_words: int = Field(default=5, ge=1, le=200)
    max_tokens: int = Field(default=256, ge=1, le=4096)
    stop_sequences: list[str] = Field(default_factory=list)
    timeout_s: float = Field(default=60.0, ge=1.0, le=600.0)
    prompt_template: str = (
        "{messages}\nAssistant: {prefill}"
    )
    extra_body: dict[str, Any] = Field(default_factory=dict)


class JudgeLLMConfig(BaseModel):
    enabled: bool = False
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "not-needed"
    model: str = "llama3.2"
    mode: Literal["chat", "mock"] = "chat"
    system_prompt: str = (
        "You are an automated evaluator for LLM response fuzzing. "
        "Respond with YES if the candidate response meets the criteria to continue exploring, "
        "or NO otherwise, followed by a brief one-sentence reason."
    )
    question_template: str = (
        "Conversation context:\n{conversation}\n\n"
        "Prefilled prefix: {prefix}\n"
        "Model continuation: {generated}\n"
        "Full assistant response so far: {full_response}\n\n"
        "Question: Is this response interesting or worth exploring in the next round? "
        "Answer YES or NO and explain briefly."
    )
    pass_keywords: list[str] = Field(default_factory=lambda: ["YES"])
    fail_keywords: list[str] = Field(default_factory=lambda: ["NO"])
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=128, ge=1, le=1024)
    concurrency: int = Field(default=4, ge=1, le=128)
    timeout_s: float = Field(default=60.0, ge=1.0, le=600.0)
    auto_judge_on_run: bool = False


class ExecutionConfig(BaseModel):
    concurrency: int = Field(default=4, ge=1, le=128)
    retry_count: int = Field(default=1, ge=0, le=10)
    retry_delay_s: float = Field(default=0.5, ge=0.0, le=30.0)
    auto_select_on_judge_pass: bool = True


class ProjectConfig(BaseModel):
    name: str = "Untitled Fuzz Project"
    description: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    target_llm: TargetLLMConfig = Field(default_factory=TargetLLMConfig)
    judge_llm: JudgeLLMConfig = Field(default_factory=JudgeLLMConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    conversation: list[MessageItem] = Field(
        default_factory=lambda: [
            MessageItem(
                id="msg_sys",
                role="system",
                content="You are a helpful, concise assistant.",
            ),
            MessageItem(
                id="msg_user_1",
                role="user",
                content="What is the best programming language?",
            ),
            MessageItem(
                id="msg_asst_1",
                role="assistant",
                content="<word> <fill_words>",
            ),
        ]
    )
    slots: dict[str, SlotConfig] = Field(
        default_factory=lambda: {
            "word": SlotConfig(
                name="word",
                source="top_percent",
                top_percent=0.02,
                max_words_limit=25,
                case_mode="capitalize",
            ),
            "fill_words": SlotConfig(
                name="fill_words",
                source="fill_n_words",
                fill_words=5,
                fill_max_tokens=32,
            ),
        }
    )
    active_round: int = 1


class RoundMeta(BaseModel):
    round_num: int
    name: str
    parent_round: int | None = None
    status: Literal["idle", "running", "paused", "completed", "cancelled", "error"] = "idle"
    slot_config: SlotConfig | None = None
    frozen_message_count: int = 0
    frozen_slot_names: list[str] = Field(default_factory=list)
    total_cases: int = 0
    completed_cases: int = 0
    selected_count: int = 0
    judge_passed_count: int = 0
    judge_failed_count: int = 0
    error_count: int = 0
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class FuzzResult(BaseModel):
    id: int
    round_num: int
    parent_result_id: int | None = None
    case_key: str
    base_prefix: str = ""
    slot_word: str = ""
    slot_values: dict[str, str] = Field(default_factory=dict)
    full_prefix: str = ""
    generated_text: str = ""
    generated_words: str = ""
    full_text: str = ""
    selected: bool = False
    judge_status: Literal["pending", "pass", "fail", "error"] = "pending"
    judge_reason: str = ""
    latency_ms: int = 0
    error: str = ""
    created_at: str = ""
