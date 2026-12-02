from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    PROFILE_FIELDS,
    UserProfileStore,
    _parse_summary_sections,
    compose_recall_answer,
    estimate_tokens,
    extract_confident_facts,
    extract_profile_updates,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Advanced Agent (Agent B) combining within-session, persistent `User.md`, and compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_scopes: dict[str, set[str]] = {}

        # Optional deterministic memory decay tracking (Bonus B2, off by default in core runs).
        self._decay_ttl_turns: int | None = None
        self._user_turn_step: dict[str, int] = {}
        self._fact_stats: dict[str, dict[str, tuple[int, int]]] = {}

        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()
        else:
            self.langchain_agent = None

    def enable_memory_decay(self, ttl_turns: int | None) -> None:
        """Enable deterministic turn-and-frequency based decay for unreinforced facts (Bonus B2)."""

        if ttl_turns is not None and ttl_turns <= 0:
            raise ValueError("ttl_turns must be a positive integer or None.")
        self._decay_ttl_turns = ttl_turns

    def _scoped_thread(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._thread_scopes.setdefault(thread_id, set()).add(scoped)
        return scoped

    def _apply_decay_if_enabled(self, user_id: str, updates: dict[str, str]) -> None:
        if self._decay_ttl_turns is None:
            return
        step = self._user_turn_step.get(user_id, 0) + 1
        self._user_turn_step[user_id] = step
        stats = self._fact_stats.setdefault(user_id, {})

        existing = self.profile_store.read_facts(user_id)
        for key in existing:
            if key not in updates:
                stats.setdefault(key, (step, 1))

        for key in updates:
            _, prev_count = stats.get(key, (step, 0))
            stats[key] = (step, prev_count + 1)

        # Core identity fields (`name`) require higher idle threshold; ephemeral/other fields decay faster
        # unless reinforced multiple times (`ttl_turns * mention_count`).
        current_facts = self.profile_store.read_facts(user_id)
        expired_keys: list[str] = []
        for key in list(current_facts.keys()):
            if key in updates:
                continue
            last_seen, count = stats.get(key, (step, 1))
            effective_ttl = self._decay_ttl_turns * max(1, count)
            if step - last_seen > effective_ttl:
                expired_keys.append(key)

        if expired_keys:
            remaining = {k: v for k, v in current_facts.items() if k not in expired_keys}
            for k in expired_keys:
                stats.pop(k, None)
            if remaining:
                lines = ["# Hồ sơ người dùng", ""]
                for k, v in remaining.items():
                    label = PROFILE_FIELDS.get(k, k)
                    lines.append(f"- {label} ({k}): {v}")
                self.profile_store.write_text(user_id, "\n".join(lines) + "\n")
            else:
                self.profile_store.write_text(user_id, "")

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between deterministic offline mode and optional live mode."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scopes = self._thread_scopes.get(thread_id)
        if not scopes:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(s) for s in scopes)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced offline pipeline across all three memory layers."""

        updates = (
            extract_profile_updates(message)
            if self.config.confidence_threshold == 0.7
            else extract_confident_facts(message, min_confidence=self.config.confidence_threshold)
        )
        if updates:
            self.profile_store.upsert_facts(user_id, updates)
        self._apply_decay_if_enabled(user_id, updates)

        scoped_thread = self._scoped_thread(user_id, thread_id)
        self.compact_memory.append(scoped_thread, "user", message)

        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens

        response_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(scoped_thread, "assistant", response_text)

        turn_agent_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_agent_tokens

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate total context tokens carried into one turn (`User.md` + summary + recent)."""

        scoped_thread = self._scoped_thread(user_id, thread_id)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped_thread)
        summary_text = str(ctx.get("summary") or "")
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        return (
            estimate_tokens(profile_text)
            + estimate_tokens(summary_text)
            + sum(estimate_tokens(m.get("content", "")) for m in recent_messages)
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Generate a deterministic response combining `User.md`, thread summary, and recent turns."""

        scoped_thread = self._scoped_thread(user_id, thread_id)
        ctx = self.compact_memory.context(scoped_thread)
        summary_facts, _ = _parse_summary_sections(str(ctx.get("summary") or ""))

        recent_facts: dict[str, str] = {}
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]
        for msg in recent_messages[:-1]:
            if msg.get("role") == "user":
                recent_facts.update(
                    extract_confident_facts(msg.get("content", ""), min_confidence=self.config.confidence_threshold)
                )

        persisted_facts = self.profile_store.read_facts(user_id)
        combined_facts: dict[str, str] = {**summary_facts, **recent_facts, **persisted_facts}

        recall_reply = compose_recall_answer(message, combined_facts)
        if recall_reply is not None:
            return recall_reply
        return "Đã ghi nhận và cập nhật ngữ cảnh hội thoại."

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_confident_facts(message, min_confidence=self.config.confidence_threshold)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        scoped_thread = self._scoped_thread(user_id, thread_id)
        self.compact_memory.append(scoped_thread, "user", message)
        estimated_prompt = self._estimate_prompt_context_tokens(user_id, thread_id)

        ctx = self.compact_memory.context(scoped_thread)
        profile_text = self.profile_store.read_text(user_id)
        summary_text = str(ctx.get("summary") or "")
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        system_parts = ["Bạn là trợ lý AI ghi nhớ thông tin người dùng chính xác, ưu tiên thông tin đính chính mới nhất."]
        if profile_text.strip():
            system_parts.append(f"Hồ sơ bền vững (User.md):\n{profile_text.strip()}")
        if summary_text.strip():
            system_parts.append(f"Tóm tắt hội thoại trước đó:\n{summary_text.strip()}")

        lc_messages = [{"role": "system", "content": "\n\n".join(system_parts)}, *recent_messages]
        result = self.langchain_agent.invoke(
            {"messages": lc_messages},
            config={"configurable": {"thread_id": scoped_thread, "user_id": user_id}},
        )
        generated = turn_messages(result.get("messages", []))
        response_text = message_text(generated[-1]) if generated else ""

        reported_input = input_tokens_from_usage(generated)
        turn_prompt_tokens = reported_input if reported_input is not None else estimated_prompt
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens

        self.compact_memory.append(scoped_thread, "assistant", response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )
        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Optional live mode builder with `User.md` tools."""

        from langchain.agents import create_agent
        from langchain_core.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver

        store = self.profile_store

        @tool
        def read_user_profile(user_id: str) -> str:
            """Read the persistent User.md profile for a user."""

            return store.read_text(user_id)

        @tool
        def update_user_profile(user_id: str, key: str, value: str) -> str:
            """Update a structured field in User.md for a user."""

            store.upsert_facts(user_id, {key: value})
            return store.read_text(user_id)

        model = build_chat_model(self.config.model)
        return create_agent(
            model=model,
            tools=[read_user_profile, update_user_profile],
            checkpointer=InMemorySaver(),
        )
