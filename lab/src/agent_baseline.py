from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    compose_recall_answer,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Baseline Agent (Agent A): within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._scoped_sessions: dict[tuple[str, str], list[dict[str, str]]] = {}

        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()
        else:
            self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and update per-thread token counters."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline_for_user(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _session_facts(self, messages: list[dict[str, str]]) -> dict[str, str]:
        facts: dict[str, str] = {}
        for item in messages:
            if item.get("role") != "user":
                continue
            updates = extract_profile_updates(item.get("content", ""))
            facts.update(updates)
        return facts

    def _reply_offline_for_user(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Isolate messages by (user_id, thread_id) while keeping thread-level token accounting.
        user_history = self._scoped_sessions.setdefault((user_id, thread_id), [])
        in_thread_facts = self._session_facts(user_history)

        session = self.sessions.setdefault(thread_id, SessionState())
        user_entry = {"role": "user", "content": message}
        user_history.append(user_entry)
        session.messages.append(user_entry)

        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in user_history)
        session.prompt_tokens_processed += turn_prompt_tokens

        recall_reply = compose_recall_answer(message, in_thread_facts)
        if recall_reply is not None:
            response_text = recall_reply
        else:
            response_text = "Đã ghi nhận thông tin trong phiên hiện tại."

        assistant_entry = {"role": "assistant", "content": response_text}
        user_history.append(assistant_entry)
        session.messages.append(assistant_entry)
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline reply scoped to a single `thread_id`."""

        return self._reply_offline_for_user("_default", thread_id, message)

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        scoped_id = f"{user_id}::{thread_id}"
        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": scoped_id}},
        )
        all_msgs = result.get("messages", [])
        generated = turn_messages(all_msgs)
        response_text = message_text(generated[-1]) if generated else ""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        reported_input = input_tokens_from_usage(generated)
        turn_prompt = (
            reported_input
            if reported_input is not None
            else sum(estimate_tokens(m["content"]) for m in session.messages)
        )
        session.prompt_tokens_processed += turn_prompt
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        return {
            "response": response_text,
            "prompt_tokens": turn_prompt,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Optional live mode builder using LangGraph/LangChain InMemorySaver."""

        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        return create_agent(
            model=model,
            tools=[],
            checkpointer=InMemorySaver(),
        )
