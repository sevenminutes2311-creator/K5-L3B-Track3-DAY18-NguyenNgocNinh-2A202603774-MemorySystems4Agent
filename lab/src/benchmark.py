from __future__ import annotations

import argparse
import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm_match(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations list from disk."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0 / 0.5 / 1.0 after NFC + casefold normalization."""

    if not expected:
        return 0.0
    norm_answer = _norm_match(answer)
    hits = sum(1 for item in expected if item and _norm_match(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Deterministic offline quality heuristic in [0.0, 5.0].

    Formula (max 5.0):
    - Fact coverage (0.0–3.0): 3.0 * recall_points(answer, expected)
    - Coherence / honest abstention (0.0–1.0):
      +0.5 if non-trivial length (>= 8 chars),
      +0.5 if informative answer (not an abstention/unknown placeholder) else +0.2
    - Conciseness & readability (0.0–1.0):
      +0.5 if concise (8 <= len <= 350 chars),
      +0.5 if structured with bullets/separators (`- `, `: `, `; `)
    """

    stripped = (answer or "").strip()
    if not stripped:
        return 0.0

    coverage_pts = 3.0 * recall_points(stripped, expected)

    low = _norm_match(stripped)
    abstention_markers = ("chưa có thông tin", "không biết", "không rõ")
    coherence_pts = 0.5 if len(stripped) >= 8 else 0.2
    if not any(m in low for m in abstention_markers):
        coherence_pts += 0.5
    else:
        coherence_pts += 0.2

    concise_pts = 0.5 if 8 <= len(stripped) <= 350 else 0.2
    if any(sep in stripped for sep in ("- ", ": ", "; ")):
        concise_pts += 0.5

    return round(min(5.0, max(0.0, coverage_pts + coherence_pts + concise_pts)), 2)


def run_agent_benchmark(
    agent_name: str,
    agent: Any,
    conversations: list[dict[str, Any]],
    config: LabConfig,
) -> BenchmarkRow:
    """Evaluate one agent over a suite of conversations using isolated recall threads."""

    users = list(dict.fromkeys(str(conv["user_id"]) for conv in conversations))
    initial_memory_bytes = sum(agent.memory_file_size(uid) for uid in users)

    all_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id") or f"conv-{conv_idx}")
        train_thread_id = f"train-{conv_idx}-{conv_id}"
        all_threads.append(train_thread_id)

        for turn_text in conv.get("turns", []):
            agent.reply(user_id, train_thread_id, str(turn_text))

        for q_idx, q_item in enumerate(conv.get("recall_questions", [])):
            recall_thread_id = f"recall-{conv_idx}-{conv_id}-{q_idx}"
            all_threads.append(recall_thread_id)
            question_text = str(q_item["question"])
            reply_dict = agent.reply(user_id, recall_thread_id, question_text)
            answer_text = str(reply_dict.get("response", ""))

            expected_list = [str(x) for x in q_item.get("expected_contains", [])]
            recall_scores.append(recall_points(answer_text, expected_list))
            quality_scores.append(heuristic_quality(answer_text, expected_list))

    total_agent_tokens = sum(agent.token_usage(tid) for tid in all_threads)
    total_prompt_tokens = sum(agent.prompt_token_usage(tid) for tid in all_threads)
    total_compactions = sum(agent.compaction_count(tid) for tid in all_threads)
    final_memory_bytes = sum(agent.memory_file_size(uid) for uid in users)
    memory_growth = final_memory_bytes - initial_memory_bytes

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored markdown table."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def run_suite(title: str, dataset_path: Path, base_config: LabConfig) -> tuple[str, list[BenchmarkRow]]:
    """Run Baseline and Advanced on one dataset inside a fresh temporary state directory."""

    conversations = load_conversations(dataset_path)
    num_convs = len(conversations)
    num_turns = sum(len(c.get("turns", [])) for c in conversations)
    num_questions = sum(len(c.get("recall_questions", [])) for c in conversations)

    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir), live_mode=False)
        baseline = BaselineAgent(suite_config, force_offline=True)
        advanced = AdvancedAgent(suite_config, force_offline=True)

        baseline_row = run_agent_benchmark("Baseline", baseline, conversations, suite_config)
        advanced_row = run_agent_benchmark("Advanced", advanced, conversations, suite_config)

    rows = [baseline_row, advanced_row]
    header = f"=== {title} ({num_convs} conversations, {num_turns} turns, {num_questions} recall questions) ==="
    return f"{header}\n{format_rows(rows)}", rows


def run_bonus_demos(base_config: LabConfig) -> str:
    """Run deterministic before/after comparisons for Bonus B1 (confidence) and B2 (decay)."""

    lines: list[str] = []
    lines.append("=== Bonus B1: Confidence Threshold Comparison (0.30 vs 0.70) ===")
    b1_turns = [
        "Mình tên là Quốc Bảo. Nghề của mình là data analyst.",
        "Có lẽ sang năm mình ở Vũng Tàu.",
        "Hình như mình thích uống matcha latte.",
    ]
    b1_question = "Nhắc lại giúp mình: tên, nghề nghiệp, nơi ở hiện tại và đồ uống yêu thích."
    b1_rows = []
    for threshold in (0.30, 0.70):
        with tempfile.TemporaryDirectory(prefix="day18_b1_") as tmp_dir:
            cfg = replace(base_config, state_dir=Path(tmp_dir), confidence_threshold=threshold, live_mode=False)
            agent = AdvancedAgent(cfg, force_offline=True)
            for t in b1_turns:
                agent.reply("bao_b1", "train", t)
            ans = agent.reply("bao_b1", "recall_fresh", b1_question)["response"]
            saved_keys = ", ".join(agent.profile_store.read_facts("bao_b1").keys()) or "(none)"
            b1_rows.append([f"{threshold:.2f}", saved_keys, agent.memory_file_size("bao_b1"), ans.replace("\n", " | ")])
    lines.append(
        tabulate(
            b1_rows,
            headers=["Confidence threshold", "Persisted fields", "User.md bytes", "Fresh-thread recall answer"],
            tablefmt="github",
        )
    )

    lines.append("")
    lines.append("=== Bonus B2: Controlled Memory Decay Comparison (TTL=None vs TTL=2 turns) ===")
    b2_turns = [
        "Mình tên là Tuấn Minh. Đồ uống yêu thích là trà đào.",
        "Mình tên là Tuấn Minh.",
        "Hôm nay mình đọc tài liệu thiết kế hệ thống.",
        "Chiều nay mình viết unit test cho dự án.",
    ]
    b2_rows = []
    for ttl in (None, 2):
        with tempfile.TemporaryDirectory(prefix="day18_b2_") as tmp_dir:
            cfg = replace(base_config, state_dir=Path(tmp_dir), live_mode=False)
            agent = AdvancedAgent(cfg, force_offline=True)
            agent.enable_memory_decay(ttl)
            for t in b2_turns:
                agent.reply("minh_b2", "s1", t)
            facts = agent.profile_store.read_facts("minh_b2")
            ans = agent.reply(
                "minh_b2",
                "recall_b2",
                "Nhắc lại tên và đồ uống yêu thích của mình.",
            )["response"]
            b2_rows.append(
                [
                    "Disabled (None)" if ttl is None else f"Enabled (ttl={ttl})",
                    ", ".join(f"{k}={v}" for k, v in facts.items()),
                    agent.memory_file_size("minh_b2"),
                    ans.replace("\n", " | "),
                ]
            )
    lines.append(
        tabulate(
            b2_rows,
            headers=["Decay mode", "Surviving User.md facts", "User.md bytes", "Fresh-thread recall answer"],
            tablefmt="github",
        )
    )
    return "\n".join(lines)


def main() -> None:
    """Run both Standard and Long-Context Stress benchmark suites offline (or `--bonus` demos)."""

    parser = argparse.ArgumentParser(description="Day18 Track3 Memory Benchmark")
    parser.add_argument("--bonus", action="store_true", help="Run Bonus B1 & B2 comparison experiments")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    if args.bonus:
        print(run_bonus_demos(config))
        return

    standard_path = config.data_dir / "conversations.json"
    stress_path = config.data_dir / "advanced_long_context.json"

    standard_output, _ = run_suite("Standard Benchmark", standard_path, config)
    stress_output, _ = run_suite("Long-Context Stress Benchmark", stress_path, config)

    print(standard_output)
    print()
    print(stress_output)


if __name__ == "__main__":
    main()
