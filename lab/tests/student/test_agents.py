from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path) -> LabConfig:
    """Build an isolated offline config pointing `state_dir` into `tmp_path`."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=90,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` CRUD, single-occurrence replacement, user isolation, and path safety."""

    cfg = make_config(tmp_path)
    store = UserProfileStore(cfg.state_dir / "profiles")

    assert store.read_text("ninh_01") == ""
    assert store.file_size("ninh_01") == 0

    written_path = store.write_text("ninh_01", "- Nơi ở: Quảng Ninh (gần biển Quảng Ninh)\n")
    store.write_text("khanh_02", "- Nơi ở: Đà Lạt\n")

    assert written_path == store.path_for("ninh_01")
    assert written_path.exists()
    assert store.read_text("ninh_01") == "- Nơi ở: Quảng Ninh (gần biển Quảng Ninh)\n"

    # edit_text replaces only the first occurrence and returns True; missing target returns False.
    assert store.edit_text("ninh_01", "Quảng Ninh", "Hải Phòng") is True
    assert store.read_text("ninh_01") == "- Nơi ở: Hải Phòng (gần biển Quảng Ninh)\n"
    assert store.edit_text("ninh_01", "chuỗi không tồn tại", "x") is False

    # Other user's file remains untouched, and unsafe traversal is rejected.
    assert store.read_text("khanh_02") == "- Nơi ở: Đà Lạt\n"
    with pytest.raises(ValueError):
        store.path_for("../../outside_escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, keep exact recent messages, and preserve early facts."""

    manager = CompactMemoryManager(threshold_tokens=75, keep_messages=2)
    manager.append("thread_alpha", "user", "Mình tên là Bảo Trâm. Mình làm data scientist.")
    for idx in range(6):
        manager.append(
            "thread_alpha",
            "user",
            f"Ghi chú thảo luận kiến trúc hệ thống phân tán và độ trễ mạng lượt {idx}. " * 4,
        )
    manager.append("thread_alpha", "user", "Tin nhắn gần nhất 1")
    manager.append("thread_alpha", "assistant", "Tin nhắn gần nhất 2")

    ctx = manager.context("thread_alpha")
    assert manager.compaction_count("thread_alpha") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread_alpha")
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất 1"},
        {"role": "assistant", "content": "Tin nhắn gần nhất 2"},
    ]
    summary_norm = _norm(str(ctx["summary"]))
    assert summary_norm.strip() != ""
    assert "bảo trâm" in summary_norm and "data scientist" in summary_norm

    # Separate thread has independent state and zero compactions.
    assert manager.compaction_count("thread_beta") == 0
    assert manager.context("thread_beta")["messages"] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new instances/threads while Baseline only remembers in-thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    intro = "Mình tên là Hoàng Nam. Mình đang sống ở Cần Thơ và làm data engineer."
    baseline.reply("nam_user", "session_1", intro)
    advanced.reply("nam_user", "session_1", intro)

    # Within the same thread, Baseline can still recall.
    same_thread_base = _norm(baseline.reply("nam_user", "session_1", "Mình tên gì và ở đâu?")["response"])
    assert "hoàng nam" in same_thread_base and "cần thơ" in same_thread_base

    # Across a fresh thread and a newly instantiated AdvancedAgent, Baseline forgets while Advanced recalls.
    fresh_base = _norm(baseline.reply("nam_user", "session_2", "Mình tên gì và ở đâu?")["response"])
    assert "hoàng nam" not in fresh_base and "cần thơ" not in fresh_base
    assert baseline.memory_file_size("nam_user") == 0

    reloaded_advanced = AdvancedAgent(cfg, force_offline=True)
    fresh_adv = _norm(
        reloaded_advanced.reply("nam_user", "session_2", "Mình tên gì, ở đâu và làm nghề gì?")["response"]
    )
    assert "hoàng nam" in fresh_adv
    assert "cần thơ" in fresh_adv
    assert "data engineer" in fresh_adv
    assert reloaded_advanced.memory_file_size("nam_user") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Verify Advanced processes fewer cumulative prompt tokens than Baseline on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for turn in range(28):
        long_msg = (
            f"Phân tích chi tiết thông lượng hàng đợi và chiến lược tối ưu bộ nhớ đệm ở bước {turn}. " * 5
        )
        baseline.reply("perf_user", "stress_thread", long_msg)
        advanced.reply("perf_user", "stress_thread", long_msg)

    base_prompt = baseline.prompt_token_usage("stress_thread")
    adv_prompt = advanced.prompt_token_usage("stress_thread")
    assert advanced.compaction_count("stress_thread") >= 5
    assert 0 < adv_prompt < base_prompt
    assert estimate_tokens("kiểm tra") > 0


# ---------------------------------------------------------------------------
# Out-of-dataset verification cases & Bonus (B1: Confidence, B2: Memory Decay)
# ---------------------------------------------------------------------------


def test_out_of_dataset_correction_and_noise_filtering(tmp_path: Path) -> None:
    """Verify out-of-dataset location/profession correction and rejection of jokes/business trips."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("linh_09", "t1", "Mình tên là Mỹ Linh. Mình đang sống ở Quy Nhơn và làm QA engineer.")
    agent.reply("linh_09", "t1", "Mình không còn ở Quy Nhơn, giờ mình chuyển sang sống ở Đà Lạt.")
    agent.reply("linh_09", "t1", "Mình không còn làm QA engineer nữa, giờ chuyển sang security engineer.")
    agent.reply("linh_09", "t1", "Sài Gòn chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("linh_09", "t1", "Designer chỉ là câu đùa, nghề của mình vẫn là security engineer.")
    agent.reply("linh_09", "t2", "Mình có sống ở Quy Nhơn không?")

    ans = _norm(agent.reply("linh_09", "t3", "Hiện tại mình tên gì, đang ở đâu và làm nghề gì?")["response"])
    assert "mỹ linh" in ans and "đà lạt" in ans and "security engineer" in ans
    assert "quy nhơn" not in ans
    assert "qa engineer" not in ans
    assert "sài gòn" not in ans
    assert "designer" not in ans


def test_bonus_b1_confidence_threshold_filters_hedged_statements(tmp_path: Path) -> None:
    """Bonus B1: compare strict vs permissive `confidence_threshold` on hedged vs confident facts."""

    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    permissive_cfg = replace(make_config(tmp_path / "permissive"), confidence_threshold=0.3)

    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    permissive_agent = AdvancedAgent(permissive_cfg, force_offline=True)

    confident_msg = "Mình tên là Quốc Bảo."
    hedged_msg = "Có lẽ mình đang sống ở Vũng Tàu."

    for ag in (strict_agent, permissive_agent):
        ag.reply("bao", "learn", confident_msg)
        ag.reply("bao", "learn", hedged_msg)

    strict_ans = _norm(strict_agent.reply("bao", "ask", "Mình tên gì và đang ở đâu?")["response"])
    permissive_ans = _norm(permissive_agent.reply("bao", "ask", "Mình tên gì và đang ở đâu?")["response"])

    # High-confidence name is saved in both; hedged location (conf=0.45) is blocked at 0.7 but kept at 0.3.
    assert "quốc bảo" in strict_ans and "vũng tàu" not in strict_ans
    assert "quốc bảo" in permissive_ans and "vũng tàu" in permissive_ans


def test_bonus_b2_controlled_memory_decay_by_turn_and_frequency(tmp_path: Path) -> None:
    """Bonus B2: verify unreinforced facts decay after TTL while reinforced facts survive."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.enable_memory_decay(ttl_turns=2)

    # Step 1: mention both name and favorite_drink once.
    agent.reply("minh", "s1", "Mình tên là Tuấn Minh. Đồ uống yêu thích là trà đào.")
    # Step 2: reinforce name a second time (effective_ttl becomes 2 * 2 = 4 turns), drink stays at count=1 (ttl=2).
    agent.reply("minh", "s1", "Mình tên là Tuấn Minh.")
    # Steps 3 & 4: neutral turns -> drink (last_seen=1, step=4, idle=3 > 2) expires; name (last_seen=2, idle=2 <= 4) survives!
    agent.reply("minh", "s1", "Hôm nay trời đẹp.")
    agent.reply("minh", "s1", "Mình đang đọc tài liệu kỹ thuật.")

    facts_after = agent.profile_store.read_facts("minh")
    assert facts_after.get("name") == "Tuấn Minh"
    assert "favorite_drink" not in facts_after
