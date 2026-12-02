from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_EXTENDED_LABELS = {
    **PROFILE_FIELDS,
    "notes": "Ghi chú cá nhân",
}

_SINGLE_VALUE_FIELDS = {"name", "location", "profession", "favorite_drink", "favorite_food", "pet"}
_ADDITIVE_FIELDS = {"response_style", "interests", "notes"}

_INTERROGATIVE_PATTERNS = (
    r"\?$",
    r"\bphải không\b",
    r"\bđúng không\b",
    r"\bcó\s+.*\s+không\b",
    r"\bcòn\s+.*\s+không\b",
    r"\bnhắc\s+lại\s+(?:giúp|xem|tên|style|nơi|nghề|đồ|món)\b",
    r"\bnhắc\s+ngắn\s+gọn\b",
    r"\btóm\s+tắt\s+ngắn\s+về\s+(?:mình|tôi)\b",
    r"\bmô\s+tả\s+ngắn\s+gọn\s+(?:mình|tôi)\b",
    r"\bđâu\s+mới\s+là\b",
    r"\blà\s+(?:gì|ai)\b",
    r"\btên\s+gì\b",
    r"\blàm\s+nghề\s+gì\b",
    r"\bnuôi\s+con\s+gì\b",
    r"\bở\s+đâu\b",
    r"\bnhư\s+thế\s+nào\b",
    r"\bsẽ\s+(?:còn\s+)?hỏi\s+(?:tiếp|lại)\b",
    r"\bcó\s+thể\s+hỏi\s+lại\b",
    r"\bquay\s+lại\s+hỏi\b",
)

_HEDGED_MARKERS = (
    "có lẽ",
    "hình như",
    "chưa chắc",
    "đang phân vân",
    "biết đâu",
    "chưa quyết định",
)

_JOKE_OR_HYPOTHETICAL_MARKERS = (
    "câu đùa",
    "chỉ đùa",
    "nói đùa",
    "đùa thôi",
    "đùa với",
    "hay là chuyển sang",
    "nếu sau này mình có nhắc lại",
    "như ví dụ cũ",
    "nếu ai đó nhắc",
    "đừng lấy nó làm",
    "đừng nói",
    "thông tin cũ",
    "rất giống case",
)

_LOCATION_NOISE_MARKERS = (
    "nơi đi họp",
    "ra họp",
    "đi họp",
    "họp hai ngày",
    "công tác",
    "du lịch",
    "ghé thăm",
    "chỉ là nơi",
    "không sống ở",
    "không còn ở",
    "không ở đó",
    "chứ không phải nơi ở",
    "lúc đầu mình nói",
    "quán cà phê",
    "đi biển",
    "đi bộ",
    "chụp ảnh",
)

_DRINK_PREFIXES = ("cà phê", "trà ", "trà sữa", "matcha", "nước ép", "sinh tố", "cacao", "sữa ")
_FOOD_PREFIXES = ("mì ", "phở", "bún ", "cơm ", "bánh ", "lẩu", "gỏi", "cháo")

_PROFILE_LINE_RE = re.compile(r"^-\s+[^(\n]+\(([a-z_]+)\):\s*(.+?)\s*$")


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from stripped character length."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _clean_phrase(value: str) -> str:
    cleaned = normalize_text(value)
    cleaned = re.sub(r"^[\s,:;\-–—]+|[\s,:;\-–—.!?]+$", "", cleaned)
    cleaned = re.sub(r"\s+(?:nhé|nha|ạ|đấy|đó|nữa nhé|như cũ|khi có thể)$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip(" \"'“”")


def _is_question_or_meta_prompt(sentence: str) -> bool:
    lowered = sentence.casefold()
    if any(re.search(pattern, lowered) for pattern in _INTERROGATIVE_PATTERNS):
        return True
    if lowered.startswith(("nếu biết thì thử", "bạn thử nhớ lại xem", "bạn có biết ")):
        return True
    return False


def _merge_csv_items(existing: str, incoming: str, max_items: int = 8) -> str:
    raw_parts = []
    for chunk in (existing, incoming):
        if not chunk:
            continue
        for part in re.split(r"\s*(?:,|;|/|\bvà\b)\s*", chunk):
            cleaned = _clean_phrase(part)
            if cleaned:
                raw_parts.append(cleaned)
    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_parts:
        key = item.casefold()
        # If a newer/more specific item subsumes an older shorter one or vice versa, avoid exact duplicates.
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    if len(deduped) > max_items:
        half = max(1, max_items // 2)
        deduped = [*deduped[:half], *deduped[-(max_items - half) :]]
    return ", ".join(deduped)


def _merge_style(existing: str, incoming: str) -> str:
    incoming_clean = _clean_phrase(incoming)
    if not incoming_clean:
        return existing
    if not existing:
        return incoming_clean
    if incoming_clean.casefold() in existing.casefold():
        return existing
    if existing.casefold() in incoming_clean.casefold():
        return incoming_clean
    merged = _merge_csv_items(existing, incoming_clean, max_items=6)
    return merged[:220].rstrip(", ")


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` files."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(f"Invalid empty user_id: {user_id!r}")
        raw = user_id.strip()
        if (
            raw in {".", ".."}
            or ".." in raw
            or any(sep in raw for sep in ("/", "\\", "\x00"))
            or re.match(r"^[A-Za-z]:", raw)
        ):
            raise ValueError(f"Unsafe user_id path traversal rejected: {user_id!r}")

        safe_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
        if not safe_slug:
            safe_slug = "user"
        # Disambiguate uppercase or special-character IDs on case-insensitive filesystems (Windows NTFS)
        # while keeping simple lowercase IDs (`dungct`, `user_a`) mapped directly to `<user_id>/User.md`.
        if safe_slug != raw or raw != raw.lower():
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            folder_name = f"{safe_slug.lower()}_{digest}"
        else:
            folder_name = safe_slug

        root_resolved = self.root_dir.resolve()
        target = (self.root_dir / folder_name / "User.md").resolve()
        if not target.is_relative_to(root_resolved):
            raise ValueError(f"Resolved profile path escapes root_dir: {user_id!r}")
        return self.root_dir / folder_name / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def read_facts(self, user_id: str) -> dict[str, str]:
        text = self.read_text(user_id)
        facts: dict[str, str] = {}
        prose_lines: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            match = _PROFILE_LINE_RE.match(stripped)
            if match:
                key, value = match.group(1), match.group(2).strip()
                if value:
                    facts[key] = value
            else:
                prose_lines.append(stripped)
        if prose_lines:
            fallback_facts = extract_profile_updates("\n".join(prose_lines))
            for k, v in fallback_facts.items():
                facts.setdefault(k, v)
        return facts

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        if not updates:
            return self.path_for(user_id)

        current_text = self.read_text(user_id)
        existing_facts = self.read_facts(user_id)
        custom_lines: list[str] = []
        for line in current_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped == "# Hồ sơ người dùng":
                continue
            if not _PROFILE_LINE_RE.match(stripped):
                custom_lines.append(line)

        merged_facts = dict(existing_facts)
        for key, raw_val in updates.items():
            val = _clean_phrase(raw_val)
            if not val:
                continue
            if key in _SINGLE_VALUE_FIELDS:
                if key in existing_facts and existing_facts[key] != val:
                    label = _EXTENDED_LABELS.get(key, key)
                    old_line = f"- {label} ({key}): {existing_facts[key]}"
                    new_line = f"- {label} ({key}): {val}"
                    if old_line in current_text:
                        self.edit_text(user_id, old_line, new_line)
                        current_text = self.read_text(user_id)
                merged_facts[key] = val
            elif key == "response_style":
                merged_facts[key] = _merge_style(existing_facts.get(key, ""), val)
            elif key in _ADDITIVE_FIELDS:
                merged_facts[key] = _merge_csv_items(existing_facts.get(key, ""), val)
            else:
                merged_facts[key] = val

        ordered_keys = [k for k in _EXTENDED_LABELS if k in merged_facts] + [
            k for k in merged_facts if k not in _EXTENDED_LABELS
        ]
        lines = ["# Hồ sơ người dùng", ""]
        for key in ordered_keys:
            label = _EXTENDED_LABELS.get(key, key)
            lines.append(f"- {label} ({key}): {merged_facts[key]}")
        if custom_lines:
            lines.append("")
            lines.extend(custom_lines)
        return self.write_text(user_id, "\n".join(lines) + "\n")


def _extract_location_from_sentence(sentence: str) -> str | None:
    lowered = sentence.casefold()
    if any(m in lowered for m in ("nếu sau này", "ví dụ cũ", "đừng lấy", "nếu ai đó nhắc")):
        return None

    # 1. Explicit "cập nhật / đổi / chuyển từ X sang Y"
    transition = re.search(
        r"(?:nơi ở|chỗ ở)[^.!?\n]*?(?:cập nhật|đổi|chuyển)\s+từ\s+[^,.;!?\n]+?\s+sang\s+([^,.;!?\n]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if transition:
        locs = find_known_locations(transition.group(1))
        if locs:
            return locs[0][0]
        candidate = _clean_phrase(transition.group(1))
        if candidate:
            return candidate

    # Split sentence into clauses so negated/noise clauses are discarded independently.
    clauses = re.split(
        r"\s*(?:,|;|—|\bnhưng\b|\bcòn\b|\bchứ\b|\bdù\s+trước\s+đó\b)\s*",
        sentence,
        flags=re.IGNORECASE,
    )
    residence_re = re.compile(
        r"(?i:(?:nơi ở hiện tại(?:\s+là)?|chuyển\s+(?:sang\s+)?(?:sống\s+)?ở|đang\s+sống\s+ở|sống\s+ở|"
        r"đang\s+làm\s+việc\s+ở|(?:mình|tôi|hiện|giờ|vẫn)\s+(?:vẫn\s+)?(?:đang\s+)?ở))\s+"
        r"([A-ZÀ-ỸĐ][\wÀ-ỹĐđ.\-]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ.\-]*){0,3})",
        flags=re.UNICODE,
    )
    chosen: str | None = None
    for clause in clauses:
        cl_norm = normalize_text(clause)
        cl_low = cl_norm.casefold()
        if not cl_norm:
            continue
        if any(marker in cl_low for marker in _LOCATION_NOISE_MARKERS):
            continue
        if any(marker in cl_low for marker in _JOKE_OR_HYPOTHETICAL_MARKERS):
            continue
        if re.search(r"\b(?:không|chẳng|chưa)\s+(?:còn\s+)?(?:sống\s+)?ở\b", cl_low):
            continue

        # Check residence pattern inside this clean clause
        has_residence_cue = bool(
            re.search(
                r"\b(?:nơi ở hiện tại|chuyển sang sống ở|chuyển sang ở|đang sống ở|sống ở|"
                r"đang làm việc ở|giờ mình đang ở|giờ mình ở|hiện đang ở|hiện ở|mình đang ở|"
                r"mình vẫn ở|mình ở|tôi đang ở|tôi sống ở|tôi ở)\b",
                cl_low,
            )
        )
        if not has_residence_cue:
            continue

        locs = find_known_locations(cl_norm)
        if locs:
            chosen = locs[-1][0]
            continue

        match = residence_re.search(cl_norm)
        if match:
            raw_loc = re.split(
                r"\s+(?:và|để|vài|trong|mỗi|chưa|nhé|nha)\b",
                match.group(1),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            cleaned = _clean_phrase(raw_loc)
            if cleaned and cleaned.casefold() not in {"đó", "đây", "đâu", "nhà"}:
                chosen = cleaned
    return chosen


def _extract_profession_from_sentence(sentence: str) -> str | None:
    lowered = sentence.casefold()
    if any(m in lowered for m in ("rất giống case", "đừng nói", "nếu ai đó nhắc")):
        return None

    # Explicit correction: "không còn làm X, giờ chuyển sang (làm) Y"
    corr = re.search(
        r"không\s+còn\s+(?:làm|là)\s+[^,.;!?\n]+?[,;\s]+(?:giờ|hiện|nay|bây giờ)\s*"
        r"(?:mình\s+)?(?:chuyển\s+sang(?:\s+làm)?|làm|là)\s+([^,.;!?\n]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if corr:
        val = _clean_phrase(corr.group(1))
        if val:
            return val

    clauses = re.split(
        r"\s*(?:,|;|—|\bnhưng\b|\bchứ\b)\s*",
        sentence,
        flags=re.IGNORECASE,
    )
    prof_patterns = (
        re.compile(
            r"(?:nghề nghiệp(?:\s+hiện tại)?|nghề(?:\s+của\s+(?:mình|tôi))?|công việc\s+hiện tại)"
            r"(?:\s+thì)?\s+(?:vẫn\s+)?là\s+([A-Za-zÀ-ỹĐđ0-9\-\s/]+)",
            flags=re.IGNORECASE,
        ),
        re.compile(
            r"(?:(?:mình|tôi|hiện|giờ)\s+(?:vẫn\s+)?(?:đang\s+)?làm|\bvà\s+(?:đang\s+)?làm)\s+"
            r"(?!việc\b|sạch\b|đúng\b|sai\b|thử\b|bài\b|benchmark\b|gì\b|thế\b|sao\b|vậy\b)"
            r"([A-Za-zÀ-ỹĐđ0-9\-\s/]+?)(?:\s+cho\s+|\s+tại\s+|\s+ở\s+|[.!?]+$|$)",
            flags=re.IGNORECASE,
        ),
        re.compile(
            r"\bnghề\s+(?!nghiệp\b|của\b|hiện\b|mới\b|cũ\b|gì\b)([A-Za-zÀ-ỹĐđ0-9\-\s/]+)$",
            flags=re.IGNORECASE,
        ),
    )
    chosen: str | None = None
    for clause in clauses:
        cl_norm = normalize_text(clause)
        cl_low = cl_norm.casefold()
        if not cl_norm:
            continue
        if any(marker in cl_low for marker in _JOKE_OR_HYPOTHETICAL_MARKERS):
            continue
        if re.search(r"\b(?:không|chẳng|chưa)\s+(?:còn\s+)?(?:làm|là)\b", cl_low):
            continue
        for pat in prof_patterns:
            m = pat.search(cl_norm)
            if m:
                raw_prof = re.split(
                    r"\s+(?:cho\b|tại\b|ở\b|không đổi\b|nhé\b|nha\b|nữa\b)",
                    m.group(1),
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0]
                cleaned = _clean_phrase(raw_prof)
                if cleaned and len(cleaned) <= 60 and cleaned.casefold() not in {"gì", "ai", "đó"}:
                    chosen = cleaned
                    break
    return chosen


def _extract_name_from_sentence(sentence: str) -> str | None:
    patterns = (
        re.compile(
            r"(?i:(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?)([A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*){0,3})",
            flags=re.UNICODE,
        ),
        re.compile(
            r"(?i:tên\s+(?:của\s+)?(?:mình|tôi)\s+là\s+)([A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*){0,3})",
            flags=re.UNICODE,
        ),
        re.compile(
            r"(?i:nhắc lại[^:]*:\s*|thứ nhất,\s*)(?i:tên\s+)([A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ]*){0,3})(?=[,.;!?\n]|$)",
            flags=re.UNICODE,
        ),
    )
    for pat in patterns:
        m = pat.search(sentence)
        if m:
            raw_name = re.split(
                r"\s+(?:hiện\b|đang\b|ở\b|và\b|nhé\b|nha\b|ạ\b)",
                m.group(1),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            cleaned = _clean_phrase(raw_name)
            if cleaned and cleaned.casefold() not in {"gì", "ai", "là"}:
                return cleaned
    return None


def _extract_drink_food_pet(sentence: str, updates: dict[str, str]) -> None:
    # Favorite drink
    drink_m = re.search(
        r"đồ uống yêu thích(?:\s+của\s+(?:mình|tôi))?\s+là\s+([^,.;!?\n]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if not drink_m:
        drink_m = re.search(
            r"(?:mình|tôi)\s+(?:vẫn\s+)?(?:hay\s+|thường\s+|thích\s+)?uống\s+([^,.;!?\n]+?)"
            r"(?:\s+như cũ|\s+nhưng|\s+mỗi ngày|\s+buổi|[.!?]+$|$)",
            sentence,
            flags=re.IGNORECASE,
        )
    if drink_m:
        drink = _clean_phrase(drink_m.group(1))
        if drink and "gì" not in drink.casefold() and len(drink) <= 50:
            updates["favorite_drink"] = drink

    # Favorite food
    food_m = re.search(
        r"(?:món ăn yêu thích|món yêu thích|món ruột)(?:\s+của\s+(?:mình|tôi))?\s+là\s+([^,.;!?\n]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if not food_m:
        food_m = re.search(
            r"(?:mình|tôi)\s+ăn\s+([^,.;!?\n]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột",
            sentence,
            flags=re.IGNORECASE,
        )
    if not food_m:
        food_m = re.search(
            r"(?:mình|tôi)\s+thích\s+ăn\s+([^,.;!?\n]+)",
            sentence,
            flags=re.IGNORECASE,
        )
    if food_m:
        food = _clean_phrase(food_m.group(1))
        if food and "gì" not in food.casefold() and len(food) <= 50:
            updates["favorite_food"] = food

    # Pet
    pet_m = re.search(
        r"(?:mình|tôi)\s+nuôi\s+(?:một\s+)?(?:bé\s+|chú\s+|con\s+|em\s+)?([^,.;!?\n]+)",
        sentence,
        flags=re.IGNORECASE,
    )
    if not pet_m:
        pet_m = re.search(
            r"thú cưng(?:\s+của\s+(?:mình|tôi))?\s+là\s+([^,.;!?\n]+)",
            sentence,
            flags=re.IGNORECASE,
        )
    if pet_m:
        pet = _clean_phrase(pet_m.group(1))
        if pet and "gì" not in pet.casefold() and len(pet) <= 60:
            updates["pet"] = pet


def _extract_style_and_interests(sentence: str, updates: dict[str, str]) -> None:
    # Response style
    style_patterns = (
        r"(?:mình|tôi)\s+(?:vẫn\s+)?muốn\s+(?:bạn\s+)?trả lời\s+([^.;!?\n]+)",
        r"(?:hãy|vui lòng)\s+trả lời\s+([^.;!?\n]+)",
        r"(?:mình|tôi)\s+(?:vẫn\s+)?muốn\s+(?:style\s+trả lời|câu\s+trả lời(?:\s+theo\s+dạng)?)\s+([^.;!?\n]+)",
        r"style\s+trả lời(?:\s+cũng\s+vẫn\s+giữ\s+nguyên)?\s*:\s*([^.;!?\n]+)",
        r"cách\s+giải thích\s+(ngắn gọn[^.;!?\n]+)",
    )
    for pat in style_patterns:
        m = re.search(pat, sentence, flags=re.IGNORECASE)
        if m:
            candidate = _clean_phrase(m.group(1))
            low = candidate.casefold()
            if (
                candidate
                and low not in {"mình thích", "của mình"}
                and not any(q in low for q in ("như thế nào", "là gì", "hỏi lại"))
                and len(candidate) <= 180
            ):
                updates["response_style"] = _merge_style(updates.get("response_style", ""), candidate)

    # Interests
    interest_patterns = (
        r"(?:dài hạn:\s*)?(?:mình|tôi)\s+(?:vẫn\s+)?(?:rất\s+)?thích\s+"
        r"(?!uống\b|ăn\b|hơn\s+là\b|bạn\s+trả lời|câu\s+trả lời|style|kiểu\s+trả lời|tin\s+này|kiểu\s+khái quát|"
        r"markdown|cách\s+giải thích|so sánh\s+giữa|các\s+câu\s+trả lời)([^.;!?\n]+)",
        r"(?:mình|tôi)\s+(?:đang\s+)?quan tâm(?:\s+nhiều)?\s+(?:đến|tới)\s+([^.;!?\n]+)",
        r"(?:mình|tôi)\s+đang\s+(?:học\s+thêm\s+về|ôn\s+lại)\s+([^.;!?\n]+)",
    )
    for pat in interest_patterns:
        m = re.search(pat, sentence, flags=re.IGNORECASE)
        if m:
            raw_list = m.group(1)
            kept_items: list[str] = []
            for part in re.split(r"\s*(?:,|;|\bvà\b)\s*", raw_list):
                item = _clean_phrase(part)
                low = item.casefold()
                if not item or len(item) > 55:
                    continue
                if low.startswith(("cách giải thích", "cách trình bày", "trả lời")):
                    if "ngắn gọn" in low or "bullet" in low:
                        updates["response_style"] = _merge_style(updates.get("response_style", ""), item)
                    continue
                if low.startswith(_DRINK_PREFIXES):
                    updates.setdefault("favorite_drink", item)
                    continue
                if low.startswith(_FOOD_PREFIXES):
                    updates.setdefault("favorite_food", item)
                    continue
                kept_items.append(item)
            if kept_items:
                updates["interests"] = _merge_csv_items(updates.get("interests", ""), ", ".join(kept_items))


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Extract stable profile facts together with heuristic confidence scores in [0.0, 1.0]."""

    results: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message or ""):
        if not sentence or _is_question_or_meta_prompt(sentence):
            continue

        lowered = sentence.casefold()
        is_hedged = any(marker in lowered for marker in _HEDGED_MARKERS)
        base_conf = 0.45 if is_hedged else 0.92

        per_sentence: dict[str, str] = {}
        name = _extract_name_from_sentence(sentence)
        if name:
            per_sentence["name"] = name

        location = _extract_location_from_sentence(sentence)
        if location:
            per_sentence["location"] = location

        profession = _extract_profession_from_sentence(sentence)
        if profession:
            per_sentence["profession"] = profession

        if not any(m in lowered for m in _JOKE_OR_HYPOTHETICAL_MARKERS):
            _extract_drink_food_pet(sentence, per_sentence)
            _extract_style_and_interests(sentence, per_sentence)

        for key, value in per_sentence.items():
            if key in _ADDITIVE_FIELDS and key in results:
                prev_val, prev_conf = results[key]
                merged_val = (
                    _merge_style(prev_val, value)
                    if key == "response_style"
                    else _merge_csv_items(prev_val, value)
                )
                results[key] = (merged_val, max(prev_conf, base_conf))
            else:
                results[key] = (value, base_conf)

    return results


def extract_confident_facts(message: str, min_confidence: float = 0.7) -> dict[str, str]:
    """Filter extracted profile facts by a minimum confidence threshold."""

    scored = extract_profile_updates_with_confidence(message)
    return {key: val for key, (val, conf) in scored.items() if conf >= min_confidence}


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts."""

    return extract_confident_facts(message, min_confidence=0.7)


def _parse_summary_sections(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    snippets: list[str] = []
    if not summary:
        return facts, snippets
    for raw_line in summary.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fact_match = _PROFILE_LINE_RE.match(line)
        if fact_match:
            facts[fact_match.group(1)] = fact_match.group(2).strip()
        elif line.startswith("* "):
            snippets.append(line[2:].strip())
    return facts, snippets


def _build_compact_summary(
    older_messages: list[dict[str, str]],
    previous_summary: str = "",
    max_items: int = 6,
) -> str:
    preserved_facts, prev_snippets = _parse_summary_sections(previous_summary)
    if previous_summary and not preserved_facts and not prev_snippets:
        cleaned_prev = normalize_text(previous_summary)
        if cleaned_prev:
            prev_snippets.append(cleaned_prev[:120])

    new_snippets: list[str] = []
    for msg in older_messages:
        role = (msg.get("role") or "user").strip()
        content = normalize_text(msg.get("content") or "")
        if not content:
            continue
        if role == "user":
            updates = extract_profile_updates(content)
            for key, val in updates.items():
                if key in _SINGLE_VALUE_FIELDS:
                    preserved_facts[key] = val
                elif key == "response_style":
                    preserved_facts[key] = _merge_style(preserved_facts.get(key, ""), val)
                else:
                    preserved_facts[key] = _merge_csv_items(preserved_facts.get(key, ""), val)
        prefix = "U" if role == "user" else "A"
        clipped = content if len(content) <= 90 else content[:87].rstrip() + "..."
        new_snippets.append(f"[{prefix}] {clipped}")

    combined_snippets: list[str] = []
    seen_snippets: set[str] = set()
    for item in [*prev_snippets, *new_snippets]:
        key = item.casefold()
        if key in seen_snippets:
            continue
        seen_snippets.add(key)
        combined_snippets.append(item)

    if max_items > 0 and len(combined_snippets) > max_items:
        if max_items == 1:
            combined_snippets = [combined_snippets[-1]]
        else:
            # Keep earliest context anchor plus the most recent compacted highlights.
            combined_snippets = [combined_snippets[0], *combined_snippets[-(max_items - 1) :]]
    elif max_items <= 0:
        combined_snippets = []

    lines: list[str] = []
    if preserved_facts:
        lines.append("# Tóm tắt fact trong phiên")
        for key, val in preserved_facts.items():
            label = _EXTENDED_LABELS.get(key, key)
            lines.append(f"- {label} ({key}): {val}")
    if combined_snippets:
        lines.append("# Tóm tắt lượt cũ")
        for item in combined_snippets:
            lines.append(f"* {item}")
    return "\n".join(lines).strip()


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact, fact-preserving summary of older messages."""

    if not messages:
        return ""
    return _build_compact_summary(messages, previous_summary="", max_items=max_items)


@dataclass
class CompactMemoryManager:
    """Compact memory manager that keeps recent messages and summarizes older turns."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _thread_tokens(self, entry: dict[str, object]) -> int:
        summary = str(entry.get("summary") or "")
        messages: list[dict[str, str]] = entry.get("messages", [])  # type: ignore[assignment]
        return estimate_tokens(summary) + sum(estimate_tokens(m.get("content", "")) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        entry = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = entry["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        keep = max(0, int(self.keep_messages))
        if len(messages) > keep and self._thread_tokens(entry) > self.threshold_tokens:
            if keep > 0:
                older = messages[:-keep]
                recent = messages[-keep:]
            else:
                older = list(messages)
                recent = []
            if older:
                prev_summary = str(entry.get("summary") or "")
                entry["summary"] = _build_compact_summary(older, previous_summary=prev_summary)
                entry["messages"] = recent
                entry["compactions"] = int(entry.get("compactions", 0)) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        entry = self.state[thread_id]
        messages: list[dict[str, str]] = entry.get("messages", [])  # type: ignore[assignment]
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(entry.get("summary") or ""),
            "compactions": int(entry.get("compactions", 0)),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id].get("compactions", 0))


_FIELD_QUERY_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("name", ("tên", "là ai")),
    ("location", ("ở đâu", "nơi ở", "đang sống", "nơi mình đang sống", "còn ở", "chỗ ở")),
    ("profession", ("nghề", "công việc", "làm gì")),
    ("favorite_drink", ("đồ uống", "thức uống", "uống gì")),
    ("favorite_food", ("món ăn", "món yêu thích", "món ruột", "ăn gì")),
    ("pet", ("nuôi", "thú cưng", "con gì")),
    ("response_style", ("style", "kiểu trả lời", "cách trả lời", "trả lời mình thích", "trả lời như thế nào")),
    ("interests", ("quan tâm", "sở thích", "thích gì", "kỹ thuật chính")),
)


def is_recall_query(message: str) -> bool:
    """Return True if the user message asks the agent to recall stored information."""

    norm_msg = normalize_text(message)
    low = norm_msg.casefold()
    if "?" in norm_msg:
        return True
    recall_cues = (
        r"\bnhắc\s+lại\s+(?:giúp|xem|tên|style|nơi|nghề|đồ|món)\b",
        r"\bnhắc\s+ngắn\s+gọn\b",
        r"\btóm\s+tắt\s+ngắn\s+về\s+(?:mình|tôi)\b",
        r"\bmô\s+tả\s+ngắn\s+gọn\s+(?:mình|tôi)\b",
        r"\bđâu\s+mới\s+là\b",
        r"\btên\s+(?:mình|tôi)\s+là\s+gì\b",
        r"\b(?:mình|tôi)\s+tên\s+gì\b",
        r"\bhiện\s+tại\s+(?:mình|tôi)\s+(?:đang\s+ở\s+đâu|làm\s+nghề\s+gì)\b",
    )
    return any(re.search(pat, low) for pat in recall_cues)


def requested_profile_fields(message: str) -> list[str]:
    """Identify which profile fields a recall question asks about."""

    low = normalize_text(message).casefold()
    matched: list[str] = []
    for field_key, cues in _FIELD_QUERY_CUES:
        if any(cue in low for cue in cues):
            matched.append(field_key)
    return matched


def compose_recall_answer(message: str, facts: dict[str, str], fallback_text: str = "") -> str | None:
    """Build a concise, deterministic Vietnamese answer for a recall question from `facts`."""

    if not is_recall_query(message):
        return None

    target_fields = requested_profile_fields(message)
    if not target_fields:
        target_fields = list(PROFILE_FIELDS.keys())

    selected: list[tuple[str, str]] = []
    for key in target_fields:
        val = facts.get(key)
        if val:
            selected.append((_EXTENDED_LABELS.get(key, key), val))

    if not selected:
        if fallback_text.strip():
            return f"Theo thông tin đã ghi nhận: {normalize_text(fallback_text)[:220]}"
        return "Mình chưa có thông tin đó trong bộ nhớ hiện tại."

    style_pref = facts.get("response_style", "").casefold()
    use_bullets = "bullet" in style_pref or len(selected) >= 3
    if use_bullets:
        bullets = [f"- {label}: {val}" for label, val in selected]
        return "Thông tin hiện tại của bạn:\n" + "\n".join(bullets)
    parts = [f"{label}: {val}" for label, val in selected]
    return "Thông tin hiện tại của bạn — " + "; ".join(parts) + "."

