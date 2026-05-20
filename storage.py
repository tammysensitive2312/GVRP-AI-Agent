# storage.py
import json
import re
from pathlib import Path

DB_FILE = Path("papers_db.json")


def _clean_json_string(raw: str) -> str:
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        return match.group(0).strip()
    return raw.strip()


def _load_db() -> list[dict]:
    """Đọc DB, trả về list rỗng nếu file chưa tồn tại hoặc bị corrupt."""
    if not DB_FILE.exists():
        return []
    try:
        data = json.loads(DB_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def is_paper_processed(filename: str) -> bool:
    """
    Kiểm tra xem file PDF này đã được xử lý chưa bằng cách
    so sánh trường 'source_file' trong DB.

    Args:
        filename: Tên file PDF (chỉ cần tên file, không cần full path).

    Returns:
        True nếu đã tồn tại trong DB, False nếu chưa.
    """
    papers = _load_db()
    return any(p.get("source_file") == filename for p in papers)


def save_paper_to_db(json_string: str, source_file: str = "") -> dict:
    """
    Parse JSON từ Agent, gắn thêm source_file để track, append vào DB.

    Args:
        json_string: Chuỗi JSON do Agent trả về.
        source_file: Tên file PDF gốc (dùng cho Smart Resume).

    Returns:
        Dict của paper vừa lưu.
    """
    cleaned = _clean_json_string(json_string)

    try:
        paper = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON không hợp lệ, không thể lưu: {e}")

    # Gắn metadata để Smart Resume tracking
    if source_file:
        paper["source_file"] = source_file

    existing = _load_db()
    existing.append(paper)
    DB_FILE.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return paper