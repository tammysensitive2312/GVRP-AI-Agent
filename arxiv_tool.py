import os
import arxiv
from pathlib import Path
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

PAPERS_DIR = Path("papers")


def _get_llm():
    model = os.getenv("MODEL")
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 1: Search — chỉ trả metadata, chưa download gì
# ─────────────────────────────────────────────────────────────────────────────

@tool
def search_arxiv_tool(query: str, max_results: int = 10) -> str:
    """
    Search for academic papers on arXiv by keyword query.
    Returns a list of papers with their arxiv_id, title, authors, year,
    abstract, and a relevance score (1-10) rated by LLM.
    Use this tool when the user wants to FIND papers by topic.
    Do NOT use this to process or download papers — use download_pdf_tool for that.

    Input format: "query|max_results" e.g. "GVRP electric vehicle|8"
    Or just the query string e.g. "Green Vehicle Routing Problem"
    """
    # Parse input — Agent đôi khi truyền "query|limit" hoặc chỉ "query"
    if "|" in query:
        parts = query.split("|", 1)
        actual_query = parts[0].strip()
        try:
            max_results = int(parts[1].strip())
        except ValueError:
            max_results = 10
    else:
        actual_query = query.strip()

    max_results = min(max_results, 20)  # hard cap — tránh tốn quota

    try:
        client = arxiv.Client()
        search = arxiv.Search(
            query=actual_query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        results = list(client.results(search))
    except Exception as e:
        return f"ERROR: arXiv search failed: {e}"

    if not results:
        return "No papers found for this query."

    # Score từng paper bằng LLM — gộp tất cả abstract vào 1 API call duy nhất
    # để tiết kiệm quota thay vì gọi N lần
    scored_results = _batch_score_papers(results, actual_query)

    # Format output thành string dễ đọc cho Agent và người dùng
    lines = [f"Found {len(scored_results)} papers for query: '{actual_query}'\n"]
    for idx, (paper, score, reason) in enumerate(scored_results, start=1):
        arxiv_id = paper.entry_id.split("/")[-1]  # lấy ID ngắn, bỏ URL prefix
        authors  = ", ".join(a.name for a in paper.authors[:3])
        if len(paper.authors) > 3:
            authors += " et al."
        year = paper.published.year if paper.published else "?"

        lines.append(
            f"[{idx}] ID: {arxiv_id}\n"
            f"    Title  : {paper.title}\n"
            f"    Authors: {authors} ({year})\n"
            f"    Score  : {score}/10 — {reason}\n"
        )

    return "\n".join(lines)


def _batch_score_papers(
    results: list, query: str
) -> list[tuple]:
    """
    Gọi LLM 1 lần duy nhất để chấm điểm tất cả papers.
    Trả về list of (paper, score, reason).
    """
    llm = _get_llm()

    # Build prompt gộp tất cả abstracts
    abstracts_text = ""
    for idx, paper in enumerate(results, start=1):
        abstract_preview = paper.summary[:300].replace("\n", " ")
        abstracts_text += f"[{idx}] {paper.title}\nAbstract: {abstract_preview}...\n\n"

    prompt = f"""You are a research assistant specializing in Green Vehicle Routing Problem (GVRP).
Rate each paper's relevance to the query: "{query}"

Score from 1-10 where:
- 9-10: Directly about GVRP/E-VRP/Green routing with optimization
- 7-8 : Related VRP variant with environmental/energy component  
- 5-6 : General VRP or tangentially related
- 1-4 : Not relevant

Papers to score:
{abstracts_text}

Respond in EXACTLY this format, one line per paper, nothing else:
[1] score|one sentence reason
[2] score|one sentence reason
...continue for all papers"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        score_lines = response.content.strip().split("\n")
        return _parse_scores(results, score_lines)
    except Exception:
        # Nếu LLM fail thì fallback: tất cả điểm 5, không có reason
        return [(p, 5, "Score unavailable") for p in results]


def _parse_scores(results: list, score_lines: list) -> list[tuple]:
    """Parse output của LLM thành list (paper, score, reason)."""
    import re
    scored = []

    score_map = {}
    for line in score_lines:
        line = line.strip()
        # Match pattern: [1] 8|reason text
        m = re.match(r"\[(\d+)\]\s*(\d+)\s*\|(.*)", line)
        if m:
            idx   = int(m.group(1)) - 1  # convert sang 0-index
            score = max(1, min(10, int(m.group(2))))
            reason = m.group(3).strip()
            score_map[idx] = (score, reason)

    for idx, paper in enumerate(results):
        score, reason = score_map.get(idx, (5, "Could not parse score"))
        scored.append((paper, score, reason))

    return scored


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 2: Download — nhận arxiv_id, trả về local file path
# ─────────────────────────────────────────────────────────────────────────────

@tool
def download_pdf_tool(arxiv_id: str) -> str:
    """
    Download a PDF from arXiv given its arxiv_id and save it to the papers/ folder.
    Use this AFTER the user has confirmed which papers to process.
    Input: arxiv_id string, e.g. "2312.04521" or "2312.04521v1"
    Output: local file path of the downloaded PDF, or an ERROR message.
    """
    PAPERS_DIR.mkdir(exist_ok=True)

    # Strip version suffix để search, nhưng giữ lại khi đặt tên file
    clean_id = arxiv_id.strip()

    # Kiểm tra đã download chưa
    existing = list(PAPERS_DIR.glob(f"{clean_id}*.pdf"))
    if existing:
        return f"Already downloaded: {existing[0]}"

    try:
        client = arxiv.Client()
        search = arxiv.Search(id_list=[clean_id])
        paper  = next(client.results(search))

        # Đặt tên file = arxiv_id để dễ track
        filename   = f"{clean_id}.pdf"
        output_path = PAPERS_DIR / filename

        paper.download_pdf(dirpath=str(PAPERS_DIR), filename=filename)
        return str(output_path)

    except StopIteration:
        return f"ERROR: Paper '{clean_id}' not found on arXiv."
    except Exception as e:
        return f"ERROR: Download failed for '{clean_id}': {e}"