import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from models import GVRPPaper
from pathlib import Path

env_path = Path(".env")
print(env_path.resolve())

load_dotenv(dotenv_path=env_path)

# ---------------------------------------------------------------------------
# Prompt engineering
# ---------------------------------------------------------------------------
# Tách riêng thành constant để dễ chỉnh mà không cần đụng vào logic code.
# Viết bằng tiếng Anh vì gemini-2.5-flash cho kết quả tốt hơn với English prompt
# khi extract thông tin từ academic papers.

SYSTEM_PROMPT = """You are an expert researcher specializing in Vehicle Routing Problems (VRP), \
particularly the Green Vehicle Routing Problem (GVRP).

Your task is to carefully read the provided academic paper text and extract specific structured information.

Rules:
- Extract information ONLY from the provided text. Do not hallucinate or infer data not present.
- For LaTeX formulas in objective_function, preserve the original notation as closely as possible.
- For constraints, write each constraint as a short, standalone descriptive sentence.
- For libraries_and_solvers, only include tools explicitly named by the authors (e.g. "we used Gurobi").
- If a field's information cannot be found in the text, use the default value as described.
- Be concise. Do not paraphrase excessively."""

USER_PROMPT_TEMPLATE = """Please extract the structured research data from the following academic paper text.

--- PAPER TEXT START ---
{text}
--- PAPER TEXT END ---"""


def _build_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY")
    model = os.getenv("MODEL")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY không tìm thấy. "
            "Hãy tạo file .env với nội dung: GOOGLE_API_KEY=AIza..."
        )

    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0,       # temperature=0: extract fact, không cần sáng tạo
        google_api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Public API của module này — đây là hàm sẽ được wrap thành LangChain Tool
# ---------------------------------------------------------------------------

def extract_research_data(text: str) -> GVRPPaper:
    """
    Nhận vào raw text từ một bài báo PDF, trả về GVRPPaper đã được điền đầy đủ.

    Args:
        text: Nội dung text thô của bài báo (output của read_pdf()).

    Returns:
        GVRPPaper instance với các trường đã được extract.

    Raises:
        EnvironmentError: Nếu OPENAI_API_KEY chưa được set.
        Exception: Nếu LLM call thất bại sau các lần retry mặc định.
    """
    llm = _build_llm()

    # .with_structured_output() yêu cầu LLM trả về JSON khớp với GVRPPaper schema.
    # LangChain tự động thêm schema vào function calling, parse response,
    # và validate bằng Pydantic — không cần tự parse JSON thủ công.
    structured_llm = llm.with_structured_output(GVRPPaper)

    # Truncate text nếu quá dài để tránh vượt context window của gemini-2.5-flash
    # gemini-2.5-flash có 128k context, nhưng ~60k chars là đủ cho 1 paper và tiết kiệm token
    MAX_CHARS = 60_000
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": USER_PROMPT_TEMPLATE.format(text=text)},
    ]

    result: GVRPPaper = structured_llm.invoke(messages)
    return result