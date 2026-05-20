import os
import time

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_google_genai import ChatGoogleGenerativeAI
from rich.console import Console
from rich.rule import Rule

from arxiv_tool import search_arxiv_tool, download_pdf_tool
from extract_tool import extract_research_data
from models import GVRPPaper
from pdf_tool import read_pdf
from logger import get_logger

load_dotenv()
console = Console()
logger = get_logger("agent")


# ──────────────────────────────────────────────────────────────────────────────
# 1. TOOLS
# Dùng decorator @tool của LangChain — docstring CHÍNH LÀ mô tả cho Agent.
# Agent đọc docstring để quyết định dùng tool nào, khi nào.
# Viết docstring rõ ràng = Agent chọn tool chính xác hơn.
# ──────────────────────────────────────────────────────────────────────────────

@tool
def read_pdf_tool(file_path: str) -> str:
    """
    Read a PDF file from the given file path and return its full text content.
    Use this tool FIRST to load the paper content before any extraction.
    Input: absolute or relative path to a PDF file (e.g. 'papers/2312.04521v1.pdf').
    Output: full text content of the PDF as a string.
    """
    try:
        text = read_pdf(file_path)
        logger.debug(f"read_pdf_tool OK: {file_path} ({len(text)} chars)")
        return text
    except (FileNotFoundError, ValueError) as e:
        logger.warning(f"read_pdf_tool ERROR: {e}")
        return f"ERROR: {e}"


@tool
def extract_research_data_tool(text: str) -> str:
    """
    Extract structured GVRP research data from raw academic paper text.
    Use this tool AFTER read_pdf_tool has returned the paper content.
    Input: raw text content of the paper (output from read_pdf_tool).
    Output: structured JSON string containing title, authors, year,
            objective_function, constraints, algorithm_name, vehicle_type,
            libraries_and_solvers, and benchmark_dataset.
    """
    try:
        paper: GVRPPaper = extract_research_data(text)
        result = paper.model_dump_json(indent=2)
        logger.debug(f"extract_research_data_tool OK: {paper.title[:60]}")
        return result
    except Exception as e:
        logger.warning(f"extract_research_data_tool ERROR: {e}")
        return f"ERROR: {e}"


TOOLS = [
    search_arxiv_tool,
    download_pdf_tool,
    read_pdf_tool,
    extract_research_data_tool,
]


# ──────────────────────────────────────────────────────────────────────────────
# 2. PROMPT
# ReAct prompt chuẩn — Agent PHẢI follow đúng format này để parse được.
# Các placeholder {tools}, {tool_names}, {input}, {agent_scratchpad}
# được LangChain tự điền vào lúc runtime.
# ──────────────────────────────────────────────────────────────────────────────

REACT_PROMPT = PromptTemplate.from_template("""You are an expert AI research assistant \
specializing in Green Vehicle Routing Problem (GVRP) papers.

You have access to the following tools:
{tools}

To answer the user's request, you MUST use the following format STRICTLY:

Thought: [your reasoning about what to do next]
Action: [the tool name, must be one of: {tool_names}]
Action Input: [the input to pass to the tool]
Observation: [the result returned by the tool]
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: I now have all the information needed to give the final answer.
Final Answer: [your final response to the user]

Important rules:
- If user gives a TOPIC/KEYWORD → use search_arxiv_tool first to find papers.
- If user gives a FILE PATH     → use read_pdf_tool directly, skip search.
- After search, use download_pdf_tool for each selected arxiv_id.
- After download, use read_pdf_tool on the returned file path.
- Then use extract_research_data_tool with the text content.
- Always check search results before downloading — prefer papers with score >= 7.
- Never download more than 5 papers in a single session.
- In your Final Answer, return ONLY the raw JSON object.
  Do NOT wrap it in markdown code fences or add any extra text.

Begin!

Question: {input}
{agent_scratchpad}""")


class RichReActCallback(BaseCallbackHandler):
    def on_agent_action(self, action, **kwargs):
        logger.debug(f"ACTION: {action.tool} | INPUT: {str(action.tool_input)[:200]}")
        console.print(Rule("[bold yellow]⚡ Action[/bold yellow]"))
        console.print(f"[yellow]Tool :[/yellow] [bold]{action.tool}[/bold]")
        preview = str(action.tool_input)
        if len(preview) > 300:
            preview = preview[:300] + "... [truncated]"
        console.print(f"[yellow]Input:[/yellow] {preview}")

    def on_tool_end(self, output, **kwargs):
        logger.debug(f"OBSERVATION: {str(output)[:500]}")
        console.print(Rule("[bold cyan]👁 Observation[/bold cyan]"))
        preview = str(output)
        if len(preview) > 400:
            preview = preview[:400] + "... [truncated]"
        console.print(f"[dim]{preview}[/dim]")

    def on_agent_finish(self, finish, **kwargs):
        logger.debug(f"FINAL ANSWER: {str(finish.return_values)[:500]}")
        console.print(Rule("[bold green]✅ Final Answer[/bold green]"))

    def on_chain_error(self, error, **kwargs):
        logger.error(f"CHAIN ERROR: {error}")

    def on_tool_error(self, error, **kwargs):
        logger.error(f"TOOL ERROR: {error}")


# ──────────────────────────────────────────────────────────────────────────────
# 4. BUILD & RUN AGENT
# ──────────────────────────────────────────────────────────────────────────────

def build_agent() -> AgentExecutor:
    """Khởi tạo ReAct Agent với Gemini và 2 tools."""
    api_key = os.getenv("GOOGLE_API_KEY")
    model = os.getenv("MODEL")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY không tìm thấy. "
            "Hãy thêm vào .env: GOOGLE_API_KEY=AIza..."
        )

    llm = ChatGoogleGenerativeAI(
        model=model,
        temperature=0,
        google_api_key=api_key,
    )

    agent = create_react_agent(
        llm=llm,
        tools=TOOLS,
        prompt=REACT_PROMPT,
    )

    return AgentExecutor(
        agent=agent,
        tools=TOOLS,
        callbacks=[RichReActCallback()],
        verbose=False
        ,
        max_iterations=6,
        handle_parsing_errors=(
            "Format error. You MUST follow this format strictly:\n"
            "Thought: <reasoning>\n"
            "Action: <tool name>\n"
            "Action Input: <input>\n"
            "Never skip the Action: line after Thought:"
        ),
    )


def run_agent(file_path: str, max_retries: int = 3) -> str:
    agent_executor = build_agent()
    question = (
        f"Analyze the GVRP paper at: '{file_path}'. "
        f"Read it with read_pdf_tool, then extract with extract_research_data_tool."
    )

    logger.info(f"run_agent START: {file_path}")
    console.print(Rule("[bold blue]💭 Agent bắt đầu[/bold blue]"))

    for attempt in range(1, max_retries + 1):
        try:
            result = agent_executor.invoke({"input": question})
            output = result.get("output", "")
            logger.info(f"run_agent OK: {file_path} | output length: {len(output)}")
            return output

        except Exception as e:
            error_msg = str(e)
            logger.error(f"run_agent attempt {attempt} FAILED: {error_msg[:300]}")

            if "429" in error_msg or "quota" in error_msg.lower():
                wait = _parse_retry_seconds(error_msg, default=35)
                if attempt < max_retries:
                    console.print(f"[yellow]⚠ Rate limit. Chờ {wait}s (attempt {attempt}/{max_retries})...[/yellow]")
                    time.sleep(wait)
                    continue
                raise Exception(f"Rate limit sau {max_retries} lần thử: {e}")
            raise


def _parse_retry_seconds(error_msg: str, default: int = 35) -> int:
    import re
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", error_msg, re.IGNORECASE)
    if match:
        return int(float(match.group(1))) + 4
    return default