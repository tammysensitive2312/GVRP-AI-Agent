# main.py
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.rule import Rule
from pathlib import Path

from pdf_tool import read_pdf
from extract_tool import extract_research_data
from agent import run_agent
from storage import save_paper_to_db
from report_generator import generate_html

app = typer.Typer(help="GVRP Research Agent CLI")
console = Console()

@app.command()
def search(
    query: str = typer.Option(..., "--query", "-q", help="Từ khóa tìm kiếm"),
    limit: int = typer.Option(8, "--limit", "-l", help="Số papers tối đa tìm kiếm"),
    min_score: int = typer.Option(7, "--min-score", help="Chỉ process papers có score >= N"),
):
    """
    Tìm papers trên arXiv, LLM chấm điểm relevance,
    tự động download + extract + lưu DB những paper đủ điểm.
    """
    console.print(Panel(
        f"[bold]Query    :[/bold] {query}\n"
        f"[bold]Limit    :[/bold] {limit} papers\n"
        f"[bold]Min score:[/bold] {min_score}/10 (chỉ process papers đạt ngưỡng này)",
        title="🔍 arXiv Search + Auto Process",
        border_style="blue",
    ))

    # ── Phase 1: Search & Score ───────────────────────────────────────────────
    from arxiv_tool import search_arxiv_tool, download_pdf_tool
    import arxiv as arxiv_lib
    import re
    import time

    console.print(Rule("[bold blue]Phase 1 — Search & Score[/bold blue]"))

    with console.status("[bold yellow]Agent đang tìm kiếm trên arXiv...[/bold yellow]"):
        search_result = search_arxiv_tool.invoke(f"{query}|{limit}")

    console.print(search_result)

    # Parse các paper có score >= min_score từ kết quả
    qualified_ids = []
    for line in search_result.split("\n"):
        id_match    = re.search(r"ID:\s*(\S+)", line)
        score_match = re.search(r"Score\s*:\s*(\d+)/10", line)
        if id_match:
            current_id = id_match.group(1)
        if score_match and current_id:
            if int(score_match.group(1)) >= min_score:
                qualified_ids.append(current_id)
            current_id = None

    if not qualified_ids:
        console.print(f"[yellow]⚠ Không có paper nào đạt score >= {min_score}.[/yellow]")
        console.print("[dim]Thử hạ --min-score hoặc đổi query.[/dim]")
        raise typer.Exit()

    console.print(
        f"\n[green]✅ {len(qualified_ids)} papers đủ điều kiện (score >= {min_score}):[/green] "
        + ", ".join(qualified_ids)
    )

    # ── Phase 2: Download + Extract + Save ───────────────────────────────────
    console.print(Rule("[bold blue]Phase 2 — Download → Extract → Save[/bold blue]"))

    stats = {"success": 0, "failed": 0, "skipped": 0}

    for idx, arxiv_id in enumerate(qualified_ids, start=1):
        prefix = f"[dim][{idx}/{len(qualified_ids)}][/dim]"

        # Smart Resume — kiểm tra DB trước khi download
        from storage import is_paper_processed
        pdf_filename = f"{arxiv_id}.pdf"
        if is_paper_processed(pdf_filename):
            console.print(f"{prefix} [yellow]⏭ Bỏ qua[/yellow] {arxiv_id} (đã có trong DB)")
            stats["skipped"] += 1
            continue

        try:
            # Download
            console.print(f"{prefix} [cyan]⬇ Downloading[/cyan] {arxiv_id}...")
            file_path = download_pdf_tool.invoke(arxiv_id)

            if file_path.startswith("ERROR"):
                raise Exception(file_path)

            # Run Agent để extract
            console.print(f"{prefix} [cyan]🤖 Extracting[/cyan]  {arxiv_id}...")
            final_answer = run_agent(file_path)

            # Lưu DB
            from storage import save_paper_to_db
            saved = save_paper_to_db(final_answer, source_file=pdf_filename)
            console.print(
                f"{prefix} [green]✅ Saved[/green] → \"{saved.get('title', '?')[:60]}...\""
            )
            stats["success"] += 1

        except Exception as e:
            console.print(f"{prefix} [red]❌ Failed[/red] {arxiv_id}: {e}")
            stats["failed"] += 1

        # Delay giữa các paper
        if idx < len(qualified_ids):
            console.print(f"[dim]   ⏱ Chờ 10s...[/dim]")
            time.sleep(10)

    # ── Tổng kết ─────────────────────────────────────────────────────────────
    console.print(Rule("[bold]📊 Kết quả[/bold]"))
    console.print(Panel(
        f"[green]✅ Thành công:[/green] [bold]{stats['success']}[/bold]\n"
        f"[yellow]⏭ Bỏ qua   :[/yellow] [bold]{stats['skipped']}[/bold] (Smart Resume)\n"
        f"[red]❌ Thất bại :[/red] [bold]{stats['failed']}[/bold]",
        title="Tổng kết",
        border_style="green" if stats["failed"] == 0 else "yellow",
    ))
    if stats["success"] > 0:
        console.print("[dim]Chạy 'python main.py report' để xuất báo cáo HTML.[/dim]")

@app.command()
def scan(
    dir: str = typer.Option(..., "--dir", "-d", help="Thư mục chứa các file PDF"),
    delay: float = typer.Option(3.0, "--delay", help="Giây chờ giữa các file (tránh rate limit API)"),
):
    """Quét thư mục, phân tích hàng loạt PDF với Smart Resume."""
    import time
    from storage import is_paper_processed

    scan_dir = Path(dir)
    if not scan_dir.is_dir():
        console.print(f"[bold red]❌ Thư mục không tồn tại:[/bold red] {dir}")
        raise typer.Exit(code=1)

    # ── Tìm tất cả PDF ───────────────────────────────────────────────────────
    pdf_files = sorted(scan_dir.glob("*.pdf"))

    if not pdf_files:
        console.print(f"[yellow]⚠ Không tìm thấy file PDF nào trong:[/yellow] {scan_dir}")
        raise typer.Exit()

    console.print(Panel(
        f"[bold]Thư mục:[/bold] {scan_dir.resolve()}\n"
        f"[bold]Tìm thấy:[/bold] {len(pdf_files)} file PDF\n"
        f"[bold]Delay:[/bold] {delay}s giữa mỗi file",
        title="📁 Batch Processing",
        border_style="blue",
    ))

    # ── Thống kê ─────────────────────────────────────────────────────────────
    stats = {"skipped": 0, "success": 0, "failed": 0}

    # ── Vòng lặp chính ───────────────────────────────────────────────────────
    for idx, pdf_path in enumerate(pdf_files, start=1):
        filename = pdf_path.name
        prefix   = f"[dim][{idx}/{len(pdf_files)}][/dim]"

        # Smart Resume: bỏ qua nếu đã xử lý
        if is_paper_processed(filename):
            console.print(f"{prefix} [yellow]⏭ Bỏ qua[/yellow]  {filename} [dim](đã có trong DB)[/dim]")
            stats["skipped"] += 1
            continue

        console.print(f"{prefix} [cyan]⏳ Đang xử lý[/cyan] {filename}")

        try:
            # Bước 1: Chạy Agent
            final_answer = run_agent(str(pdf_path))

            # Bước 2: Lưu vào DB, truyền filename để track
            saved = save_paper_to_db(final_answer, source_file=filename)

            console.print(
                f"{prefix} [green]✅ Thành công[/green] "
                f"{filename} → [dim]\"{saved.get('title', 'Unknown')}\"[/dim]"
            )
            stats["success"] += 1

        except ValueError as e:
            # JSON parse error — Agent trả về rác
            console.print(f"{prefix} [red]❌ Lỗi parse[/red]  {filename}: {e}")
            stats["failed"] += 1

        except Exception as e:
            # Lỗi API, file hỏng, network timeout, v.v.
            console.print(f"{prefix} [red]❌ Lỗi[/red]        {filename}: {e}")
            stats["failed"] += 1

        # Delay giữa các file để tránh rate limit Gemini
        if idx < len(pdf_files):
            console.print(f"[dim]   ⏱ Chờ {delay}s trước file tiếp theo...[/dim]")
            time.sleep(delay)

    console.print(Rule("[bold]📊 Kết quả Batch[/bold]"))
    console.print(Panel(
        f"[green]✅ Thành công :[/green] [bold]{stats['success']}[/bold] file\n"
        f"[yellow]⏭ Bỏ qua    :[/yellow] [bold]{stats['skipped']}[/bold] file [dim](Smart Resume)[/dim]\n"
        f"[red]❌ Thất bại  :[/red] [bold]{stats['failed']}[/bold] file",
        title="Tổng kết",
        border_style="green" if stats["failed"] == 0 else "yellow",
    ))

    if stats["success"] > 0:
        console.print("[dim]Chạy 'python main.py report' để xuất báo cáo HTML.[/dim]")

@app.command()
def run(
    path: str = typer.Option(..., "--path", "-p", help="Đường dẫn tới file PDF"),
    save: bool = typer.Option(False, "--save", "-s", help="Lưu kết quả vào papers_db.json"),
):
    """Chạy ReAct Agent để phân tích bài báo GVRP."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        console.print(f"[bold red]❌ File không tồn tại:[/bold red] {path}")
        raise typer.Exit(code=1)

    console.print(Panel(
        f"[bold]File:[/bold] {pdf_path.name}\n"
        f"[bold]Mode:[/bold] ReAct Agent (Gemini 1.5 Flash)\n"
        f"[bold]Tools:[/bold] ReadPdfTool → ExtractResearchDataTool\n"
        f"[bold]Save:[/bold] {'✅ Có' if save else '❌ Không (thêm --save để lưu)'}",
        title="🤖 GVRP Research Agent",
        border_style="blue",
    ))

    try:
        final_answer = run_agent(str(pdf_path))
        console.print(Panel(final_answer, title="📋 Kết quả", border_style="green"))

        if save:
            try:
                saved = save_paper_to_db(final_answer)
                console.print(
                    f"[green]💾 Đã lưu:[/green] '{saved.get('title', 'Unknown')}' "
                    f"→ papers_db.json"
                )
            except ValueError as e:
                console.print(f"[yellow]⚠ Không thể lưu:[/yellow] {e}")

    except EnvironmentError as e:
        console.print(Panel(f"[red]{e}[/red]", title="❌ Lỗi cấu hình", border_style="red"))
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(Panel(f"[red]{e}[/red]", title="❌ Lỗi Agent", border_style="red"))
        raise typer.Exit(code=1)


@app.command()
def report():
    """Đọc papers_db.json và xuất báo cáo HTML, tự động mở trình duyệt."""
    try:
        with console.status("[bold green]Đang tạo báo cáo HTML...[/bold green]"):
            output_path = generate_html()
        console.print(Panel(
            f"[green]✅ Báo cáo đã được tạo![/green]\n"
            f"  File: [bold]{output_path.resolve()}[/bold]\n"
            f"  Trình duyệt sẽ tự động mở.",
            title="📊 HTML Report",
            border_style="green",
        ))
    except FileNotFoundError as e:
        console.print(Panel(f"[red]{e}[/red]", title="❌ Lỗi", border_style="red"))
        raise typer.Exit(code=1)


@app.command()
def analyze(
    path: str = typer.Option(..., "--path", "-p", help="Đường dẫn tới file PDF"),
    max_chars: int = typer.Option(3000, "--max-chars", "-n", help="Số ký tự tối đa hiển thị"),
):
    """Đọc PDF và in raw text ra terminal (dùng để debug)."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        console.print(f"[bold red]❌ File không tồn tại:[/bold red] {path}")
        raise typer.Exit(code=1)

    console.print(Rule("[bold blue]📄 Đang đọc PDF[/bold blue]"))
    try:
        with console.status("[bold green]Đang xử lý PDF...[/bold green]"):
            text = read_pdf(str(pdf_path))
    except (FileNotFoundError, ValueError) as e:
        console.print(Panel(f"[red]{e}[/red]", title="❌ Lỗi", border_style="red"))
        raise typer.Exit(code=1)

    total_chars = len(text)
    console.print(Panel(
        f"[green]✅ Đọc thành công![/green]\n"
        f"  Tổng ký tự : [bold]{total_chars:,}[/bold]",
        title="📊 Thống kê", border_style="green",
    ))
    console.print(Text(text[:max_chars]))
    if total_chars > max_chars:
        console.print(f"\n[dim]... còn {total_chars - max_chars:,} ký tự[/dim]")


@app.command()
def extract(
    path: str = typer.Option(..., "--path", "-p", help="Đường dẫn tới file PDF"),
):
    """Đọc PDF và dùng LLM để trích xuất thông tin GVRP có cấu trúc."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        console.print(f"[bold red]❌ File không tồn tại:[/bold red] {path}")
        raise typer.Exit(code=1)

    # ── Bước 1: Đọc PDF ──────────────────────────────────────────────────────
    console.print(Rule("[bold blue]Step 1/2 — Đọc PDF[/bold blue]"))
    try:
        with console.status("Đang đọc PDF..."):
            text = read_pdf(str(pdf_path))
        console.print(f"[green]✅ Đọc xong:[/green] {len(text):,} ký tự từ {pdf_path.name}")
    except (FileNotFoundError, ValueError) as e:
        console.print(Panel(f"[red]{e}[/red]", title="❌ Lỗi đọc PDF", border_style="red"))
        raise typer.Exit(code=1)

    # ── Bước 2: Extract bằng LLM ─────────────────────────────────────────────
    console.print(Rule("[bold blue]Step 2/2 — LLM Extraction[/bold blue]"))
    try:
        with console.status("[bold yellow]Đang gọi gemini-2.5-flash...[/bold yellow]"):
            paper = extract_research_data(text)
    except EnvironmentError as e:
        console.print(Panel(f"[red]{e}[/red]", title="❌ Lỗi cấu hình", border_style="red"))
        raise typer.Exit(code=1)
    except Exception as e:
        console.print(Panel(f"[red]LLM call thất bại:\n{e}[/red]", title="❌ Lỗi", border_style="red"))
        raise typer.Exit(code=1)

    # ── In kết quả ───────────────────────────────────────────────────────────
    console.print(Rule("[bold green]📊 Kết quả Extract[/bold green]"))

    # Bảng thông tin chính
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column(style="bold cyan", width=24)
    table.add_column()

    table.add_row("Title",           paper.title)
    table.add_row("Authors",         ", ".join(paper.authors) if paper.authors else "—")
    table.add_row("Year",            str(paper.year) if paper.year else "—")
    table.add_row("Vehicle type",    paper.vehicle_type)
    table.add_row("Algorithm",       paper.algorithm_name)
    table.add_row("Benchmark",       paper.benchmark_dataset)
    table.add_row("Objective fn.",   paper.objective_function)

    console.print(Panel(table, title="📄 Paper Info", border_style="blue"))

    # Constraints
    if paper.constraints:
        c_text = "\n".join(f"  • {c}" for c in paper.constraints)
        console.print(Panel(c_text, title="🔒 Constraints", border_style="yellow"))

    # Libraries & Solvers
    if paper.libraries_and_solvers:
        s_text = "\n".join(f"  • {s}" for s in paper.libraries_and_solvers)
        console.print(Panel(s_text, title="🔧 Libraries & Solvers", border_style="magenta"))
    else:
        console.print("[dim]Không tìm thấy libraries/solvers được đề cập.[/dim]")


if __name__ == "__main__":
    app()