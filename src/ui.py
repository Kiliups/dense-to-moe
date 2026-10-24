from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()


def show_config(model: str, percentage: int, log_activations: bool) -> None:
    console.rule("[bold]Dense-to-MoE")
    console.print(f"[bold]Model:[/] {model}")
    console.print(f"[bold]Sample size:[/] {percentage}%")
    console.print(f"[bold]Activation logging:[/] {'on' if log_activations else 'off'}")


def show_info(message: str) -> None:
    console.print(f"[dim]{message}[/]")


def show_step(message: str) -> None:
    console.print(f"[green]✓[/] {message}")


def show_benchmark(name: str, position: int, total: int) -> None:
    console.rule(f"[bold]{name}[/] [dim]({position}/{total})[/]")


def show_benchmark_result(
    name: str, elapsed: float, error: Exception | None = None
) -> None:
    if error is None:
        console.print(f"[green]✓[/] {name} [dim]{elapsed:.1f}s[/]")
    else:
        console.print(f"[bold red]✗[/] {name} failed:", error)


def show_summary(
    rows: list[tuple[str, bool, float, str]], failures: dict[str, list[str]]
) -> None:
    table = Table(title="Benchmark summary", title_justify="left")
    table.add_column("Benchmark", style="cyan")
    table.add_column("Status")
    table.add_column("Duration", justify="right")
    table.add_column("Scores")
    for name, passed, duration, scores in rows:
        table.add_row(
            name, "passed" if passed else "failed", f"{duration:.1f}s", scores
        )
    console.print(table)
    for name, items in failures.items():
        console.print(f"\n[bold red]{name}[/]")
        for item in items:
            console.print(f"  {escape(item)}")
