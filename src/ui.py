from rich.console import Console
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


def show_summary(durations: list[tuple[str, float]]) -> None:
    table = Table(title="Benchmark summary", title_justify="left")
    table.add_column("Benchmark", style="cyan")
    table.add_column("Duration", justify="right")
    for name, elapsed in durations:
        table.add_row(name, f"{elapsed:.1f}s")
    console.print(table)
