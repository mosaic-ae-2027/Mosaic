"""
Interactive TUI mode for InfUMA Manager.

Provides real-time monitoring dashboard with Rich Live display.
"""

import time
from datetime import datetime
from typing import Optional

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn
from rich.table import Table

from .. import InfUMAManager
from .formatters import format_size, priority_color


class InfUMATUI:
    """Interactive terminal UI for real-time monitoring."""

    def __init__(self, manager: Optional[InfUMAManager] = None):
        self._manager = manager or InfUMAManager()
        self._console = Console()
        self._running = False
        self._refresh_rate = 2.0  # Hz

    def _make_layout(self) -> Layout:
        """Create the dashboard layout."""
        layout = Layout()

        # Split into header, main, and footer
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="main"),
            Layout(name="footer", size=3)
        )

        # Split main into left and right
        layout["main"].split_row(
            Layout(name="components", ratio=2),
            Layout(name="memory", ratio=1)
        )

        return layout

    def _make_header(self) -> Panel:
        """Create the header panel."""
        return Panel(
            "[bold blue]InfUMA Manager[/bold blue] - [dim]Priority-aware Memory Orchestration[/dim]",
            style="on blue"
        )

    def _make_footer(self) -> Panel:
        """Create the footer panel with hotkeys."""
        return Panel(
            "[dim]q: Quit | r: Refresh | h: Help[/dim]",
            style="on black"
        )

    def _make_components_panel(self) -> Panel:
        """Create the components list panel."""
        try:
            components = self._manager.list_components()

            table = Table(show_header=True, header_style="bold magenta", box=None)
            table.add_column("Name", style="cyan")
            table.add_column("Type", style="blue")
            table.add_column("Priority", style="bold")
            table.add_column("Memory", justify="right")
            table.add_column("Status", style="green")

            for handle in components:
                try:
                    status = self._manager.get_component_status(handle.name)
                    priority = handle.memory_config.priority_tier

                    try:
                        stats = self._manager.get_memory_stats(handle.name)
                        mem_str = f"{format_size(stats.used_bytes)} / {format_size(stats.total_bytes)}"
                    except Exception:
                        mem_str = "N/A"

                    status_style = {
                        "healthy": "green",
                        "degraded": "yellow",
                        "error": "red",
                        "unresponsive": "red"
                    }.get(status.state, "white")

                    table.add_row(
                        handle.name,
                        handle.component_type.value,
                        f"[{priority_color(priority)}]{priority.name}[/{priority_color(priority)}]",
                        mem_str,
                        f"[{status_style}]{status.state}[/{status_style}]"
                    )
                except Exception:
                    table.add_row(
                        handle.name,
                        handle.component_type.value,
                        priority.name,
                        "Error",
                        "[red]error[/red]"
                    )

            return Panel(table, title="[bold]Components[/bold]", border_style="blue")
        except Exception as e:
            return Panel(f"[red]Error: {e}[/red]", title="[bold]Components[/bold]")

    def _make_memory_panel(self) -> Panel:
        """Create the memory usage panel."""
        try:
            stats = self._manager.get_memory_stats()

            progress = Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(bar_width=None),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                expand=True
            )

            progress.add_task(
                "System Memory",
                total=stats.total_bytes,
                completed=stats.used_bytes
            )

            content = f"""
[bold]Total:[/bold]     {format_size(stats.total_bytes)}
[bold]Used:[/bold]      {format_size(stats.used_bytes)}
[bold]Available:[/bold] {format_size(stats.available_bytes)}

{progress}
            """

            return Panel(content, title="[bold]Memory[/bold]", border_style="green")
        except Exception as e:
            return Panel(f"[red]Error: {e}[/red]", title="[bold]Memory[/bold]")

    def _update_dashboard(self) -> Layout:
        """Update dashboard panels."""
        layout = self._make_layout()

        layout["header"].update(self._make_header())
        layout["components"].update(self._make_components_panel())
        layout["memory"].update(self._make_memory_panel())
        layout["footer"].update(self._make_footer())

        return layout

    def run(self) -> None:
        """Run interactive TUI with live updates."""
        self._running = True

        with Live(
            self._update_dashboard(),
            console=self._console,
            refresh_per_second=self._refresh_rate,
            screen=True
        ) as live:
            while self._running:
                time.sleep(1.0 / self._refresh_rate)
                live.update(self._update_dashboard())

    def stop(self) -> None:
        """Stop the TUI."""
        self._running = False


def run_tui(manager: Optional[InfUMAManager] = None) -> None:
    """Run the TUI (entry point)."""
    tui = InfUMATUI(manager)
    try:
        tui.run()
    except KeyboardInterrupt:
        tui.stop()
