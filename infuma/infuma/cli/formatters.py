"""
Output formatting helpers for CLI.

NOTE: Updated for budget-based API. Removed format_allocation_result
and format_rebalance_plan. Added format_budget_result. Fixed MemoryStats -> MemoryInfo.
"""

from typing import Dict, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ..registry import ComponentHandle
from ..types import (
    MemoryInfo,
    PolicyViolation,
    PriorityTier,
    ServingInfo,
    ServingSnapshot,
)

console = Console()


def priority_color(priority: PriorityTier) -> str:
    """Get color for priority tier."""
    colors = {
        PriorityTier.CRITICAL: "red",
        PriorityTier.HIGH: "yellow",
        PriorityTier.NORMAL: "blue",
        PriorityTier.LOW: "green",
    }
    return colors.get(priority, "white")


def format_component_table(components: List[ComponentHandle]) -> Table:
    """Format a list of components as a Rich table."""
    table = Table(
        title="Registered Components",
        show_header=True,
        header_style="bold magenta"
    )

    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Type", style="blue")
    table.add_column("Priority", style="bold")
    table.add_column("Memory Min", justify="right")
    table.add_column("Memory Max", justify="right")
    table.add_column("Status", style="green")

    for handle in components:
        priority_str = handle.memory_config.priority_tier.name
        priority_style = priority_color(handle.memory_config.priority_tier)

        min_mem = format_size(handle.memory_config.min_guarantee)
        max_mem = format_size(handle.memory_config.max_limit)

        table.add_row(
            handle.name,
            handle.component_type.value,
            f"[{priority_style}]{priority_str}[/{priority_style}]",
            min_mem,
            max_mem,
            "registered"
        )

    return table


def format_memory_stats(stats, component_name: Optional[str] = None) -> Panel:
    """Format memory statistics as a Rich panel."""
    title = f"Memory Statistics: {component_name or 'System-wide'}"

    total = format_size(stats.total_bytes)
    used = format_size(stats.used_bytes)
    available = format_size(stats.available_bytes)

    utilization = stats.utilization
    util_color = "green" if utilization < 0.5 else "yellow" if utilization < 0.8 else "red"

    content = Text()
    content.append(f"Total:     {total}\n")
    content.append(f"Used:      {used}")
    content.append(f"  ({utilization*100:.1f}%)", style=util_color)
    content.append("\n")
    content.append(f"Available: {available}\n")

    return Panel(content, title=title, border_style="blue")


# NOTE: New formatter for budget-based rebalance results
def format_budget_result(targets: Dict[str, int], dry_run: bool = False) -> Panel:
    """Format rebalance budget targets as a Rich panel."""
    title = "Memory Budget Allocation" + (" [yellow](Dry Run)[/yellow]" if dry_run else "")

    content = Text()
    content.append(f"Components: {len(targets)}\n\n")

    if targets:
        content.append("[bold]Budgets:[/bold]\n")
        for name, budget in sorted(targets.items()):
            content.append(f"  {name}: {format_size(budget)}\n")
    else:
        content.append("[dim]No allocations computed[/dim]\n")

    return Panel(content, title=title, border_style="yellow" if dry_run else "blue")


def format_policy_violation(violation: PolicyViolation) -> Panel:
    """Format policy violation as a Rich panel."""
    severity_color = "red" if violation.severity == "critical" else "yellow"

    title = f"[{severity_color}]Policy Violation: {violation.violation_type}[/{severity_color}]"

    content = Text()
    content.append(f"Component: {violation.component_name}\n")
    content.append(f"Severity: {violation.severity}\n")
    content.append(f"Time: {violation.timestamp}\n")
    content.append(f"\n{violation.message}\n")

    if violation.details:
        content.append("\n[dim]Details:[/dim]\n")
        for key, value in violation.details.items():
            content.append(f"  {key}: {value}\n")

    return Panel(content, title=title, border_style=severity_color)


def format_size(num_bytes: int) -> str:
    """Format bytes as human-readable string."""
    if num_bytes < 1024:
        return f"{num_bytes}B"
    elif num_bytes < 1024**2:
        return f"{num_bytes/1024:.1f}KB"
    elif num_bytes < 1024**3:
        return f"{num_bytes/1024**2:.1f}MB"
    elif num_bytes < 1024**4:
        return f"{num_bytes/1024**3:.2f}GB"
    else:
        return f"{num_bytes/1024**4:.2f}TB"


def format_error(message: str, suggestion: Optional[str] = None) -> Panel:
    """Format error message as a Rich panel."""
    content = Text()
    content.append(f"[red]{message}[/red]\n")

    if suggestion:
        content.append(f"\n[dim]Suggestion: {suggestion}[/dim]")

    return Panel(content, title="[red]Error[/red]", border_style="red")


def format_serving_info(info: ServingInfo, component_name: str) -> Panel:
    """Format ServingInfo as a Rich panel."""
    title = f"Serving Stats: {component_name}"

    status = "[green]Active[/green]" if info.is_active else "[dim]Inactive[/dim]"

    content = Text()
    content.append(f"Status:       {status}\n")
    content.append(f"Enabled:      {info.serving_enabled}\n")
    content.append(f"Interval:     {info.sample_interval_ms}ms\n")
    content.append(f"\n[bold]Counters:[/bold]\n")
    content.append(f"  Arrivals:   {info.arrival_count}\n")
    content.append(f"  Completions:{info.completion_count}\n")
    content.append(f"  In-flight:  {info.in_flight_count}\n")
    content.append(f"  Pending:    {info.pending_count}\n")
    content.append(f"  Batches:    {info.batch_count}\n")
    if info.last_batch_latency_us > 0:
        latency_ms = info.last_batch_latency_us / 1000.0
        content.append(f"  Latency:    {latency_ms:.1f}ms\n")

    return Panel(content, title=title, border_style="cyan")


def format_serving_summary(summary: Dict) -> Table:
    """Format serving summary for all components as a Rich table."""
    table = Table(
        title="Serving Performance Summary",
        show_header=True,
        header_style="bold magenta",
    )

    table.add_column("Component", style="cyan", no_wrap=True)
    table.add_column("Arrival/s", justify="right")
    table.add_column("Throughput/s", justify="right")
    table.add_column("Batch/s", justify="right")
    table.add_column("Latency", justify="right")
    table.add_column("Pending", justify="right")

    for name, data in summary.items():
        arr = data.get("arrival_rate_rps", 0.0)
        thr = data.get("throughput_rps", 0.0)
        bps = data.get("batch_rate_bps", 0.0)
        lat_us = data.get("avg_batch_latency_us", 0)
        pend = data.get("pending_count", 0)

        lat_str = f"{lat_us / 1000.0:.1f}ms" if lat_us > 0 else "-"
        table.add_row(
            name,
            f"{arr:.1f}",
            f"{thr:.1f}",
            f"{bps:.1f}",
            lat_str,
            str(pend),
        )

    return table


def format_serving_history(history: List[ServingSnapshot]) -> Table:
    """Format serving history as a Rich table."""
    table = Table(
        title="Serving History",
        show_header=True,
        header_style="bold magenta",
    )

    table.add_column("Timestamp", style="cyan")
    table.add_column("Arr/s", justify="right")
    table.add_column("Thr/s", justify="right")
    table.add_column("Batch/s", justify="right")
    table.add_column("Latency", justify="right")
    table.add_column("Pending", justify="right")

    for snap in history:
        ts = snap.timestamp.isoformat().split(".")[0] if snap.timestamp else ""
        lat_str = f"{snap.avg_batch_latency_us / 1000.0:.1f}ms" if snap.avg_batch_latency_us > 0 else "-"
        table.add_row(
            ts,
            f"{snap.arrival_rate_rps:.1f}",
            f"{snap.throughput_rps:.1f}",
            f"{snap.batch_rate_bps:.1f}",
            lat_str,
            str(snap.pending_count),
        )

    return table
