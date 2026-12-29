#!/usr/bin/env python3
"""
Main CLI entry point for GMM Manager.

Usage:
    gmm --help
    gmm component list
    gmm memory stats
    gmm daemon start
"""

import asyncio
import os
from typing import Any, Dict, List, Optional

import typer
from rich.console import Console
from rich.live import Live
from rich.table import Table

from .. import GMMManager
from ..exceptions import GMMError
from ..types import (
    ComponentType,
    CompositeIpcConfig,
    MemoryConfig,
    PriorityTier,
    ShmIpcConfig,
    LLMBackendType,
)
from .client import GMMClient
from .formatters import (
    format_budget_result,
    format_component_table,
    format_memory_stats,
    format_policy_violation,
    format_serving_info,
    format_serving_summary,
    format_serving_history,
)

DEFAULT_SOCKET_PATH = "/tmp/gmm/gmm.sock"

app = typer.Typer(
    name="gmm",
    help="GMM - Priority-aware CLI for multi-component memory orchestration",
    rich_markup_mode="rich",
    add_completion=True,
)
console = Console()


# Get socket path from environment or use default
def get_socket_path(explicit_path: Optional[str] = None) -> str:
    if explicit_path:
        return explicit_path
    return os.environ.get("GMM_SOCKET", DEFAULT_SOCKET_PATH)


# Get client instance
def get_client(socket_path: Optional[str] = None) -> GMMClient:
    return GMMClient(socket_path=get_socket_path(socket_path))


# Sub-command groups
component_app = typer.Typer(help="Component management commands")
memory_app = typer.Typer(help="Memory management commands")
policy_app = typer.Typer(help="Policy management commands")
daemon_app = typer.Typer(help="Daemon mode commands")
faiss_app = typer.Typer(help="Faiss integration commands")
kvcached_app = typer.Typer(help="KVCached integration commands")
serving_app = typer.Typer(help="Serving stats monitoring commands")
runtime_scaling_app = typer.Typer(help="Runtime scaling strategy commands")

_add_typer_sig = __import__("inspect").signature(app.add_typer)
_add_typer_has_aliases = "aliases" in _add_typer_sig.parameters

if _add_typer_has_aliases:
    app.add_typer(component_app, name="component", aliases=["c"])
    app.add_typer(memory_app, name="memory", aliases=["m"])
    app.add_typer(policy_app, name="policy", aliases=["p"])
    app.add_typer(daemon_app, name="daemon", aliases=["d"])
    app.add_typer(faiss_app, name="faiss", aliases=["f"])
    app.add_typer(kvcached_app, name="kvcached", aliases=["kv"])
    app.add_typer(serving_app, name="serving", aliases=["s"])
    app.add_typer(runtime_scaling_app, name="runtime-scaling", aliases=["rs"])
else:
    app.add_typer(component_app, name="component")
    app.add_typer(memory_app, name="memory")
    app.add_typer(policy_app, name="policy")
    app.add_typer(daemon_app, name="daemon")
    app.add_typer(faiss_app, name="faiss")
    app.add_typer(kvcached_app, name="kvcached")
    app.add_typer(serving_app, name="serving")
    app.add_typer(runtime_scaling_app, name="runtime-scaling")


# Common socket option for commands that need daemon connection
def socket_option():
    return typer.Option(None, "--socket", "-s", help="Unix socket path for daemon communication")


def parse_runtime_scaling_params(items: Optional[List[str]]) -> Dict[str, str]:
    params: Dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            console.print(
                f"[red]Invalid runtime scaling param: {item}. Expected KEY=VALUE.[/red]"
            )
            raise typer.Exit(1)
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            console.print(f"[red]Invalid runtime scaling param: {item}[/red]")
            raise typer.Exit(1)
        params[key] = value.strip()
    return params


# Component commands
@component_app.command("register")
def component_register(
    name: str = typer.Argument(..., help="Unique component name"),
    component_type: str = typer.Option(..., "--type", "-t", help="Component type (faiss, kvcached, custom)"),
    component_kind: Optional[str] = typer.Option(None, "--kind", help="Open connector kind (e.g. embedding); defaults to --type"),
    priority: str = typer.Option("normal", "--priority", "-p", help="Priority tier (critical, high, normal, low)"),
    min_memory: str = typer.Option("1GB", "--min-mem", help="Minimum memory guarantee (e.g., 1GB, 512MB)"),
    max_memory: str = typer.Option("8GB", "--max-mem", help="Maximum memory limit (e.g., 8GB, 4GB)"),
    device_ids: Optional[List[int]] = typer.Option(None, "--device-ids", help="GPU device IDs"),
    backend: Optional[str] = typer.Option(None, "--backend", help="Backend type for KVCached (sglang, vllm)"),
    tp_size: int = typer.Option(1, "--tp-size", help="Tensor parallel size (KVCached)"),
    ipc_name: Optional[str] = typer.Option(None, "--ipc-name", help="KVCached IPC name for socket path compatibility (e.g., kvcached_SGLang_12345)"),
    shm_prefix: Optional[str] = typer.Option(None, "--shm-prefix", help="Existing component-owned MemInfo SHM prefix"),
    socket_path: Optional[str] = socket_option(),
):
    """Register a new component with the Manager."""
    try:
        client = get_client(socket_path)

        # Parse component type
        try:
            comp_type = ComponentType(component_type.lower())
        except ValueError:
            console.print(f"[red]Invalid component type: {component_type}[/red]")
            console.print("Valid types: faiss, kvcached, custom")
            raise typer.Exit(1)

        # Parse priority
        try:
            priority_tier = PriorityTier[priority.upper()]
        except KeyError:
            console.print(f"[red]Invalid priority: {priority}[/red]")
            console.print("Valid priorities: critical, high, normal, low")
            raise typer.Exit(1)

        # Parse memory sizes
        def parse_size(size_str: str) -> int:
            size_str = size_str.upper()
            multipliers = {
                "TB": 1024**4,
                "T": 1024**4,
                "GB": 1024**3,
                "G": 1024**3,
                "MB": 1024**2,
                "M": 1024**2,
                "KB": 1024,
                "K": 1024,
                "B": 1,
            }
            for suffix in sorted(multipliers.keys(), key=len, reverse=True):
                mult = multipliers[suffix]
                if size_str.endswith(suffix):
                    return int(size_str[: -len(suffix)]) * mult

            return int(size_str)

        min_bytes = parse_size(min_memory)
        max_bytes = parse_size(max_memory)

        # Create IPC config dict
        if comp_type == ComponentType.FAISS:
            ipc_config = {
                "type": "shm",
                "params": {
                    "device_ids": device_ids,
                    "shm_prefix": "/faiss_gpu_pool"
                }
            }
        elif comp_type == ComponentType.KVCACHED:
            # Parse backend type
            if backend:
                backend_type = None
                for b in LLMBackendType.__members__.values():
                    if b.value.lower() == backend.lower():
                        backend_type = LLMBackendType(b.value)
                        break
                if backend_type is None:
                    console.print(f"[red]Invalid backend: {backend}[/red]")
                    console.print("Valid backends: sglang, vllm")
                    raise typer.Exit(1)
            else:
                console.print("[red]Backend is required for KVCached components[/red]")
                raise typer.Exit(1)

            ipc_config = {
                "type": "composite",
                "params": {
                    "backend": backend_type.value,
                    "device_ids": device_ids,
                    "tp_size": tp_size,
                    "ipc_name": ipc_name
                }
            }
        else:
            ipc_config = {
                "type": "shm",
                "params": {
                    "device_ids": device_ids or [0],
                    **({"shm_prefix": shm_prefix} if shm_prefix else {}),
                }
            }

        # Register via daemon
        spec = {
            "name": name,
            "type": comp_type.value,
            "kind": component_kind or comp_type.value,
            "ipc_config": ipc_config,
            "memory_config": {
                "min_guarantee": min_bytes,
                "max_limit": max_bytes,
                "priority_tier": priority_tier,
                "preemption_enabled": True
            }
        }

        result = client.register_component(spec)

        console.print(f"[green]Component '{name}' registered successfully[/green]")
        console.print(f"  Type: {comp_type.value}")
        console.print(f"  Kind: {component_kind or comp_type.value}")
        console.print(f"  Priority: {priority_tier.name}")
        console.print(f"  Memory: {min_memory} - {max_memory}")
        if comp_type == ComponentType.KVCACHED:
            console.print(f"  Backend: {backend_type.value}")
            console.print(f"  IPC Name: {ipc_name}")
            console.print(f"  MemInfo SHM: /dev/shm/{ipc_name}")

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start' (or check --socket path).[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


@component_app.command("list")
def component_list(
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
    filter_type: Optional[str] = typer.Option(None, "--filter", help="Filter by type (faiss, kvcached)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    socket_path: Optional[str] = socket_option(),
):
    """List all registered components."""
    try:
        client = get_client(socket_path)

        # Validate filter if provided
        comp_type = None
        if filter_type:
            try:
                comp_type = ComponentType(filter_type.lower())
            except ValueError:
                console.print(f"[red]Invalid filter type: {filter_type}[/red]")
                raise typer.Exit(1)

        components = client.list_components(filter_type=comp_type.value if comp_type else None)

        if json_output:
            import json
            console.print(json.dumps(components, indent=2))
        else:
            if not components:
                console.print("[yellow]No components registered[/yellow]")
                return

            # Convert dicts back to a format format_component_table expects
            # Create minimal ComponentHandle-like objects
            class SimpleHandle:
                def __init__(self, data):
                    self.name = data["name"]
                    self.component_type = type('obj', (object,), {'value': data["type"]})()
                    # Priority is returned as string name from daemon, convert to PriorityTier
                    from ..types import PriorityTier
                    priority_name = data.get("priority", "NORMAL")
                    try:
                        self.memory_config = type('obj', (object,), {
                            'priority_tier': PriorityTier[priority_name],
                            'min_guarantee': int(data.get("min_guarantee", 0)),
                            'max_limit': int(data.get("max_limit", 0)),
                        })()
                    except KeyError:
                        self.memory_config = type('obj', (object,), {
                            'priority_tier': PriorityTier.NORMAL,
                            'min_guarantee': 0,
                            'max_limit': 0,
                        })()

            simple_handles = [SimpleHandle(c) for c in components]
            table = format_component_table(simple_handles)
            console.print(table)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start' (or check --socket path).[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@component_app.command("status")
def component_status(
    name: str = typer.Argument(..., help="Component name"),
    watch: bool = typer.Option(False, "--watch", "-w", help="Watch mode (auto-refresh)"),
    interval: int = typer.Option(2, "--interval", "-i", help="Refresh interval in seconds"),
    socket_path: Optional[str] = socket_option(),
):
    """Show detailed status of a component."""
    try:
        client = get_client(socket_path)

        if watch:
            with Live(console=console, refresh_per_second=1/interval) as live:
                while True:
                    try:
                        status = client.get_component_status(name)

                        table = Table(title=f"Component: {name}")
                        table.add_column("Property", style="cyan")
                        table.add_column("Value")

                        table.add_row("Name", status["name"])
                        table.add_row("State", status["state"])
                        table.add_row("Last Heartbeat", str(status.get("last_heartbeat", "N/A")))

                        if status.get("error"):
                            table.add_row("Error", f"[red]{status['error']}[/red]")

                        live.update(table)
                    except Exception as e:
                        live.update(console.render_str(f"[red]Error: {e}[/red]"))

                    import time
                    time.sleep(interval)
        else:
            status = client.get_component_status(name)

            table = Table(title=f"Component: {name}")
            table.add_column("Property", style="cyan")
            table.add_column("Value")

            table.add_row("Name", status["name"])
            table.add_row("State", status["state"])
            table.add_row("Memory Used", f"{status.get('memory_used', 0) // 1024**2} MB")
            table.add_row("Memory Total", f"{status.get('memory_total', 0) // 1024**2} MB")
            table.add_row("Last Heartbeat", str(status.get("last_heartbeat", "N/A")))

            if status.get("error"):
                table.add_row("Error", f"[red]{status['error']}[/red]")

            console.print(table)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start' (or check --socket path).[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@component_app.command("unregister")
def component_unregister(
    name: str = typer.Argument(..., help="Component name"),
    force: bool = typer.Option(False, "--force", "-f", help="Force unregister even if cleanup fails"),
    socket_path: Optional[str] = socket_option(),
):
    """Unregister a component."""
    try:
        client = get_client(socket_path)
        client.unregister_component(name, force=force)
        console.print(f"[green]Component '{name}' unregistered successfully[/green]")
    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start' (or check --socket path).[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


# Memory commands
@memory_app.command("stats")
def memory_stats(
    component: Optional[str] = typer.Option(None, "--component", "-c", help="Component name (default: all)"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
    socket_path: Optional[str] = socket_option(),
):
    """Show memory statistics."""
    try:
        client = get_client(socket_path)
        stats = client.get_memory_stats(component)

        if json_output:
            import json
            console.print(json.dumps(stats, indent=2))
        else:
            # Create a simple MemoryStats-like object for formatting
            class SimpleStats:
                def __init__(self, data):
                    self.total_bytes = data.get("total_bytes", 0)
                    self.used_bytes = data.get("used_bytes", 0)
                    self.available_bytes = data.get("available_bytes", 0)
                    self.utilization = data.get("utilization", 0.0)
                    self.component_breakdown = data.get("component_breakdown")

            simple_stats = SimpleStats(stats)
            console.print(format_memory_stats(simple_stats, component))

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start' (or check --socket path).[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


# NOTE: Replaced memory_alloc with set-budget (budget-based control)
@memory_app.command("set-budget")
def memory_set_budget(
    component: str = typer.Argument(..., help="Component name"),
    size: str = typer.Argument(..., help="Memory budget (e.g., 8GB, 2048MB)"),
    socket_path: Optional[str] = socket_option(),
):
    """Set memory budget for a component."""
    try:
        client = get_client(socket_path)

        # Parse size
        size_upper = size.upper()
        multipliers = {
            "TB": 1024**4, "T": 1024**4,
            "GB": 1024**3, "G": 1024**3,
            "MB": 1024**2, "M": 1024**2,
            "KB": 1024, "K": 1024,
            "B": 1,
        }
        budget_bytes = 0
        for suffix in sorted(multipliers.keys(), key=len, reverse=True):
            if size_upper.endswith(suffix):
                budget_bytes = int(size_upper[: -len(suffix)]) * multipliers[suffix]
                break
        else:
            budget_bytes = int(size)

        result = client.set_memory_budget(
            component=component,
            budget_bytes=budget_bytes
        )

        if result.get("success"):
            if result.get("converged", True):
                console.print(f"[green]Budget set: {component} = {size}[/green]")
            else:
                console.print(
                    f"[yellow]Budget written: {component} = {size} "
                    f"(shrink in progress, may take a few seconds)[/yellow]"
                )
        else:
            console.print(f"[red]Failed to set budget[/red]")
            raise typer.Exit(1)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start'.[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


# NOTE: Rewritten for strategy-based rebalance
@memory_app.command("rebalance")
def memory_rebalance(
    strategy: str = typer.Option(
        "cooperative",
        "--strategy",
        help="Allocation strategy (cooperative, priority, proportional)",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Dry run only (plan without executing)",
    ),
    execute: bool = typer.Option(
        False,
        "--execute",
        help="Execute rebalance plan (overrides --dry-run)",
    ),
    respect_bounds: bool = typer.Option(
        False,
        "--respect-bounds/-r",
        help=(
            "Only touch components whose current SHM budget is outside "
            "[min_guarantee, max_limit]; in-bounds components are left "
            "alone."
        ),
    ),
    socket_path: Optional[str] = socket_option(),
):
    """Rebalance memory budgets across all components."""
    effective_dry_run = False if execute else dry_run

    try:
        client = get_client(socket_path)
        result = client.rebalance(
            strategy=strategy,
            dry_run=effective_dry_run,
            respect_bounds=respect_bounds,
        )

        targets = result.get("targets", {})
        console.print(format_budget_result(targets, effective_dry_run))

    except ConnectionError:
        console.print(
            "[red]Daemon not running. Start it with 'gmm daemon start'.[/red]"
        )
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@memory_app.command("summary")
def memory_summary(
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
    socket_path: Optional[str] = socket_option(),
):
    """Show current memory capacity summary for all monitored components."""
    try:
        client = get_client(socket_path)
        summary = client.get_resource_summary()

        if json_output:
            import json
            console.print(json.dumps(summary, indent=2, default=str))
        else:
            if not summary:
                console.print("[yellow]No components being monitored[/yellow]")
                return

            table = Table(title="Memory Capacity Summary")
            table.add_column("Component", style="cyan")
            table.add_column("Capacity", justify="right")
            table.add_column("Used", justify="right")
            table.add_column("Utilization", justify="right")
            table.add_column("Snapshots", justify="right")

            for name, data in summary.items():
                cap_gb = data.get("current_capacity_bytes", 0) / 1024**3
                used_gb = data.get("current_used_bytes", 0) / 1024**3
                util = data.get("current_utilization", 0.0)
                count = data.get("snapshot_count", 0)

                table.add_row(
                    name,
                    f"{cap_gb:.2f} GB",
                    f"{used_gb:.2f} GB",
                    f"{util:.1%}",
                    str(count)
                )

            console.print(table)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start' (or check --socket path).[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@memory_app.command("capacity-history")
def memory_capacity_history(
    component: str = typer.Argument(..., help="Component name"),
    since: Optional[str] = typer.Option(None, "--since", help="ISO datetime filter (e.g., 2024-01-01T00:00:00)"),
    limit: int = typer.Option(100, "--limit", "-n", help="Maximum number of snapshots"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
    socket_path: Optional[str] = socket_option(),
):
    """Show memory capacity history for a component."""
    try:
        from datetime import datetime as dt

        client = get_client(socket_path)

        since_dt = None
        if since:
            since_dt = dt.fromisoformat(since)

        history = client.get_capacity_history(component, since=since_dt, limit=limit)

        if json_output:
            import json
            console.print(json.dumps(history, indent=2, default=str))
        else:
            if not history:
                console.print(f"[yellow]No history for component '{component}'[/yellow]")
                return

            table = Table(title=f"Capacity History: {component}")
            table.add_column("Timestamp", style="cyan")
            table.add_column("Capacity", justify="right")
            table.add_column("Used", justify="right")
            table.add_column("Available", justify="right")
            table.add_column("Utilization", justify="right")

            for snap in history[-limit:]:
                ts = snap.get("timestamp", "")
                cap_gb = snap.get("capacity_bytes", 0) / 1024**3
                used_gb = snap.get("used_bytes", 0) / 1024**3
                avail_gb = snap.get("available_bytes", 0) / 1024**3
                util = snap.get("utilization", 0.0)

                table.add_row(
                    ts.split(".")[0] if "." in ts else ts,
                    f"{cap_gb:.2f} GB",
                    f"{used_gb:.2f} GB",
                    f"{avail_gb:.2f} GB",
                    f"{util:.1%}"
                )

            console.print(table)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start' (or check --socket path).[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


# Scaling log commands
scaling_app = typer.Typer(help="Scaling event log commands")
if _add_typer_has_aliases:
    app.add_typer(scaling_app, name="scaling", aliases=["sc"])
else:
    app.add_typer(scaling_app, name="scaling")


@scaling_app.command("log")
def scaling_log(
    event_type: Optional[str] = typer.Option(None, "--type", "-t", help="Filter by event type (allocate, preemption, rebalance, evict)"),
    component: Optional[str] = typer.Option(None, "--component", "-c", help="Filter by component name"),
    since: Optional[str] = typer.Option(None, "--since", help="ISO datetime filter"),
    limit: int = typer.Option(100, "--limit", "-n", help="Maximum number of events"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
    socket_path: Optional[str] = socket_option(),
):
    """Show scaling event log."""
    try:
        from datetime import datetime as dt

        client = get_client(socket_path)

        since_dt = None
        if since:
            since_dt = dt.fromisoformat(since)

        events = client.get_scaling_log(
            event_type=event_type,
            component_name=component,
            since=since_dt,
            limit=limit
        )

        if json_output:
            import json
            console.print(json.dumps(events, indent=2, default=str))
        else:
            if not events:
                console.print("[yellow]No scaling events found[/yellow]")
                return

            table = Table(title="Scaling Event Log")
            table.add_column("Timestamp", style="cyan")
            table.add_column("Event", justify="center")
            table.add_column("Component")
            table.add_column("Change", justify="right")
            table.add_column("Reason")
            table.add_column("Status", justify="center")

            for evt in events:
                ts = evt.get("timestamp", "")
                ev_type = evt.get("event_type", "")
                comp = evt.get("component_name", "")
                bytes_chg = evt.get("bytes_changed", 0)
                reason = evt.get("reason", "")
                success = evt.get("success", True)

                # Format bytes change
                if bytes_chg >= 0:
                    change_str = f"+{bytes_chg / 1024**2:.1f} MB"
                else:
                    change_str = f"{bytes_chg / 1024**2:.1f} MB"

                status = "[green]OK[/green]" if success else "[red]FAIL[/red]"

                # Color event type
                ev_display = ev_type
                if ev_type == "allocate":
                    ev_display = f"[blue]{ev_type}[/blue]"
                elif ev_type == "preemption":
                    ev_display = f"[yellow]{ev_type}[/yellow]"
                elif ev_type == "evict":
                    ev_display = f"[red]{ev_type}[/red]"
                elif ev_type == "rebalance":
                    ev_display = f"[magenta]{ev_type}[/magenta]"
                elif ev_type == "runtime_adjust":
                    ev_display = f"[cyan]{ev_type}[/cyan]"

                table.add_row(
                    ts.split(".")[0] if "." in ts else ts,
                    ev_display,
                    comp,
                    change_str,
                    reason[:30],
                    status
                )

            console.print(table)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start' (or check --socket path).[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


# Daemon commands
@daemon_app.command("start")
def daemon_start(
    port: int = typer.Option(8080, "--port", "-p", help="HTTP API port (not yet implemented)"),
    socket_path: Optional[str] = socket_option(),
    daemonize: bool = typer.Option(False, "--daemon/--foreground", help="Run as background daemon (default: foreground)"),
    memory_log: bool = typer.Option(False, "--memory-log/--no-memory-log", help="Enable memory capacity logging"),
    memory_log_interval: float = typer.Option(5.0, "--memory-log-interval", help="Memory log polling interval in seconds"),
    memory_log_path: Optional[str] = typer.Option(None, "--memory-log-path", help="Path for memory stats JSONL file (default: $GMM_MEMORY_LOG_PATH or /tmp/gmm/memory_stats.jsonl)"),
    serving_log: bool = typer.Option(False, "--serving-log/--no-serving-log", help="Enable serving stats logging to JSONL"),
    serving_log_path: Optional[str] = typer.Option(None, "--serving-log-path", help="Path for serving stats JSONL file (default: $GMM_SERVING_LOG_PATH or /tmp/gmm/serving_stats.jsonl)"),
    serving_sample_interval: float = typer.Option(1.0, "--serving-sample-interval", help="Serving stats sampling interval in seconds"),
    observability_idle_pause: float = typer.Option(
        5.0,
        "--observability-idle-pause",
        help=(
            "Pause periodic memory/serving JSONL writes for components that "
            "show no arrivals/completions/pending work for this many seconds "
            "(0 disables the gate)."
        ),
    ),
    runtime_scaling_strategy: str = typer.Option(
        "none",
        "--runtime-scaling-strategy",
        help="Runtime scaling strategy (none, gradual, shadow-price, shadow-price-v1, cost-aware-gmm)",
    ),
    runtime_scaling_param: Optional[List[str]] = typer.Option(
        None,
        "--runtime-scaling-param",
        help="Runtime scaling strategy parameter as KEY=VALUE; may be repeated",
    ),
):
    """Start the GMM Manager daemon."""
    from ..logging import setup_gmm_logging
    from ..server.daemon import DaemonConfig, GMMDaemon

    setup_gmm_logging()

    # Set environment variable for child processes
    actual_socket = socket_path or DEFAULT_SOCKET_PATH
    os.environ["GMM_SOCKET"] = actual_socket

    runtime_params = parse_runtime_scaling_params(runtime_scaling_param)

    config = DaemonConfig(
        http_port=port,
        unix_socket_path=actual_socket,
        enable_http=False,  # HTTP not yet implemented
        enable_unix_socket=True,
        enable_memory_log=memory_log,
        memory_log_interval=memory_log_interval,
        memory_log_path=memory_log_path or "",
        enable_serving_log=serving_log,
        serving_log_path=serving_log_path or "",
        serving_sample_interval=serving_sample_interval,
        observability_idle_pause_s=observability_idle_pause,
        runtime_scaling_strategy=runtime_scaling_strategy,
        runtime_scaling_params=runtime_params,
    )

    daemon = GMMDaemon(config)

    if daemonize:
        console.print("[yellow]Background daemon mode not yet implemented. Running in foreground...[/yellow]")
        # TODO: Implement proper daemonization using python-daemon or similar

    if memory_log:
        from ..monitoring.memory_logger import resolve_memory_log_path
        resolved_mem_path = resolve_memory_log_path(memory_log_path)
        console.print(f"[cyan]Memory logging enabled[/cyan]")
        console.print(f"  Log path: {resolved_mem_path}")
        console.print(f"  Sample interval: {memory_log_interval}s")

    if serving_log:
        from ..monitoring.serving_logger import resolve_serving_log_path
        resolved_path = resolve_serving_log_path(serving_log_path)
        console.print(f"[cyan]Serving stats logging enabled[/cyan]")
        console.print(f"  Log path: {resolved_path}")
        console.print(f"  Sample interval: {serving_sample_interval}s")

    if runtime_scaling_strategy.lower() != "none":
        console.print(f"[cyan]Runtime scaling enabled[/cyan]")
        console.print(f"  Strategy: {runtime_scaling_strategy}")
        if runtime_params:
            console.print(f"  Params:   {runtime_params}")

    try:
        console.print(f"[green]Starting GMM daemon...[/green]")
        console.print(f"Socket: {actual_socket}")
        asyncio.run(daemon.start())
    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down daemon...[/yellow]")
        asyncio.run(daemon.stop())


@daemon_app.command("stop")
def daemon_stop(
    socket_path: Optional[str] = socket_option(),
):
    """Stop the GMM Manager daemon."""
    try:
        client = GMMClient(socket_path=get_socket_path(socket_path))

        # Send shutdown request
        try:
            # Try graceful shutdown via RPC
            client._send_request("shutdown", {})
        except (ConnectionError, TimeoutError):
            # Daemon might already be stopped or not responding
            console.print("[yellow]Daemon is not responding (may already be stopped)[/yellow]")
            raise typer.Exit(0)

        console.print("[green]Daemon stop request sent[/green]")

    except ConnectionError:
        console.print("[yellow]Daemon is not running[/yellow]")
        raise typer.Exit(0)
    except Exception as e:
        console.print(f"[red]Error stopping daemon: {e}[/red]")
        raise typer.Exit(1)


@daemon_app.command("redirect-logs")
def daemon_redirect_logs(
    memory_log_path: Optional[str] = typer.Option(None, "--memory-log-path", help="New memory stats JSONL path"),
    serving_log_path: Optional[str] = typer.Option(None, "--serving-log-path", help="New serving stats JSONL path"),
    memory_log_interval: float = typer.Option(5.0, "--memory-log-interval", help="Memory log polling interval if monitoring must be started"),
    serving_sample_interval: float = typer.Option(1.0, "--serving-sample-interval", help="Serving log sample interval if monitoring must be started"),
    socket_path: Optional[str] = socket_option(),
):
    """Redirect daemon observability JSONL logs without restarting."""
    if not memory_log_path and not serving_log_path:
        console.print("[red]At least one of --memory-log-path or --serving-log-path is required[/red]")
        raise typer.Exit(1)

    try:
        client = GMMClient(socket_path=get_socket_path(socket_path))
        result = client.redirect_observability_logs(
            memory_log_path=memory_log_path,
            serving_log_path=serving_log_path,
            memory_log_interval=memory_log_interval,
            serving_sample_interval=serving_sample_interval,
        )
        console.print("[green]GMM observability logs redirected[/green]")
        if result.get("memory_log_path"):
            console.print(f"  Memory log: {result['memory_log_path']}")
        if result.get("serving_log_path"):
            console.print(f"  Serving log: {result['serving_log_path']}")
    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start' (or check --socket path).[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@daemon_app.command("status")
def daemon_status(
    socket_path: Optional[str] = socket_option(),
):
    """Show daemon status."""
    try:
        client = GMMClient(socket_path=get_socket_path(socket_path))
        status = client.daemon_status()

        table = Table(title="GMM Daemon Status")
        table.add_column("Property", style="cyan")
        table.add_column("Value")

        table.add_row("Status", "[green]Running[/green]" if status.get("running") else "[red]Not running[/red]")
        table.add_row("Components", str(status.get("components", 0)))
        table.add_row("Total GPU Memory", f"{status.get('total_memory', 0) // 1024**3} GB")

        console.print(table)

    except ConnectionError:
        console.print("[yellow]Daemon is not running[/yellow]")
        console.print(f"Socket path: {get_socket_path(socket_path)}")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


# Faiss commands
@faiss_app.command("pool-list")
def faiss_pool_list(
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
):
    """List all Faiss GPU memory pools."""
    try:
        import glob

        pools = []
        pool_paths = glob.glob("/dev/shm/faiss_gpu_pool_ctrl_*")

        for pool_path in sorted(pool_paths):
            try:
                dev_id_str = pool_path.split("_")[-1]
                dev_id = int(dev_id_str)
                pools.append({"device_id": dev_id, "path": pool_path})
            except (ValueError, IndexError):
                continue

        if json_output:
            import json
            console.print(json.dumps(pools, indent=2))
        else:
            if not pools:
                console.print("[yellow]No Faiss GPU pools found[/yellow]")
                return

            table = Table(title="Faiss GPU Pools")
            table.add_column("Device ID", style="cyan")
            table.add_column("Path")

            for pool in pools:
                table.add_row(str(pool["device_id"]), pool["path"])

            console.print(table)

    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@faiss_app.command("resize")
def faiss_resize(
    component: str = typer.Argument(..., help="Component name"),
    size: str = typer.Argument(..., help="New size (e.g., 16GB)"),
    socket_path: Optional[str] = socket_option(),
):
    """Resize Faiss GPU memory pool (delegates to set-budget).

    Writes the new budget to Faiss MemInfo SHM. The C++ pollLoop detects
    the change and performs expand/shrink asynchronously. Returns when
    the resize converges or timeout (2s).
    """
    try:
        client = get_client(socket_path)

        size_upper = size.upper()
        multipliers = {
            "TB": 1024**4, "T": 1024**4,
            "GB": 1024**3, "G": 1024**3,
            "MB": 1024**2, "M": 1024**2,
            "KB": 1024, "K": 1024,
            "B": 1,
        }
        budget_bytes = 0
        for suffix in sorted(multipliers.keys(), key=len, reverse=True):
            if size_upper.endswith(suffix):
                budget_bytes = int(size_upper[: -len(suffix)]) * multipliers[suffix]
                break
        else:
            budget_bytes = int(size)

        result = client.set_memory_budget(
            component=component,
            budget_bytes=budget_bytes,
        )

        if result.get("success"):
            if result.get("converged", True):
                console.print(f"[green]Resized {component} to {size}[/green]")
            else:
                console.print(
                    f"[yellow]Budget written: {component} = {size} "
                    f"(shrink in progress, may take a few seconds)[/yellow]"
                )
        else:
            console.print(f"[red]Failed to resize {component}[/red]")
            raise typer.Exit(1)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start'.[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


# KVCached commands
@kvcached_app.command("resize")
def kvcached_resize(
    component: str = typer.Argument(..., help="Component name"),
    size: str = typer.Argument(..., help="New size (e.g., 32GB)"),
    socket_path: Optional[str] = socket_option(),
):
    """Resize KVCached memory pool (delegates to set-budget)."""
    try:
        client = get_client(socket_path)

        size_upper = size.upper()
        multipliers = {
            "TB": 1024**4, "T": 1024**4,
            "GB": 1024**3, "G": 1024**3,
            "MB": 1024**2, "M": 1024**2,
            "KB": 1024, "K": 1024,
            "B": 1,
        }
        budget_bytes = 0
        for suffix in sorted(multipliers.keys(), key=len, reverse=True):
            if size_upper.endswith(suffix):
                budget_bytes = int(size_upper[: -len(suffix)]) * multipliers[suffix]
                break
        else:
            budget_bytes = int(size)

        result = client.set_memory_budget(
            component=component,
            budget_bytes=budget_bytes,
        )

        if result.get("success"):
            if result.get("converged", True):
                console.print(f"[green]Resized {component} to {size}[/green]")
            else:
                console.print(
                    f"[yellow]Budget written: {component} = {size} "
                    f"(shrink in progress, may take a few seconds)[/yellow]"
                )
        else:
            console.print(f"[red]Failed to resize {component}[/red]")
            raise typer.Exit(1)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start'.[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


# Serving commands
@serving_app.command("info")
def serving_info(
    name: str = typer.Argument(..., help="Component name"),
    watch: bool = typer.Option(False, "--watch", "-w", help="Watch mode (auto-refresh)"),
    interval: int = typer.Option(2, "--interval", "-i", help="Refresh interval in seconds"),
    socket_path: Optional[str] = socket_option(),
):
    """Show serving performance stats for a component."""
    try:
        client = get_client(socket_path)

        if watch:
            with Live(console=console, refresh_per_second=1 / interval) as live:
                while True:
                    try:
                        info = client.get_serving_info(name)
                        # Build a simple table for live view
                        table = Table(title=f"Serving: {name}")
                        table.add_column("Field", style="cyan")
                        table.add_column("Value")
                        table.add_row("Enabled", str(info.get("serving_enabled", 0)))
                        table.add_row("Active", str(info.get("is_active", False)))
                        table.add_row("Arrivals", str(info.get("arrival_count", 0)))
                        table.add_row("Completions", str(info.get("completion_count", 0)))
                        table.add_row("In-flight", str(info.get("in_flight_count", 0)))
                        table.add_row("Pending", str(info.get("pending_count", 0)))
                        table.add_row("Batches", str(info.get("batch_count", 0)))
                        lat_us = info.get("last_batch_latency_us", 0)
                        lat_ms = f"{lat_us / 1000:.1f}ms" if lat_us > 0 else "-"
                        table.add_row("Latency", lat_ms)
                        live.update(table)
                    except Exception as e:
                        live.update(console.render_str(f"[red]Error: {e}[/red]"))
                    import time
                    time.sleep(interval)
        else:
            info = client.get_serving_info(name)
            from ..types import ServingInfo
            serving = ServingInfo(
                serving_enabled=info.get("serving_enabled", 0),
                sample_interval_ms=info.get("sample_interval_ms", 0),
                arrival_count=info.get("arrival_count", 0),
                completion_count=info.get("completion_count", 0),
                pending_count=info.get("pending_count", 0),
                batch_count=info.get("batch_count", 0),
                last_batch_latency_us=info.get("last_batch_latency_us", 0),
                last_update_ts_us=info.get("last_update_ts_us", 0),
            )
            console.print(format_serving_info(serving, name))

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start'.[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@serving_app.command("summary")
def serving_summary(
    socket_path: Optional[str] = socket_option(),
):
    """Show serving performance summary for all components."""
    try:
        client = get_client(socket_path)
        all_info = client.get_all_serving_info()

        if not all_info:
            console.print("[yellow]No components registered[/yellow]")
            return

        # Build summary with rate info from history if available
        table = Table(
            title="Serving Performance Summary",
            show_header=True,
            header_style="bold magenta",
        )
        table.add_column("Component", style="cyan", no_wrap=True)
        table.add_column("Active", justify="center")
        table.add_column("Arrivals", justify="right")
        table.add_column("Completions", justify="right")
        table.add_column("In-flight", justify="right")
        table.add_column("Latency", justify="right")

        for name, info in all_info.items():
            is_active = info.get("is_active", False)
            active_str = "[green]Yes[/green]" if is_active else "[dim]No[/dim]"
            lat_us = info.get("last_batch_latency_us", 0)
            lat_str = f"{lat_us / 1000:.1f}ms" if lat_us > 0 else "-"
            table.add_row(
                name,
                active_str,
                str(info.get("arrival_count", 0)),
                str(info.get("completion_count", 0)),
                str(info.get("in_flight_count", 0)),
                lat_str,
            )

        console.print(table)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start'.[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@serving_app.command("enable")
def serving_enable(
    name: str = typer.Argument(..., help="Component name"),
    sample_interval: int = typer.Option(0, "--interval", "-i", help="Min sample interval in ms (0=every loop)"),
    socket_path: Optional[str] = socket_option(),
):
    """Enable serving stats collection for a component."""
    try:
        client = get_client(socket_path)
        result = client.set_serving_control(
            component=name, enabled=True, sample_interval_ms=sample_interval,
        )
        if result.get("success"):
            console.print(f"[green]Serving stats enabled for '{name}'[/green]")
            if sample_interval > 0:
                console.print(f"  Sample interval: {sample_interval}ms")
        else:
            console.print(f"[red]Failed to enable serving stats for '{name}'[/red]")
            raise typer.Exit(1)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start'.[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@serving_app.command("disable")
def serving_disable(
    name: str = typer.Argument(..., help="Component name"),
    socket_path: Optional[str] = socket_option(),
):
    """Disable serving stats collection for a component."""
    try:
        client = get_client(socket_path)
        result = client.set_serving_control(component=name, enabled=False)
        if result.get("success"):
            console.print(f"[green]Serving stats disabled for '{name}'[/green]")
        else:
            console.print(f"[red]Failed to disable serving stats for '{name}'[/red]")
            raise typer.Exit(1)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start'.[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@serving_app.command("history")
def serving_history(
    name: str = typer.Argument(..., help="Component name"),
    since: Optional[str] = typer.Option(None, "--since", help="ISO datetime filter"),
    limit: int = typer.Option(50, "--limit", "-n", help="Maximum number of snapshots"),
    socket_path: Optional[str] = socket_option(),
):
    """Show serving stats history for a component."""
    try:
        client = get_client(socket_path)

        params: Dict[str, Any] = {"component": name, "limit": limit}
        if since:
            params["since"] = since

        history = client.get_serving_history(
            component=name,
            since=since,
            limit=limit,
        )

        if not history:
            console.print(f"[yellow]No serving history for component '{name}'[/yellow]")
            return

        table = Table(title=f"Serving History: {name}")
        table.add_column("Timestamp", style="cyan")
        table.add_column("Arr/s", justify="right")
        table.add_column("Thr/s", justify="right")
        table.add_column("Batch/s", justify="right")
        table.add_column("Latency", justify="right")
        table.add_column("Pending", justify="right")

        for snap in history:
            ts = snap.get("timestamp", "")
            if "." in ts:
                ts = ts.split(".")[0]
            lat_us = snap.get("avg_batch_latency_us", 0)
            lat_str = f"{lat_us / 1000:.1f}ms" if lat_us > 0 else "-"
            table.add_row(
                ts,
                f"{snap.get('arrival_rate_rps', 0):.1f}",
                f"{snap.get('throughput_rps', 0):.1f}",
                f"{snap.get('batch_rate_bps', 0):.1f}",
                lat_str,
                str(snap.get("pending_count", 0)),
            )

        console.print(table)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start'.[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@serving_app.command("export")
def serving_export(
    name: str = typer.Argument(..., help="Component name"),
    output: str = typer.Option(..., "--output", "-o", help="Output file path"),
    format: str = typer.Option("jsonl", "--format", "-f", help="Output format (jsonl, csv)"),
    since: Optional[str] = typer.Option(None, "--since", help="ISO datetime filter"),
    limit: int = typer.Option(10000, "--limit", "-n", help="Maximum number of snapshots"),
    socket_path: Optional[str] = socket_option(),
):
    """Export serving stats history to a file."""
    try:
        client = get_client(socket_path)

        history = client.get_serving_history(
            component=name,
            since=since,
            limit=limit,
        )

        if not history:
            console.print(f"[yellow]No serving history for component '{name}'[/yellow]")
            raise typer.Exit(0)

        if format == "jsonl":
            import json
            with open(output, "w", encoding="utf-8") as f:
                for snap in history:
                    f.write(json.dumps(snap, default=str) + "\n")
        elif format == "csv":
            import csv
            if history:
                fieldnames = list(history[0].keys())
                with open(output, "w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(history)
        else:
            console.print(f"[red]Unsupported format: {format}. Use jsonl or csv.[/red]")
            raise typer.Exit(1)

        console.print(f"[green]Exported {len(history)} records to {output}[/green]")

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start'.[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


# =============================================================================
# Runtime scaling commands
# =============================================================================

@runtime_scaling_app.command("status")
def runtime_scaling_status(
    json_output: bool = typer.Option(False, "--json", help="Output as JSON"),
    socket_path: Optional[str] = socket_option(),
):
    """Show runtime scaling strategy state."""
    try:
        client = get_client(socket_path)
        state = client.get_runtime_scaling_state()

        if json_output:
            import json
            console.print(json.dumps(state, indent=2, default=str))
            return

        if not state.get("enabled"):
            console.print("[yellow]Runtime scaling is disabled[/yellow]")
            console.print(
                "  Re-launch the daemon with --runtime-scaling-strategy to activate."
            )
            return

        table = Table(title="Runtime Scaling State")
        table.add_column("Field", style="cyan")
        table.add_column("Value")
        table.add_row("strategy", str(state.get("strategy") or ""))
        table.add_row("running", str(state.get("running")))
        for key, value in (state.get("config") or {}).items():
            table.add_row(f"config.{key}", str(value))
        for key, value in (state.get("state") or {}).items():
            table.add_row(f"state.{key}", str(value))
        console.print(table)

    except ConnectionError:
        console.print(f"[red]Daemon not running. Start it with 'gmm daemon start'.[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
