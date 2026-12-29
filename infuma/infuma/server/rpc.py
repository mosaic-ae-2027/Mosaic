"""
JSON-RPC server for daemon communication.

NOTE: Updated for budget-based API. Removed _allocate_memory.
Added _set_memory_budget. Rewrote _rebalance for new strategy-based API.
"""

import asyncio
import json
from typing import Any, Callable, Dict

from .. import InfUMAManager
from ..exceptions import InfUMAError


class JSONRPCServer:
    """JSON-RPC server for daemon CLI communication."""

    def __init__(self, manager: InfUMAManager, shutdown_callback: Callable = None):
        self._manager = manager
        self._shutdown_callback = shutdown_callback
        # NOTE: Removed allocate_memory, added set_memory_budget
        self._methods: Dict[str, Callable] = {
            "register_component": self._register_component,
            "unregister_component": self._unregister_component,
            "list_components": self._list_components,
            "get_component_status": self._get_component_status,
            "get_memory_stats": self._get_memory_stats,
            "set_memory_budget": self._set_memory_budget,
            "check_policy_violations": self._check_policy_violations,
            "daemon_status": self._daemon_status,
            "shutdown": self._shutdown,
            "rebalance": self._rebalance,
            "get_resource_summary": self._get_resource_summary,
            "get_capacity_history": self._get_capacity_history,
            "get_scaling_log": self._get_scaling_log,
            "get_serving_info": self._get_serving_info,
            "get_all_serving_info": self._get_all_serving_info,
            "set_serving_control": self._set_serving_control,
            "get_serving_history": self._get_serving_history,
            "redirect_observability_logs": self._redirect_observability_logs,
            "get_runtime_scaling_state": self._get_runtime_scaling_state,
        }

    async def handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter
    ) -> None:
        """Handle a client connection."""
        try:
            while True:
                length_bytes = await reader.readexactly(4)
                if not length_bytes:
                    break

                length = int.from_bytes(length_bytes, 'big')
                data = await reader.readexactly(length)
                request = json.loads(data.decode())

                response = self._handle_request(request)

                response_data = json.dumps(response).encode()
                writer.write(len(response_data).to_bytes(4, 'big') + response_data)
                await writer.drain()

        except asyncio.IncompleteReadError:
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    def _handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handle a JSON-RPC request."""
        request_id = request.get("id")
        method_name = request.get("method")
        params = request.get("params", {})

        if method_name not in self._methods:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32601,
                    "message": f"Method not found: {method_name}"
                }
            }

        try:
            result = self._methods[method_name](**params)
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": result
            }
        except InfUMAError as e:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32000,
                    "message": e.message,
                    "data": e.details
                }
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32603,
                    "message": str(e)
                }
            }

    def _register_component(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Register a component."""
        from ..types import ComponentType, MemoryConfig, PriorityTier

        mem_config_dict = spec["memory_config"].copy()
        priority_value = mem_config_dict.get("priority_tier")
        if isinstance(priority_value, int):
            mem_config_dict["priority_tier"] = PriorityTier(priority_value)
        elif isinstance(priority_value, str):
            mem_config_dict["priority_tier"] = PriorityTier[priority_value.upper()]

        handle = self._manager.register(
            name=spec["name"],
            component_type=ComponentType(spec["type"]),
            ipc_config=self._dict_to_ipc_config(spec["ipc_config"]),
            memory_config=MemoryConfig(**mem_config_dict)
        )

        return {
            "name": handle.name,
            "type": handle.component_type.value
        }

    def _unregister_component(self, name: str, force: bool = False) -> None:
        """Unregister a component."""
        self._manager.unregister(name, force=force)

    def _list_components(self, filter_type: str = None) -> list:
        """List registered components."""
        from ..types import ComponentType

        comp_type = ComponentType(filter_type) if filter_type else None
        handles = self._manager.list_components(comp_type)

        return [
            {
                "name": h.name,
                "type": h.component_type.value,
                "priority": h.memory_config.priority_tier.name,
                "min_guarantee": h.memory_config.min_guarantee,
                "max_limit": h.memory_config.max_limit,
            }
            for h in handles
        ]

    def _get_component_status(self, name: str) -> Dict[str, Any]:
        """Get component status."""
        status = self._manager.get_component_status(name)
        return {
            "name": status.name,
            "state": status.state,
            "memory_used": status.memory_used_bytes,
            "memory_total": status.memory_total_bytes,
            "error": status.error_message
        }

    def _get_memory_stats(self, component: str = None) -> Dict[str, Any]:
        """Get memory statistics."""
        stats = self._manager.get_memory_stats(component)
        result = {
            "total_bytes": stats.total_bytes,
            "used_bytes": stats.used_bytes,
            "prealloc_bytes": stats.prealloc_bytes,
            "fixed_bytes": getattr(stats, "fixed_bytes", 0),
            "pinned_bytes": getattr(stats, "pinned_bytes", 0),
            "elastic_budget_bytes": getattr(stats, "elastic_budget_bytes", 0),
            "available_bytes": stats.available_bytes,
            "utilization": stats.utilization
        }
        if component:
            try:
                handle = self._manager.get_component(component)
                getter = getattr(handle.connector, "get_budget_snapshot", None)
                snapshot = getter() if callable(getter) else None
                if snapshot is not None:
                    result.update({
                        "desired_budget_bytes": int(snapshot.desired_budget_bytes),
                        "actual_budget_bytes": int(snapshot.actual_budget_bytes),
                        "per_device_desired_budget_bytes": {
                            str(k): int(v)
                            for k, v in snapshot.per_device_desired.items()
                        },
                        "per_device_actual_budget_bytes": {
                            str(k): int(v)
                            for k, v in snapshot.per_device_actual.items()
                        },
                        "budget_snapshot_source": snapshot.source,
                        "budget_snapshot_ts": snapshot.timestamp.isoformat(),
                    })
            except Exception:
                pass
        return result

    # NOTE: Direct budget-setting RPC endpoint
    def _set_memory_budget(
        self,
        component: str,
        budget_bytes: int
    ) -> Dict[str, Any]:
        """Set memory budget for a component."""
        converged = self._manager.set_component_budget(component, budget_bytes)
        return {
            "success": True,
            "converged": converged,
            "component": component,
            "budget_bytes": budget_bytes
        }

    def _redirect_observability_logs(
        self,
        memory_log_path: str = "",
        serving_log_path: str = "",
        memory_log_interval: float = 5.0,
        serving_sample_interval: float = 1.0,
    ) -> Dict[str, Any]:
        """Redirect memory and serving observability JSONL paths."""
        result = self._manager.redirect_observability_logs(
            memory_log_path=memory_log_path or None,
            serving_log_path=serving_log_path or None,
            memory_log_interval=memory_log_interval,
            serving_sample_interval=serving_sample_interval,
        )
        return {
            "success": True,
            **result,
        }

    def _check_policy_violations(self, component: str = None) -> list:
        """Check for policy violations."""
        violations = self._manager.check_policy_violations(component)
        return [
            {
                "component": v.component_name,
                "type": v.violation_type,
                "severity": v.severity,
                "message": v.message
            }
            for v in violations
        ]

    def _daemon_status(self) -> Dict[str, Any]:
        """Get daemon status."""
        return {
            "running": True,
            "components": len(self._manager.list_components()),
            "total_memory": self._manager.total_gpu_memory
        }

    # NOTE: Rewritten for strategy-based rebalance API
    def _rebalance(
        self,
        strategy: str = "cooperative",
        dry_run: bool = False,
        respect_bounds: bool = False,
        # Legacy params (ignored but accepted for compat)
        trigger: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """Trigger memory rebalancing."""
        from ..policy.strategies import (
            CooperativeStrategy,
            PriorityBasedStrategy,
            ProportionalStrategy,
        )

        strategy_map = {
            "cooperative": CooperativeStrategy,
            "priority": PriorityBasedStrategy,
            "proportional": ProportionalStrategy,
        }

        strategy_name = strategy.lower().strip()
        strategy_cls = strategy_map.get(strategy_name, CooperativeStrategy)
        strategy_obj = strategy_cls()

        targets = self._manager.rebalance(
            strategy=strategy_obj,
            dry_run=dry_run,
            respect_bounds=respect_bounds,
        )

        return {
            "strategy": strategy_name,
            "dry_run": dry_run,
            "respect_bounds": respect_bounds,
            "targets": {name: budget for name, budget in targets.items()},
        }

    def _shutdown(self) -> Dict[str, Any]:
        """Shutdown the daemon."""
        if self._shutdown_callback:
            self._shutdown_callback()
        return {"message": "Shutdown initiated"}

    def _get_resource_summary(self) -> Dict[str, Any]:
        """Get current resource capacity summary."""
        monitor = self._manager.get_resource_monitor()
        return monitor.get_current_summary()

    def _get_capacity_history(
        self,
        component: str,
        since: str = None,
        limit: int = None
    ) -> list:
        """Get memory capacity history for a component."""
        from datetime import datetime

        monitor = self._manager.get_resource_monitor()
        since_dt = None
        if since:
            try:
                since_dt = datetime.fromisoformat(since)
            except ValueError:
                pass

        history = monitor.get_capacity_history(component, since=since_dt)
        if limit:
            history = history[-limit:]

        return [
            {
                "timestamp": s.timestamp.isoformat(),
                "component_name": s.component_name,
                "capacity_bytes": s.capacity_bytes,
                "used_bytes": s.used_bytes,
                "available_bytes": s.available_bytes,
                "utilization": s.utilization,
            }
            for s in history
        ]

    def _get_scaling_log(
        self,
        event_type: str = None,
        component_name: str = None,
        since: str = None,
        limit: int = None
    ) -> list:
        """Get scaling event log."""
        from datetime import datetime

        monitor = self._manager.get_resource_monitor()
        since_dt = None
        if since:
            try:
                since_dt = datetime.fromisoformat(since)
            except ValueError:
                pass

        events = monitor.get_scaling_log(
            event_type=event_type,
            component_name=component_name,
            since=since_dt,
            limit=limit
        )

        return [
            {
                "timestamp": e.timestamp.isoformat(),
                "event_type": e.event_type,
                "component_name": e.component_name,
                "bytes_changed": e.bytes_changed,
                "reason": e.reason,
                "priority": e.priority.name if e.priority else None,
                "success": e.success,
                "error_message": e.error_message,
                "decision_metadata": e.decision_metadata,
            }
            for e in events
        ]

    # =========================================================================
    # ServingInfo RPC methods
    # =========================================================================

    def _get_serving_info(self, component: str) -> Dict[str, Any]:
        """Get serving performance info for a component."""
        info = self._manager.get_serving_info(component)
        return {
            "serving_enabled": info.serving_enabled,
            "sample_interval_ms": info.sample_interval_ms,
            "arrival_count": info.arrival_count,
            "completion_count": info.completion_count,
            "pending_count": info.pending_count,
            "batch_count": info.batch_count,
            "last_batch_latency_us": info.last_batch_latency_us,
            "last_update_ts_us": info.last_update_ts_us,
            "is_active": info.is_active,
            "in_flight_count": info.in_flight_count,
        }

    def _get_all_serving_info(self) -> Dict[str, Any]:
        """Get serving performance info for all components."""
        all_info = self._manager.get_all_serving_info()
        return {
            name: {
                "serving_enabled": info.serving_enabled,
                "sample_interval_ms": info.sample_interval_ms,
                "arrival_count": info.arrival_count,
                "completion_count": info.completion_count,
                "pending_count": info.pending_count,
                "batch_count": info.batch_count,
                "last_batch_latency_us": info.last_batch_latency_us,
                "last_update_ts_us": info.last_update_ts_us,
                "is_active": info.is_active,
                "in_flight_count": info.in_flight_count,
            }
            for name, info in all_info.items()
        }

    def _set_serving_control(
        self,
        component: str,
        enabled: bool = True,
        sample_interval_ms: int = 0,
    ) -> Dict[str, Any]:
        """Set serving stats collection control for a component."""
        success = self._manager.set_serving_control(
            component, enabled=enabled, sample_interval_ms=sample_interval_ms,
        )
        return {
            "success": success,
            "component": component,
            "enabled": enabled,
            "sample_interval_ms": sample_interval_ms,
        }

    def _get_serving_history(
        self,
        component: str,
        since: str = None,
        limit: int = None,
    ) -> list:
        """Get serving stats history for a component."""
        from datetime import datetime

        since_dt = None
        if since:
            try:
                since_dt = datetime.fromisoformat(since)
            except ValueError:
                pass

        history = self._manager.get_serving_history(
            component, since=since_dt, limit=limit,
        )
        return [
            {
                "timestamp": s.timestamp.isoformat(),
                "component_name": s.component_name,
                "arrival_rate_rps": s.arrival_rate_rps,
                "throughput_rps": s.throughput_rps,
                "batch_rate_bps": s.batch_rate_bps,
                "avg_batch_latency_us": s.avg_batch_latency_us,
                "arrival_count": s.arrival_count,
                "completion_count": s.completion_count,
                "pending_count": s.pending_count,
                "batch_count": s.batch_count,
                "last_update_ts_us": s.last_update_ts_us,
            }
            for s in history
        ]

    # =========================================================================
    # Runtime scaling state
    # =========================================================================

    def _get_runtime_scaling_state(self) -> Dict[str, Any]:
        """Return current runtime scaling service state."""
        return self._manager.get_runtime_scaling_state()

    def _dict_to_ipc_config(self, config_dict: Dict[str, Any]) -> Any:
        """Convert dict to IPC config."""
        from ..types import CompositeIpcConfig, ShmIpcConfig, SocketIpcConfig, LLMBackendType

        config_type = config_dict.get("type")

        if config_type == "shm":
            return ShmIpcConfig(**config_dict["params"])
        elif config_type == "socket":
            return SocketIpcConfig(**config_dict["params"])
        elif config_type == "composite":
            params = config_dict["params"].copy()
            if "backend" in params and isinstance(params["backend"], str):
                raw = params["backend"]
                backend_type = None
                for b in LLMBackendType.__members__.values():
                    if b.value.lower() == raw.lower():
                        backend_type = LLMBackendType(b.value)
                        break
                if backend_type is None:
                    raise ValueError(f"Invalid backend: {raw}. Valid: SGLang, vLLM")
                params["backend"] = backend_type
            return CompositeIpcConfig(**params)
        else:
            raise ValueError(f"Unknown IPC config type: {config_type}")
