"""
CLI client for communicating with GMM daemon.

Provides JSON-RPC communication over Unix sockets.
"""

import json
import socket
from typing import Any, Dict, Optional

DEFAULT_SOCKET_PATH = "/tmp/gmm/gmm.sock"


class GMMClient:
    """CLI client for communicating with GMM daemon."""

    def __init__(self, socket_path: str = DEFAULT_SOCKET_PATH):
        self._socket_path = socket_path

    def _send_request(self, method: str, params: Dict[str, Any], *, timeout_seconds: float = 30.0) -> Dict[str, Any]:
        """Send JSON-RPC request to daemon via Unix socket.

        Args:
            method: RPC method name
            params: Method parameters

        Returns:
            Response dictionary

        Raises:
            ConnectionError: If cannot connect to daemon
            TimeoutError: If request times out
        """
        request = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
            "id": 1
        }

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout_seconds)
            sock.connect(self._socket_path)

            # Send request
            data = json.dumps(request).encode()
            sock.sendall(len(data).to_bytes(4, 'big') + data)

            # Receive response
            length_bytes = b""
            while len(length_bytes) < 4:
                chunk = sock.recv(4 - len(length_bytes))
                if not chunk:
                    raise ConnectionError("Daemon closed connection while reading header")
                length_bytes += chunk

            length = int.from_bytes(length_bytes, 'big')
            response_data = b""
            while len(response_data) < length:
                chunk = sock.recv(length - len(response_data))
                if not chunk:
                    raise ConnectionError("Connection closed while reading")
                response_data += chunk

            response = json.loads(response_data.decode())

            if "error" in response:
                raise RuntimeError(response["error"].get("message", "Unknown error"))

            return response.get("result", {})

        except socket.timeout as e:
            raise TimeoutError("Request to daemon timed out") from e
        except (FileNotFoundError, OSError) as e:
            if isinstance(e, FileNotFoundError) or "No such file" in str(e):
                raise ConnectionError(f"Daemon not running - socket not found: {self._socket_path}")
            raise ConnectionError(f"Cannot connect to daemon: {e}")
        finally:
            sock.close()

    def register_component(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Register component via daemon.

        Args:
            spec: Component specification dict

        Returns:
            Component handle dict
        """
        return self._send_request("register_component", {"spec": spec})

    def unregister_component(self, name: str, force: bool = False) -> None:
        """Unregister component via daemon.

        Args:
            name: Component name
            force: Force unregister
        """
        self._send_request("unregister_component", {
            "name": name,
            "force": force
        })

    def list_components(self, filter_type: Optional[str] = None) -> list:
        """List registered components.

        Args:
            filter_type: Optional type filter

        Returns:
            List of component dicts
        """
        return self._send_request("list_components", {
            "filter_type": filter_type
        })

    def get_component_status(self, name: str) -> Dict[str, Any]:
        """Get component status.

        Args:
            name: Component name

        Returns:
            Status dict
        """
        return self._send_request("get_component_status", {"name": name})

    def get_memory_stats(self, component: Optional[str] = None) -> Dict[str, Any]:
        """Get memory statistics.

        Args:
            component: Optional component name (None for system-wide)

        Returns:
            Memory stats dict
        """
        return self._send_request("get_memory_stats", {
            "component": component
        })

    # NOTE: Replaced allocate_memory with set_memory_budget
    def set_memory_budget(
        self, component: str, budget_bytes: int, *, operation_id: Optional[str] = None,
        retry_failed: bool = False,
    ) -> Dict[str, Any]:
        params = {"component": component, "budget_bytes": int(budget_bytes)}
        if operation_id is not None:
            params.update(operation_id=str(operation_id), retry_failed=bool(retry_failed))
        # Native prepare + capacity + effect completion may exceed the 30 s
        # timeout suitable for read-only RPCs. Response loss remains queryable.
        return self._send_request("set_memory_budget", params, timeout_seconds=600.0)

    def get_budget_operation(self, component: str, operation_id: str) -> Dict[str, Any]:
        return self._send_request("get_budget_operation", {
            "component": component, "operation_id": operation_id,
        }, timeout_seconds=600.0)

    def redirect_observability_logs(
        self,
        memory_log_path: Optional[str] = None,
        serving_log_path: Optional[str] = None,
        memory_log_interval: float = 5.0,
        serving_sample_interval: float = 1.0,
    ) -> Dict[str, Any]:
        """Redirect daemon memory/serving observability JSONL log paths."""
        return self._send_request("redirect_observability_logs", {
            "memory_log_path": memory_log_path or "",
            "serving_log_path": serving_log_path or "",
            "memory_log_interval": memory_log_interval,
            "serving_sample_interval": serving_sample_interval,
        })

    def check_policy_violations(self, component: Optional[str] = None) -> list:
        """Check for policy violations.

        Args:
            component: Optional component name

        Returns:
            List of violation dicts
        """
        return self._send_request("check_policy_violations", {
            "component": component
        })

    def daemon_status(self) -> Dict[str, Any]:
        """Get daemon status.
        
        Returns:
            Daemon status dict
        """
        return self._send_request("daemon_status", {})

    # NOTE: Updated for strategy-based rebalance
    def rebalance(
        self,
        strategy: str = "cooperative",
        dry_run: bool = False,
        respect_bounds: bool = False,
        # Legacy params (forwarded for compat)
        trigger_type: str = None,
        threshold_utilization: Optional[float] = None,
        affected_components: Optional[list] = None,
    ) -> Dict[str, Any]:
        """Trigger memory rebalance via daemon.

        Args:
            strategy: Strategy name ("cooperative", "priority", "proportional")
            dry_run: If True, only plan without executing
            respect_bounds: If True, only write SHM for components whose
                current budget is outside ``[min_guarantee, max_limit]``.

        Returns:
            Rebalance result dict with targets
        """
        params: Dict[str, Any] = {
            "strategy": strategy,
            "dry_run": dry_run,
            "respect_bounds": respect_bounds,
        }
        return self._send_request("rebalance", params)

    def get_resource_summary(self) -> Dict[str, Any]:
        """Get current resource capacity summary.

        Returns:
            Dictionary mapping component name to summary dict
        """
        return self._send_request("get_resource_summary", {})

    def get_capacity_history(
        self,
        component: str,
        since: Optional[Any] = None,
        limit: Optional[int] = None
    ) -> list:
        """Get memory capacity history for a component.

        Args:
            component: Component name
            since: Optional datetime filter
            limit: Maximum number of snapshots

        Returns:
            List of MemorySnapshot dicts
        """
        params: Dict[str, Any] = {"component": component}
        if since is not None:
            params["since"] = since.isoformat() if hasattr(since, "isoformat") else str(since)
        if limit is not None:
            params["limit"] = limit
        return self._send_request("get_capacity_history", params)

    def get_scaling_log(
        self,
        event_type: Optional[str] = None,
        component_name: Optional[str] = None,
        since: Optional[Any] = None,
        limit: Optional[int] = None
    ) -> list:
        """Get scaling event log.

        Args:
            event_type: Optional event type filter
            component_name: Optional component name filter
            since: Optional datetime filter
            limit: Maximum number of events

        Returns:
            List of ScalingEvent dicts
        """
        params: Dict[str, Any] = {}
        if event_type is not None:
            params["event_type"] = event_type
        if component_name is not None:
            params["component_name"] = component_name
        if since is not None:
            params["since"] = since.isoformat() if hasattr(since, "isoformat") else str(since)
        if limit is not None:
            params["limit"] = limit
        return self._send_request("get_scaling_log", params)

    # =========================================================================
    # ServingInfo methods
    # =========================================================================

    def get_serving_info(self, component: str) -> Dict[str, Any]:
        """Get serving performance info for a component.

        Args:
            component: Component name

        Returns:
            Serving info dict
        """
        return self._send_request("get_serving_info", {"component": component})

    def get_budget_domain(self, component: str) -> Dict[str, Any]:
        """Get one CMM's component-neutral feasible byte domain."""

        return self._send_request("get_budget_domain", {"component": component})

    def get_all_serving_info(self) -> Dict[str, Any]:
        """Get serving performance info for all components.

        Returns:
            Dict mapping component name to serving info dict
        """
        return self._send_request("get_all_serving_info", {})

    def set_serving_control(
        self,
        component: str,
        enabled: bool = True,
        sample_interval_ms: int = 0,
    ) -> Dict[str, Any]:
        """Set serving stats collection control for a component.

        Args:
            component: Component name
            enabled: Whether to enable serving stats collection
            sample_interval_ms: Min interval between SHM updates

        Returns:
            Result dict
        """
        return self._send_request("set_serving_control", {
            "component": component,
            "enabled": enabled,
            "sample_interval_ms": sample_interval_ms,
        })

    def get_serving_history(
        self,
        component: str,
        since: Optional[Any] = None,
        limit: Optional[int] = None,
    ) -> list:
        """Get serving stats history for a component.

        Args:
            component: Component name
            since: Optional datetime filter
            limit: Maximum number of snapshots

        Returns:
            List of serving snapshot dicts
        """
        params: Dict[str, Any] = {"component": component}
        if since is not None:
            params["since"] = since.isoformat() if hasattr(since, "isoformat") else str(since)
        if limit is not None:
            params["limit"] = limit
        return self._send_request("get_serving_history", params)

    # =========================================================================
    # Runtime scaling
    # =========================================================================

    def get_runtime_scaling_state(self) -> Dict[str, Any]:
        """Query current runtime scaling service state."""
        return self._send_request("get_runtime_scaling_state", {})
