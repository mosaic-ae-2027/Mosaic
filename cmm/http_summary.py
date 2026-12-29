"""Small transport adapter for CMM aggregate-summary endpoints."""

from __future__ import annotations

from typing import Any, Mapping


class CMMHttpSummaryError(RuntimeError):
    pass


class CMMHttpSummaryReader:
    """Read one component-neutral JSON summary over TCP HTTP or a UDS."""

    def __init__(
        self,
        base_url: str,
        path: str,
        *,
        timeout_seconds: float = 2.0,
        trust_env: bool = False,
    ):
        import httpx

        raw = str(base_url).strip()
        if not raw:
            raise ValueError("CMM summary base URL is empty")
        if not str(path).startswith("/"):
            raise ValueError("CMM summary path must be absolute")
        if raw.startswith("unix:"):
            transport = httpx.HTTPTransport(uds=raw[len("unix:") :])
            self._client = httpx.Client(
                transport=transport,
                base_url="http://component",
                timeout=float(timeout_seconds),
                trust_env=bool(trust_env),
            )
        else:
            self._client = httpx.Client(
                base_url=raw.rstrip("/"),
                timeout=float(timeout_seconds),
                trust_env=bool(trust_env),
            )
        self._path = str(path)

    def __call__(self) -> Mapping[str, Any]:
        try:
            response = self._client.get(self._path)
            response.raise_for_status()
            value = response.json()
        except Exception as exc:
            raise CMMHttpSummaryError(
                f"CMM summary request failed at {self._path}: {exc}"
            ) from exc
        if not isinstance(value, Mapping):
            raise CMMHttpSummaryError("CMM summary response is not an object")
        return value

    def close(self) -> None:
        self._client.close()


class CMMHttpReadinessProbe:
    """Read one component-owned strong-readiness bit over HTTP or UDS."""

    def __init__(
        self,
        base_url: str,
        path: str,
        *,
        timeout_seconds: float = 2.0,
        trust_env: bool = False,
    ) -> None:
        import httpx

        raw = str(base_url).strip()
        if not raw:
            raise ValueError("CMM readiness base URL is empty")
        if not str(path).startswith("/"):
            raise ValueError("CMM readiness path must be absolute")
        if raw.startswith("unix:"):
            transport = httpx.HTTPTransport(uds=raw[len("unix:") :])
            self._client = httpx.Client(
                transport=transport,
                base_url="http://component",
                timeout=float(timeout_seconds),
                trust_env=bool(trust_env),
            )
        else:
            self._client = httpx.Client(
                base_url=raw.rstrip("/"),
                timeout=float(timeout_seconds),
                trust_env=bool(trust_env),
            )
        self._path = str(path)

    def __call__(self, target_budget_bytes: int) -> bool:
        try:
            response = self._client.get(
                self._path,
                params={"target_budget_bytes": int(target_budget_bytes)},
            )
            response.raise_for_status()
            value = response.json()
        except Exception as exc:
            raise CMMHttpSummaryError(
                f"CMM readiness request failed at {self._path}: {exc}"
            ) from exc
        if not isinstance(value, Mapping) or not isinstance(
            value.get("strong_ready"), bool
        ):
            raise CMMHttpSummaryError("CMM readiness response is malformed")
        return bool(value["strong_ready"])

    def close(self) -> None:
        self._client.close()
