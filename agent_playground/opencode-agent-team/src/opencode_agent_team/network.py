from __future__ import annotations

import os

LOCAL_NO_PROXY_HOSTS = ("127.0.0.1", "localhost", "host.docker.internal")


def ensure_local_no_proxy() -> None:
    values: list[str] = []
    for key in ("NO_PROXY", "no_proxy"):
        values.extend(part.strip() for part in os.getenv(key, "").split(",") if part.strip())
    for host in LOCAL_NO_PROXY_HOSTS:
        if host not in values:
            values.append(host)
    merged = ",".join(dict.fromkeys(values))
    os.environ["NO_PROXY"] = merged
    os.environ["no_proxy"] = merged
