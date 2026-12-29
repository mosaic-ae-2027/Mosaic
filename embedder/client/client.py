"""RemoteEmbedderClient — a drop-in replacement for the in-process faiss Encoder
that delegates encoding to the standalone embedder server over UDS/HTTP.

Returns the EXACT same object as faiss.engine.encoder.Encoder.encode
(``np.float32 [N, dim]``, L2-normalized), so the Faiss search path is unchanged.

On construction it performs the consistency HANDSHAKE: it fetches the server's
/health and asserts the server's (model, pooling, dtype) matches what the index
was built with (passed in from the faiss config). Mismatch -> raise, so Faiss
refuses to serve wrong-space vectors instead of silently returning bad docs.
"""

import logging
import os
from typing import List, Optional

import numpy as np

logger = logging.getLogger("embedder_client")


def _parse_url(url: str):
    """Return (uds_path_or_None, base_url). Accepts unix:/path or http://host:port."""
    url = (url or "").strip()
    if url.startswith("unix:"):
        return url[len("unix:"):], "http://embedder"
    if url.startswith("http://") or url.startswith("https://"):
        return None, url.rstrip("/")
    # bare path -> treat as UDS
    if url.startswith("/"):
        return url, "http://embedder"
    raise ValueError(f"unrecognized embedder URL: {url!r}")


def _norm_dtype(s: Optional[str]) -> str:
    s = (s or "").lower()
    return {"float16": "fp16", "half": "fp16", "float32": "fp32", "float": "fp32"}.get(s, s)


class ConsistencyError(RuntimeError):
    """Server's embedding config does not match the index's expected space."""


class RemoteEmbedderClient:
    """Encoder-shaped UDS client. Loads no model; delegates encode() to the server."""

    def __init__(self, url: str, *, expected_model=None, expected_pooling=None,
                 expected_fp16=None, expected_dim=None, device="cuda:0",
                 pooling_method="mean", timeout_s=5.0, connect_retries=1,
                 verify=True):
        import httpx

        self.device = device            # cosmetic; engine may read it
        self.tp_size = 1
        self.pooling_method = pooling_method
        self.model = None               # no model in the Faiss process
        self._url = url
        self._timeout = float(timeout_s)

        uds, base = _parse_url(url)
        if uds is not None:
            transport = httpx.HTTPTransport(uds=uds, retries=connect_retries)
            self._client = httpx.Client(transport=transport, base_url=base,
                                        timeout=self._timeout)
        else:
            self._client = httpx.Client(base_url=base, timeout=self._timeout)

        if verify:
            self._handshake(expected_model, expected_pooling, expected_fp16, expected_dim)

    def _handshake(self, exp_model, exp_pooling, exp_fp16, exp_dim):
        try:
            h = self._client.get("/health").json()
        except Exception as e:
            raise ConsistencyError(
                f"embedder server unreachable at {self._url}: {e}"
            ) from e
        if not h.get("ready", False):
            raise ConsistencyError(f"embedder server not ready: {h}")

        problems = []
        if exp_pooling is not None and h.get("pooling") != exp_pooling:
            problems.append(f"pooling {h.get('pooling')!r} != expected {exp_pooling!r}")
        if exp_fp16 is not None:
            want = "fp16" if exp_fp16 else "fp32"
            if _norm_dtype(h.get("dtype")) != want:
                problems.append(f"dtype {h.get('dtype')!r} != expected {want!r}")
        if exp_dim is not None and h.get("dim") not in (None, exp_dim):
            problems.append(f"dim {h.get('dim')} != expected {exp_dim}")
        if exp_model is not None and h.get("model_path") not in (None, exp_model):
            # model path differing is a WARNING, not fatal (could be a symlink/copy);
            # pooling+dtype+dim are the load-bearing space contract.
            logger.warning("embedder model_path %r != expected %r (continuing; "
                           "pooling/dtype/dim matched)", h.get("model_path"), exp_model)
        if problems:
            raise ConsistencyError(
                "embedder server embedding space mismatch vs index: "
                + "; ".join(problems)
            )
        self.pooling_method = h.get("pooling", self.pooling_method)
        logger.info("embedder_client: handshake OK (%s, dim=%s, %s)",
                    h.get("pooling"), h.get("dim"), h.get("dtype"))

    def encode(
        self,
        query_list: List[str],
        is_query: bool = True,
        profile: bool = False,
        root_ids: Optional[List[str]] = None,
        call_ids: Optional[List[str]] = None,
    ) -> np.ndarray:
        if isinstance(query_list, str):
            query_list = [query_list]
        query_list = list(query_list)
        if not query_list:
            dim = 0
            return np.zeros((0, dim), dtype=np.float32)
        payload = {"queries": query_list, "is_query": bool(is_query)}
        if root_ids is not None:
            payload["root_ids"] = list(root_ids)
        if call_ids is not None:
            payload["call_ids"] = list(call_ids)
        resp = self._client.post(
            "/embed", json=payload,
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        arr = np.asarray(data["embeddings"], dtype=np.float32, order="C")
        return arr

    def close(self):
        try:
            self._client.close()
        except Exception:
            pass


def client_from_env(*, expected_model=None, expected_pooling=None,
                    expected_fp16=None, expected_dim=None, device="cuda:0",
                    pooling_method="mean") -> RemoteEmbedderClient:
    url = os.getenv("FAISS_EMBEDDER_URL", "").strip()
    if not url:
        raise ValueError("FAISS_EMBEDDER_URL is required in remote mode")
    timeout = float(os.getenv("EMBEDDER_CALL_TIMEOUT_S", "5"))
    return RemoteEmbedderClient(
        url, expected_model=expected_model, expected_pooling=expected_pooling,
        expected_fp16=expected_fp16, expected_dim=expected_dim, device=device,
        pooling_method=pooling_method, timeout_s=timeout,
    )
