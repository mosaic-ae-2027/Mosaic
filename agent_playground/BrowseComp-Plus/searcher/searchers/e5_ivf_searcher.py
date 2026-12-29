"""
E5 IVF searcher — dense retrieval over the merged wiki-25 + browsecomp-plus
``e5_IVF4096,Flat.index`` built with ``intfloat/multilingual-e5-large-instruct``.

Conforms to BrowseComp-Plus's BaseSearcher so it plugs into trace/collect_trace.py
(``--searcher-type e5_ivf``).

Key layout facts (from /opt/mosaic-ae/Agent_index_new/merge_metadata.json):
  * faiss id == 0-based ROW NUMBER in merged-chunk-256.jsonl.
      wiki-25:         id 0 .. 20,601,368
      browsecomp-plus: id 20,601,369 .. 23,519,919
  * The jsonl ``id`` field is NOT unique across segments — always resolve a hit
    by its row number, never by the jsonl ``id``.
  * Index metric = inner product on L2-normalized embeddings (cosine).
  * Query encoding follows the e5 convention: prefix ``"query: "`` then
    mean-pool the last hidden state and L2-normalize (matches the AGInf-Mem
    faiss server's encoder).

Returns the BrowseComp-Plus searcher contract: ``{"docid", "score", "text"}``,
where ``text`` is ``"<title>\n<body>"`` so the server/collector title/text split
works unchanged, and ``docid`` is the faiss row id (as a string).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .base import BaseSearcher

logger = logging.getLogger(__name__)

# Boundary between the wiki-25 and browsecomp-plus segments (row number).
_BCP_START = 20601369


class E5IvfSearcher(BaseSearcher):
    @classmethod
    def parse_args(cls, parser):
        parser.add_argument(
            "--index-path",
            default="/opt/mosaic-ae/Agent_index_new/e5_IVF4096,Flat.index",
            help="Path to the e5 IVF4096 faiss index.",
        )
        parser.add_argument(
            "--corpus-path",
            default="/opt/mosaic-ae/Agent_index_new/merged-chunk-256.jsonl",
            help="Path to merged-chunk-256.jsonl (row number == faiss id).",
        )
        parser.add_argument(
            "--model-name",
            default="/opt/mosaic-ae/multilingual-e5-large-instruct",
            help="E5 query encoder model path or HF name.",
        )
        parser.add_argument(
            "--nprobe",
            type=int,
            default=512,
            help="IVF nprobe (cells probed per query; default 512, matches AGInf).",
        )
        parser.add_argument(
            "--max-length",
            type=int,
            default=512,
            help="Max query token length for the e5 encoder (default 512).",
        )
        parser.add_argument(
            "--index-on-gpu",
            action="store_true",
            help="Move the faiss index to GPU (needs ~96GB VRAM; default CPU mmap).",
        )
        parser.add_argument(
            "--encoder-device",
            default="cuda" if torch.cuda.is_available() else "cpu",
            help="Device for the e5 query encoder (default: cuda if available).",
        )

    def __init__(self, args):
        import faiss

        self.args = args
        self._faiss = faiss

        logger.info("Loading e5 IVF index: %s", args.index_path)
        # mmap keeps the 96GB index off the heap; flat IVF lists are paged in.
        self.index = faiss.read_index(args.index_path, faiss.IO_FLAG_MMAP)
        self.index.nprobe = args.nprobe
        logger.info(
            "Index loaded: ntotal=%d d=%d nlist=%s nprobe=%d metric=%d",
            self.index.ntotal, self.index.d, getattr(self.index, "nlist", "?"),
            self.index.nprobe, self.index.metric_type,
        )

        if getattr(args, "index_on_gpu", False) and faiss.get_num_gpus() > 0:
            logger.info("Cloning index to GPU(s) ...")
            co = faiss.GpuMultipleClonerOptions()
            co.shard = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co)

        self._load_corpus(args.corpus_path)
        self._load_encoder(args.model_name, args.encoder_device, args.max_length)
        logger.info("E5IvfSearcher ready (%d passages indexed).", len(self.offsets))

    # ----- corpus: byte-offset index so we fetch a row by number on demand ---- #
    def _load_corpus(self, corpus_path: str) -> None:
        """Build (or load) a byte-offset table mapping faiss row id -> file
        offset, so document text is fetched by seeking, not held in RAM."""
        offsets_cache = corpus_path + ".offsets.npy"
        if os.path.exists(offsets_cache):
            logger.info("Loading corpus offset table: %s", offsets_cache)
            self.offsets = np.load(offsets_cache)
        else:
            logger.info("Building corpus offset table (one-time scan) ...")
            offs = [0]
            with open(corpus_path, "rb") as f:
                for line in f:
                    offs.append(offs[-1] + len(line))
            offs.pop()  # last entry is EOF
            self.offsets = np.asarray(offs, dtype=np.int64)
            try:
                np.save(offsets_cache, self.offsets)
            except OSError as e:
                logger.warning("Could not cache offsets (%s); continuing.", e)
        self._corpus_path = corpus_path
        # Thread-local file handles for concurrent random reads.
        self._tls = threading.local()

    def _fetch_row(self, row_id: int) -> Dict[str, Any]:
        if row_id < 0 or row_id >= len(self.offsets):
            return {"id": str(row_id), "title": "", "text": ""}
        fh = getattr(self._tls, "fh", None)
        if fh is None:
            fh = open(self._corpus_path, "rb")
            self._tls.fh = fh
        fh.seek(int(self.offsets[row_id]))
        raw = fh.readline()
        try:
            return json.loads(raw)
        except Exception:
            return {"id": str(row_id), "title": "", "text": ""}

    # ----- encoder ----------------------------------------------------------- #
    def _load_encoder(self, model_name: str, device: str, max_length: int) -> None:
        from transformers import AutoModel, AutoTokenizer

        # CPU cannot run fp16 matmul (PyTorch CPU has no fp16 kernels) -> use fp32
        # on CPU, keep fp16 on GPU for speed/memory.
        enc_dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        logger.info("Loading e5 encoder: %s on %s (dtype=%s)", model_name, device, enc_dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=enc_dtype)
        self.device = device
        self.model = self.model.to(device).eval()
        self.max_length = max_length
        self._encode_lock = threading.Lock()

    @staticmethod
    def _mean_pool(last_hidden, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    @torch.inference_mode()
    def _encode_queries(self, queries: List[str]) -> np.ndarray:
        """Encode a batch of queries in ONE forward pass -> (len(queries), d)."""
        # e5 convention: queries are prefixed with "query: ".
        texts = [f"query: {q}" for q in queries]
        inputs = self.tokenizer(
            texts, max_length=self.max_length, padding=True,
            truncation=True, return_tensors="pt",
        ).to(self.device)
        # Serialize only the GPU forward pass (concurrent CUDA calls on one
        # module can race); the heavy faiss search stays lock-free.
        with self._encode_lock:
            out = self.model(**inputs)
            emb = self._mean_pool(out.last_hidden_state, inputs["attention_mask"])
            emb = torch.nn.functional.normalize(emb, dim=-1)
            return emb.float().cpu().numpy().astype(np.float32, order="C")

    def _encode_query(self, query: str) -> np.ndarray:
        return self._encode_queries([query])  # (1, d)

    def _hits_to_results(self, scores_row, ids_row) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for score, row_id in zip(scores_row, ids_row):
            if row_id < 0:
                continue
            row = self._fetch_row(int(row_id))
            title = row.get("title", "") or ""
            body = row.get("text", "") or ""
            text = f"{title}\n{body}" if title else body
            results.append(
                {"docid": str(int(row_id)), "score": float(score), "text": text}
            )
        return results

    # ----- BaseSearcher API -------------------------------------------------- #
    def search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        return self.search_batch([query], k)[0]

    def search_batch(self, queries: List[str], k: int = 10) -> List[List[Dict[str, Any]]]:
        """Encode all queries in one forward pass and run ONE batched faiss
        search (nq x d), sharing IVF-list scans across the wave. This is the
        throughput win over K separate single-query searches."""
        if not queries:
            return []
        Q = self._encode_queries(queries)
        # faiss read-only IVF search is thread-safe and parallelizes across
        # cores via OpenMP; a batched (nq x d) query also amortizes list scans.
        scores, ids = self.index.search(Q, k)
        return [self._hits_to_results(scores[i], ids[i]) for i in range(len(queries))]

    def get_document(self, docid: str) -> Optional[Dict[str, Any]]:
        try:
            row_id = int(docid)
        except (TypeError, ValueError):
            return None
        if row_id < 0 or row_id >= len(self.offsets):
            return None
        row = self._fetch_row(row_id)
        title = row.get("title", "") or ""
        body = row.get("text", "") or ""
        text = f"{title}\n{body}" if title else body
        return {"docid": str(row_id), "text": text}

    @property
    def search_type(self) -> str:
        return "E5-IVF4096"

    @staticmethod
    def segment_of(row_id: int) -> str:
        """Which corpus segment a faiss id belongs to."""
        return "browsecomp-plus" if row_id >= _BCP_START else "wiki-25"
