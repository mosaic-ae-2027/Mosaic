"""Self-contained query encoder, faithful to faiss.engine.encoder.Encoder.

Re-implements the exact encode semantics of the in-process Faiss encoder
(``faiss/build/faiss/python/faiss/engine/encoder.py`` + ``utils.load_model`` /
``utils.pooling``) so the standalone embedder server needs no faiss build tree
and produces BYTE-IDENTICAL vectors to the fused path.

Reference behaviour reproduced verbatim:
  load_model: AutoModel.from_pretrained(trust_remote_code) .eval().to(device);
              if use_fp16 -> .half(); AutoTokenizer(use_fast, trust_remote_code)
  pooling(mean): last_hidden = hs.masked_fill(~mask[...,None].bool(), 0.0);
                 last_hidden.sum(1) / mask.sum(1)[...,None]
  encode: tokenizer(max_length, padding=True, truncation=True, pt) -> to(device)
          -> model(**inputs, return_dict=True) -> pooling(pooler_output,
          last_hidden_state, attention_mask, method) -> F.normalize(dim=-1)
          -> .detach().cpu().numpy().astype(float32, order="C")
  parse_query: ensures a list; NO "query:"/"passage:" prefix (matches the repo).

The instance exposes the same attributes as the faiss Encoder
(``model``/``tokenizer``/``device``/``pooling_method``/``max_length``/``tp_size``)
so embedder_offload's ResidencyController can wrap it unchanged (Phase 4).
"""

from typing import List

import numpy as np
import torch


def parse_query(query_list, is_query=True):
    if isinstance(query_list, str):
        query_list = [query_list]
    return list(query_list)


def pooling(pooler_output, last_hidden_state, attention_mask, pooling_method="mean"):
    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(
            ~attention_mask[..., None].bool(), 0.0
        )
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    if pooling_method == "cls":
        return last_hidden_state[:, 0]
    if pooling_method == "pooler":
        return pooler_output
    raise NotImplementedError(f"pooling method {pooling_method!r} not implemented")


class CoreEncoder:
    """HF AutoModel query encoder matching faiss.engine.encoder.Encoder."""

    def __init__(self, model_path, pooling_method="mean", max_length=512,
                 use_fp16=True, device="cuda:0"):
        from transformers import AutoModel, AutoTokenizer

        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = int(max_length)
        self.use_fp16 = bool(use_fp16)
        self.device = device
        self.tp_size = 1

        model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        model.eval()
        model.to(device)
        if self.use_fp16:
            model = model.half()
        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, use_fast=True, trust_remote_code=True
        )

    @property
    def dim(self) -> int:
        return int(self.model.config.hidden_size)

    @property
    def dtype_str(self) -> str:
        return "fp16" if self.use_fp16 else "fp32"

    @torch.inference_mode(mode=True)
    def encode(self, query_list: List[str], is_query: bool = True) -> np.ndarray:
        query_list = parse_query(query_list, is_query)
        inputs = self.tokenizer(
            query_list, max_length=self.max_length, padding=True,
            truncation=True, return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        output = self.model(**inputs, return_dict=True)
        emb = pooling(
            getattr(output, "pooler_output", None),
            output.last_hidden_state,
            inputs["attention_mask"],
            self.pooling_method,
        )
        emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb.detach().cpu().numpy().astype(np.float32, order="C")
