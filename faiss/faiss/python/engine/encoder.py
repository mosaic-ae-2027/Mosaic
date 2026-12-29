# from FlashRAG

import logging
from typing import List
import torch
import numpy as np
from ..utils import load_model, pooling
import time

logger = logging.getLogger(__name__)


def parse_query(model_name, query_list, is_query=True):
    """
    processing query for different encoders
    """

    def is_zh(str):
        import unicodedata

        zh_char = 0
        for c in str:
            try:
                if "CJK" in unicodedata.name(c):
                    zh_char += 1
            except:
                continue
        if zh_char / len(str) > 0.2:
            return True
        else:
            return False

    if isinstance(query_list, str):
        query_list = [query_list]

    return query_list


class Encoder:
    """HuggingFace AutoModel-based encoder with device and TP support.

    NOTE: Supports single-GPU placement via ``device`` parameter
    and multi-GPU model parallelism via ``tp_size`` + ``devices`` using
    Accelerate's ``device_map`` (pipeline parallelism).

    Mapping strategy for tp_size >= 2:
      1. Compute a per-device memory budget of ``model_bytes / tp_size * factor``
         (factor >= 2.5) to ensure the largest layer fits on each GPU while
         forcing distribution across all specified GPUs.
      2. ``infer_auto_device_map`` distributes model layers proportionally.
      3. ``dispatch_model`` attaches move-hooks for cross-GPU data flow.
      4. On OOM, gracefully falls back to the GPU with most free memory.
    """

    def __init__(self, model_name, model_path, pooling_method, max_length, use_fp16,
                 device="cuda:0", tp_size=1, devices=None):
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self.device = device
        self.tp_size = tp_size
        self.devices = devices or [device]

        if tp_size > 1 and len(self.devices) > 1:
            self.model, self.tokenizer = self._load_model_tp(
                model_path, use_fp16, devices=self.devices
            )
        else:
            self.model, self.tokenizer = load_model(
                model_path=model_path, use_fp16=use_fp16, device=device
            )

    def _build_max_memory(self, devices, model_bytes=None):
        """Compute per-GPU max_memory that forces balanced distribution.

        Strategy:
        1. If ``model_bytes`` is given and ``tp_size >= 2``, compute a per-device
           budget of ``model_bytes / tp_size * factor`` where ``factor`` is chosen
           to ensure the largest layer (typically embeddings) fits on each GPU.
           The factor scales with ``tp_size`` to provide adequate headroom.
        2. The budget is guaranteed to be < ``model_bytes`` (so no single GPU can
           hold the entire model, forcing ``infer_auto_device_map`` to split),
           and ``budget * tp_size >= model_bytes`` (so the model fits across all
           GPUs).
        3. If ``model_bytes`` is not available, fall back to a conservative default
           of 4 GiB per device.

        Returns ``(max_memory_dict, total_budget_bytes)``.
        """
        tp_size = len(devices)

        per_device_budget = None
        if model_bytes is not None and tp_size > 1:
            # Use a factor that grows with tp_size to ensure the largest layer
            # (e.g. embeddings) fits on each GPU while still forcing split.
            # For tp_size=4: factor=2.5 => budget = 0.625 * model_bytes
            # For tp_size=2: factor=2.5 => budget = 1.25 * model_bytes (> model_bytes)
            #   -> clamped to 0.75 * model_bytes below.
            factor = max(2.5, tp_size / 2.0)
            per_device_budget = int(model_bytes / tp_size * factor)
            # Ensure the budget forces splitting: must be < model_bytes
            if per_device_budget >= model_bytes:
                per_device_budget = int(model_bytes * 0.75)
            # Ensure the model fits across all GPUs: budget * tp_size >= model_bytes
            if per_device_budget * tp_size < model_bytes:
                per_device_budget = int((model_bytes + tp_size - 1) / tp_size)
        elif tp_size > 1:
            # Conservative fallback: 4 GiB per device
            per_device_budget = 4 * 1024 ** 3

        max_memory = {}
        total_budget = 0
        for dev_id in devices:
            budget = per_device_budget if per_device_budget is not None else 4 * 1024 ** 3
            max_memory[dev_id] = budget
            total_budget += budget
            logger.debug(
                "GPU %d: %.2f GiB budget for model (tp_size=%d, model=%.2f GiB)",
                dev_id,
                budget / (1024 ** 3),
                tp_size,
                (model_bytes / (1024 ** 3)) if model_bytes else 0.0,
            )
        return max_memory, total_budget

    @staticmethod
    def _build_balanced_bert_device_map(model, devices, *, faiss_pin_bias_bytes=0):
        """Build a balanced 2-GPU device_map for BERT/Roberta/XLMRoberta family models.

        Returns a dict mapping top-level submodule dot-paths to device ids, e.g.::

            {
                "embeddings": dev0,
                "encoder.layer.0": dev0,
                ...
                "encoder.layer.N-1": dev0,
                "encoder.layer.N": dev1,
                ...
                "encoder.layer.L-1": dev1,
                "pooler": dev1,
            }

        The split point ``N`` is chosen so the byte load on each device is
        approximately equal::

            emb_bytes + N*layer_bytes + faiss_pin_bias_bytes
                ~= (L - N)*layer_bytes + pooler_bytes
            => N = round(
                ((L*layer_bytes) + pooler_bytes - emb_bytes - faiss_pin_bias_bytes)
                / (2*layer_bytes)
            )

        ``N`` is clamped to ``[0, L]``. Any additional top-level child modules
        (e.g. a ``classifier`` head) are assigned to ``devices[-1]`` so they do
        not stay on the meta device.

        Returns ``None`` if:
          * ``len(devices) != 2``
          * model has no ``embeddings`` attribute
          * model has no ``encoder.layer`` ModuleList-like attribute
          * layer byte cost is zero (degenerate)
        """
        if devices is None or len(devices) != 2:
            return None

        embeddings = getattr(model, "embeddings", None)
        encoder = getattr(model, "encoder", None)
        if embeddings is None or encoder is None:
            return None
        layers = getattr(encoder, "layer", None)
        if layers is None:
            return None
        try:
            num_layers = len(layers)
        except TypeError:
            return None
        if num_layers <= 0:
            return None

        pooler = getattr(model, "pooler", None)

        def _module_bytes(module):
            """Sum parameter + buffer bytes for ``module`` (recurses into its own children)."""
            if module is None:
                return 0
            total = 0
            for p in module.parameters():
                total += p.numel() * p.element_size()
            for b in module.buffers():
                total += b.numel() * b.element_size()
            return int(total)

        emb_bytes = _module_bytes(embeddings)
        layer_bytes = _module_bytes(layers[0])
        pooler_bytes = _module_bytes(pooler) if pooler is not None else 0

        if layer_bytes <= 0:
            return None

        L = num_layers
        numerator = (L * layer_bytes) + pooler_bytes - emb_bytes - int(faiss_pin_bias_bytes)
        denominator = 2 * layer_bytes
        N = int(round(numerator / denominator))
        if N < 0:
            N = 0
        if N > L:
            N = L

        dev0, dev1 = devices[0], devices[1]
        device_map = {"embeddings": dev0}
        for i in range(L):
            device_map[f"encoder.layer.{i}"] = dev0 if i < N else dev1
        if pooler is not None:
            device_map["pooler"] = dev1

        # Any other top-level children (e.g. a classification head) go to the
        # last device so dispatch_model doesn't leave them on the meta device.
        known = {"embeddings", "encoder", "pooler"}
        try:
            children_iter = model.named_children()
        except AttributeError:
            children_iter = []
        for name, _child in children_iter:
            if name in known:
                continue
            device_map[name] = devices[-1]

        return device_map

    def _load_model_tp(self, model_path, use_fp16, devices):
        """Load model with balanced multi-GPU placement via Accelerate.

        Uses a force-split ``max_memory`` strategy: each GPU's budget is
        set to ``model_size / tp_size * factor`` (factor >= 2.5), preventing
        the mapper from placing the entire model on a single GPU while
        ensuring the largest layer (e.g. embeddings) fits on each GPU.

        On OOM or dispatch failure, falls back to single-GPU placement on
        the device with the most free memory.
        """
        from accelerate import infer_auto_device_map, dispatch_model
        from transformers import AutoModel, AutoTokenizer

        dtype = torch.float16 if use_fp16 else torch.float32
        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=dtype,
        )
        model.eval()

        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)

        # Estimate model parameter + buffer size
        param_bytes = sum(p.nelement() * p.element_size() for p in model.parameters())
        buf_bytes = sum(b.nelement() * b.element_size() for b in model.buffers())
        model_bytes = param_bytes + buf_bytes

        # Compute force-split max_memory per GPU
        max_memory, total_budget = self._build_max_memory(devices, model_bytes)

        no_split = list(getattr(model, "_no_split_modules", []))
        logger.info(
            "Model %.2f GiB, tp_size=%d, max_memory: %s",
            model_bytes / (1024**3), len(devices), max_memory,
        )

        # Preferred path: explicit balanced 2-GPU device_map for BERT-family
        # encoders. The default Accelerate planner under tp_size=2 with a
        # vocab-heavy encoder (e.g. multilingual-e5-large) lands the entire
        # 489 MiB embedding table + 12 transformer layers on cuda:0 while
        # cuda:1 hosts only 12 layers + pooler — a ~488 MiB skew. The custom
        # map solves the linear balance equation to pick N (layers co-located
        # with embeddings) and produces a deterministic 7-20 MiB difference.
        # If unavailable (non-BERT architecture, devices!=2) or dispatch fails,
        # we fall through to the original infer_auto_device_map path so the
        # existing OOM fallback chain is preserved.
        balanced_map = self._build_balanced_bert_device_map(
            model, devices, faiss_pin_bias_bytes=0
        )
        if balanced_map is not None:
            try:
                split_n = sum(
                    1 for k, v in balanced_map.items()
                    if k.startswith("encoder.layer.") and v == devices[0]
                )
                num_layers = len(getattr(model.encoder, "layer", []))
                logger.info(
                    "Custom balanced device_map applied: emb -> GPU %d, "
                    "layers[0..%d) -> GPU %d, layers[%d..%d)+pooler -> GPU %d",
                    devices[0], split_n, devices[0],
                    split_n, num_layers, devices[-1],
                )
                logger.info("Device map (balanced): %s", balanced_map)
                model_dispatched = dispatch_model(model, device_map=balanced_map)
                return model_dispatched, tokenizer
            except Exception as exc:
                logger.warning(
                    "Balanced device_map dispatch failed (%s); falling back "
                    "to infer_auto_device_map.",
                    exc,
                )
                # Fall through to the existing infer_auto_device_map path.

        # Infer device map and dispatch
        try:
            device_map = infer_auto_device_map(
                model,
                max_memory=max_memory,
                no_split_module_classes=no_split,
                dtype=dtype,
            )
            logger.info("Device map: %s", device_map)
            model = dispatch_model(model, device_map=device_map)
            return model, tokenizer
        except (RuntimeError, torch.OutOfMemoryError, ValueError) as exc:
            logger.warning(
                "dispatch_model failed (%s). Falling back to single-GPU "
                "placement on the device with most free memory.",
                exc,
            )
            best_dev = max(
                devices,
                key=lambda d: torch.cuda.mem_get_info(d)[0],
            )
            model.to(f"cuda:{best_dev}")
            self.device = f"cuda:{best_dev}"
            self.tp_size = 1
            return model, tokenizer

    @torch.inference_mode(mode=True)
    def encode(self, query_list: List[str], is_query=True, profile=False) -> np.ndarray:
        query_list = parse_query(self.model_name, query_list, is_query)

        if profile:
            t1 = time.time()

        inputs = self.tokenizer(
            query_list, max_length=self.max_length, padding=True, truncation=True, return_tensors="pt"
        )

        # Move inputs to the correct device
        if self.tp_size > 1 and hasattr(self.model, 'hf_device_map'):
            # With dispatch_model, inputs go to the first device in the pipeline
            first_device = next(self.model.parameters()).device
            inputs = {k: v.to(first_device) for k, v in inputs.items()}
        else:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        if profile:
            t2 = time.time()

        # Check model type — dispatch_model wraps the model so we inspect
        # the inner module to detect T5 vs XLMRoberta.
        model_cls_name = type(self.model).__name__
        if hasattr(self.model, 'hf_device_map'):
            inner = getattr(self.model, 'module', self.model)
            model_cls_name = type(inner).__name__

        if "T5" in model_cls_name:
            # T5-based retrieval model
            decoder_input_ids = torch.zeros((inputs["input_ids"].shape[0], 1), dtype=torch.long).to(
                inputs["input_ids"].device
            )
            output = self.model(**inputs, decoder_input_ids=decoder_input_ids, return_dict=True)
            query_emb = output.last_hidden_state[:, 0, :]

        else:
            output = self.model(**inputs, return_dict=True)
            if profile:
                t3 = time.time()
            query_emb = pooling(
                output.pooler_output, output.last_hidden_state, inputs["attention_mask"], self.pooling_method
            )
            query_emb = torch.nn.functional.normalize(query_emb, dim=-1)

        if profile:
            t4 = time.time()

        query_emb = query_emb.detach().cpu().numpy()
        query_emb = query_emb.astype(np.float32, order="C")

        if profile:
            t5 = time.time()
            logger.debug("encoder profile")
            logger.debug("time 1: %s", t2 - t1)
            logger.debug("time 2: %s", t3 - t2)
            logger.debug("time 3: %s", t4 - t3)
            logger.debug("time 4: %s", t5 - t4)

        return query_emb


class STEncoder:
    """SentenceTransformer-based encoder with device placement support.

    NOTE: STEncoder supports single-GPU placement only.
    Tensor parallelism is not supported.  When ``tp_size >= 2``, the
    engine automatically switches to the HF AutoModel backend (Encoder)
    which supports model parallelism via Accelerate.
    """

    def __init__(self, model_name, model_path, max_length, use_fp16, device="cuda:0"):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model_path = model_path
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self.device = device

        self.model = SentenceTransformer(
            model_path,
            device=device,
            model_kwargs={"dtype": torch.float16 if use_fp16 else torch.float32},
        )

    @torch.inference_mode(mode=True)
    def encode(self, query_list: List[str], batch_size=64, is_query=True) -> np.ndarray:
        query_list = parse_query(self.model_name, query_list, is_query)
        query_emb = self.model.encode(
            query_list, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True
        )
        query_emb = query_emb.astype(np.float32, order="C")

        return query_emb
