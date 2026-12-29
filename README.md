# Mosaic: Bridging the Semantic Gap between LLM Agent Programs and GPU Memory Management

**Mosaic** is a cross-layer GPU memory management system for single-component and heterogeneous multi-component LLM agent workloads. Mosaic bridges the semantic gap between agent program execution structure and low-level GPU memory allocators through three co-designed mechanisms:

1. **Agent Memory Semantics (AMS)**: Captures program-scoped continuation lifecycles, subagent fan-out/join dependencies, and per-program shared-data access records across heterogeneous engines.
2. **Local Memory Manager (LMM)**: Lowers AMS states into component-specific physical policies: cache-affinity request admission and aging-discounted liveness eviction/offloading for LLM KV caches (`kvcached` + SGLang), program-aware GPU partition residency for sparse shared vector indexes (`faiss`), and on-demand weight residency for dense shared models.
3. **Global Memory Manager (GMM)**: Dynamically reallocates GPU memory budgets online across co-located components (multiple LLMs, GPU Faiss IVF index, and embedding models) using marginal delay-reduction quotes ($S_k, D_k, T_k$) within a bounded geometric trust region.

---

> ### ASPLOS '27 Artifact Evaluation
> **Artifact Evaluation Manual**: **[`ae/README.md`](ae/README.md)** contains the complete command reference for SSH testbed preflight, standalone setup (`4× A800` and `1× RTX 4090`), execution presets (`smoke | core | burst | online | full`), incremental reference-overlay plotting (`ae/reference_results/`), and paper claim verification.
> - **Main Code Repository**: <https://github.com/mosaic-ae-2027/Mosaic>
> - **Adapted Baseline Repositories**: <https://github.com/mosaic-ae-2027/VectorLiteRAG-baseline> and <https://github.com/mosaic-ae-2027/HedraRAG-baseline>
> - **Dataset, 80 GB FAISS Index & Replay Traces**: <https://huggingface.co/datasets/mosaic-ae/Mosaic-AE-Data>

---

## Repository Layout & Paper Mapping

| Directory | Paper Section | Description |
| :--- | :--- | :--- |
| [`orchestration/`](orchestration/) & [`gmm/`](gmm/) | §3, §4, §6 | AMS state machine, semantic journal/beacon publisher, marginal delay quoting ($S_k, D_k, T_k$), and online bounded-geometric GMM controller. |
| [`kvcached/`](kvcached/) | §5.1, §7 | Program-scoped KV Cache LMM: CUDA VMM elastic physical page pool (`vmm_ops`) and SGLang v0.5.9 scheduler/radix-cache patches. |
| [`faiss/`](faiss/) | §5.2, §7 | Sparse shared-data LMM: elastic GPU/CPU IVF-Flat engine (`CommonIVF`), chunked GPU pool resize, and program-aware partition residency scoring. |
| [`scripts/`](scripts/) | §7, §9 | Component server launchers, split embedder/FAISS services, calibration profilers, and online GMM orchestration entrypoints. |
| [`agent_playground/`](agent_playground/) | §9.1 | Deterministic trace-replay harnesses for the five evaluated agent workloads (`Search-R1`, `BrowseComp-Plus / Deep Research`, `OpenCode`, `BFCL v4`, `mini-swe-agent`). |
| [`ae/`](ae/) | Artifact Appendix | ASPLOS '27 Artifact Evaluation suite (`check_env.sh`, `run_all.sh`, `main_exp/`, `ablation/`, `microbench/`, `calibration/`, `collect_and_plot.py`). |

## License

Mosaic's original code is licensed under the [Apache License 2.0](LICENSE). Bundled third-party subtrees (`kvcached/`, `faiss/`, `agent_playground/`) and baseline compatibility patches (`ae/patches/`) retain their respective upstream open-source licenses (`Apache-2.0`, `MIT`) and modification disclosures as documented in [`NOTICE`](NOTICE); dataset and trace licenses (`CC BY-SA 4.0`, `MIT`, `Apache-2.0`) are detailed in [`ae/README.md`](ae/README.md).
