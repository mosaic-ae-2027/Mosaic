"""
NOTE: IVF list placement strategy framework.

Defines which IVF lists to preload to GPU at index initialization.
Extend BasePlacementStrategy and add to PLACEMENT_REGISTRY to plug in
custom strategies without modifying engine.py.

Usage in FaissEnginConfig:
    config.gpu_ivf_placement_strategy = "random"              # built-in by name
    config.gpu_ivf_placement_strategy = "frequency"           # load from config/default.json
    config.gpu_ivf_placement_strategy = "stats_restore"       # warm-start from prior session
    config.gpu_ivf_placement_strategy = MyStrategy()          # direct instance
    config.gpu_ivf_placement_params = {"stats_path": "/path"} # extra kwargs for named strategies
"""

from __future__ import annotations

import json
import numpy as np
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type


DEFAULT_HOT_PROFILE_PATH = (
    Path(__file__).resolve().parent
    / "config"
    / "nq_naive_minimax_m25_ivf4096_nprobe512_hot_profile.json"
)


class BasePlacementStrategy(ABC):
    """Determines which IVF lists to preload to GPU at index initialization.

    NOTE: The engine calls get_candidate_ids() once at startup and
    loads returned list IDs in order, stopping when the GPU pool is full.
    Returning a partial or empty list is valid; the engine tolerates EvictionPolicyError
    (pool-full) gracefully.
    """

    @abstractmethod
    def get_candidate_ids(self, index: Any, config: Any) -> List[int]:
        """Return list IDs ordered most-desired first.

        Args:
            index: The faiss GPU index (has .nlist, .quantizer, etc.)
            config: The FaissEnginConfig instance (for strategy-specific params)

        Returns:
            Ordered list of IVF list IDs to preload. Engine loads until pool full.
        """
        ...


class NonePlacementStrategy(BasePlacementStrategy):
    """No-op: do not preload any IVF lists at startup."""

    def get_candidate_ids(self, index: Any, config: Any) -> List[int]:
        return []


class RandomPlacementStrategy(BasePlacementStrategy):
    """Randomly shuffle all IVF list IDs before loading.

    NOTE: Useful as a baseline or when no access history is available
    and a uniform coverage of the GPU pool is desired. Pass ``seed`` via
    ``gpu_ivf_placement_params`` for reproducibility.
    """

    def __init__(self, seed: Any = None, resources: Any = None) -> None:
        # `resources` is passed by the engine factory for BFD strategies but
        # is unused here; accept and ignore for forward-compat.
        del resources
        self._seed = None if seed is None else int(seed)

    def get_candidate_ids(self, index: Any, config: Any) -> List[int]:
        nlist = int(getattr(index, "nlist", 0))
        if nlist <= 0:
            return []
        ids = list(range(nlist))
        np.random.default_rng(self._seed).shuffle(ids)
        return ids


class LargestPlacementStrategy(BasePlacementStrategy):
    """Load IVF lists using Best Fit Decreasing (BFD) strategy.

    BFD algorithm:
    1. Sort IVF lists by size descending (Decreasing)
    2. For each list, find the chunk with smallest free space that can fit
    3. Stop when no chunk can accommodate the next list

    NOTE: This strategy requires chunk information from the GPU pool
    for optimal placement. If chunk info is unavailable, falls back to simple
    descending order (engine's pool-full detection handles termination).

    Requires index.getListDataSizes() (GpuIndexIVFFlat or IndexShardsIVF).
    """

    def __init__(self, resources: Any = None):
        """Initialize with optional GpuResources reference.

        Args:
            resources: GpuResources instance for getting chunk info.
        """
        self._resources = resources

    def get_candidate_ids(self, index: Any, config: Any) -> List[int]:
        nlist = int(getattr(index, "nlist", 0))
        if nlist <= 0:
            return []
        if not hasattr(index, "getListDataSizes"):
            raise ValueError(
                "LargestPlacementStrategy requires index.getListDataSizes() "
                "(available on GpuIndexIVFFlat and IndexShardsIVF)"
            )

        # Get per-list sizes via Python wrapper (returns numpy array)
        import faiss
        sizes = faiss.get_list_data_sizes(index)
        sized = [
            (int(i), int(sizes[i]))
            for i in range(min(nlist, len(sizes)))
            if int(sizes[i]) > 0
        ]
        if not sized:
            return []

        # Sort by size descending (Decreasing part of BFD)
        sized.sort(key=lambda x: x[1], reverse=True)

        # Get chunk info if available
        chunk_info = self._get_chunk_info(index, config)
        if not chunk_info:
            # Fallback: simple descending order, let engine handle pool-full
            return [lid for lid, _ in sized]

        # BFD placement
        return self._bfd_placement(sized, chunk_info)

    def _get_chunk_info(self, index: Any, config: Any) -> List[Dict]:
        """Get chunk free space information."""
        try:
            import faiss
            # Use provided resources or try to get from config
            resources = self._resources
            if resources is None and hasattr(config, '_gpu_resources'):
                resources = config._gpu_resources[0] if config._gpu_resources else None
            if resources is None:
                return []

            device = getattr(index, '_device', 0)
            if hasattr(faiss, 'get_chunk_info'):
                return faiss.get_chunk_info(resources, device)
            return []
        except Exception:
            return []

    def _bfd_placement(self, sized: List[Tuple[int, int]],
                       chunk_info: List[Dict]) -> List[int]:
        """Best Fit Decreasing placement algorithm.

        For each IVF list (sorted by size descending), find the chunk with
        smallest remaining free space that can fit the list. Stop when no
        chunk can accommodate the next list.
        """
        result = []

        # Track remaining free space per chunk
        chunk_free = {ci['chunk_id']: ci['free_bytes'] for ci in chunk_info}

        for lid, size in sized:
            # Find best-fit chunk (smallest free space that can fit)
            best_chunk = None
            best_remaining = float('inf')

            for chunk_id, free in chunk_free.items():
                if free >= size and free < best_remaining:
                    best_chunk = chunk_id
                    best_remaining = free

            if best_chunk is not None:
                result.append(lid)
                chunk_free[best_chunk] -= size
            else:
                # No chunk can fit this list; stop placement
                break

        return result


class FrequencyPlacementStrategy(BasePlacementStrategy):
    """Load IVF lists in descending order of historical probe frequency.

    NOTE: Loads a JSON frequency map from stats_path (or the default
    config/default.json next to this file). JSON format: {"list_id": count, ...}.
    Lists with higher counts are loaded first.

    Args:
        stats_path: Path to the frequency JSON. None = config/default.json.
    """

    def __init__(self, stats_path: Optional[str] = None):
        self._stats_path: Optional[Path] = Path(stats_path) if stats_path else None

    def get_candidate_ids(self, index: Any, config: Any) -> List[int]:
        nlist = int(getattr(index, "nlist", 0))
        if nlist <= 0:
            return []

        path = self._stats_path or (
            Path(__file__).resolve().parent / "config" / "default.json"
        )
        try:
            with open(path, encoding="utf-8") as f:
                freq_map = json.load(f)
        except Exception as exc:
            raise ValueError(
                f"FrequencyPlacementStrategy failed to load stats from {path}"
            ) from exc

        items: List[tuple] = []
        for k, v in freq_map.items():
            try:
                lid, freq = int(k), int(v)
            except Exception:
                continue
            if 0 <= lid < nlist and freq > 0:
                items.append((lid, freq))

        if not items:
            return []
        items.sort(key=lambda x: x[1], reverse=True)
        return [lid for lid, _ in items]


class StatsRestorePlacementStrategy(BasePlacementStrategy):
    """Restore hot IVF lists from a prior session's activation stats snapshot.

    NOTE: Reads a JSON file produced by FaissEngine.save_activation_stats().
    JSON format: {"list_id": {"probe_count": N, "last_probe_ts": T}, ...}.
    Enables warm-start: re-populate GPU with the same hot lists from the previous run.

    Args:
        stats_path: Path to the activation stats JSON (required).
        sort_by:    "probe_count" (frequency) or "last_probe_ts" (recency).
    """

    def __init__(self, stats_path: str, sort_by: str = "probe_count"):
        if not stats_path:
            raise ValueError("stats_path must be provided for StatsRestorePlacementStrategy")
        valid_sort_keys = {"probe_count", "last_probe_ts"}
        if sort_by not in valid_sort_keys:
            raise ValueError(f"sort_by must be one of {valid_sort_keys}, got {sort_by!r}")
        self._stats_path = Path(stats_path)
        self._sort_by = sort_by

    def get_candidate_ids(self, index: Any, config: Any) -> List[int]:
        nlist = int(getattr(index, "nlist", 0))
        if nlist <= 0:
            return []

        try:
            with open(self._stats_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            raise ValueError(
                f"StatsRestorePlacementStrategy failed to load {self._stats_path}"
            ) from exc

        items: List[tuple] = []
        for k, entry in data.items():
            try:
                lid = int(k)
                val = int(entry.get(self._sort_by, 0))
            except Exception:
                continue
            if 0 <= lid < nlist and val > 0:
                items.append((lid, val))

        if not items:
            return []
        items.sort(key=lambda x: x[1], reverse=True)
        return [lid for lid, _ in items]


class ProfileBFDPlacementStrategy(BasePlacementStrategy):
    """Hot-profile candidate selection for chunk-aware BFD initialization.

    The strategy chooses the hot candidate pool in descending profile score.
    The engine preserves this value order while relying on the pool allocator's
    best-fit behavior for contiguous chunk placement, so startup residency is
    hot-aware instead of merely size-aware within the hot pool.
    """

    def __init__(
        self,
        profile_path: Optional[str] = None,
        profile_required: Any = True,
        candidate_pool_size: Any = 0,
        min_score: Any = 0.0,
        resources: Any = None,
    ) -> None:
        del resources
        self._profile_path = Path(profile_path) if profile_path else DEFAULT_HOT_PROFILE_PATH
        self._profile_required = str(profile_required).lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        self._candidate_pool_size = max(0, int(candidate_pool_size or 0))
        self._min_score = float(min_score or 0.0)
        self.profile: Dict[str, Any] = {}

    @property
    def profile_path(self) -> Path:
        return self._profile_path

    def _load_profile(self) -> Dict[str, Any]:
        try:
            with self._profile_path.open(encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            if not self._profile_required:
                return {}
            raise ValueError(
                f"ProfileBFDPlacementStrategy failed to load {self._profile_path}"
            ) from exc
        if not isinstance(data, dict):
            if not self._profile_required:
                return {}
            raise ValueError(
                f"ProfileBFDPlacementStrategy expected JSON object in {self._profile_path}"
            )
        return data

    @staticmethod
    def _scores_from_profile(data: Dict[str, Any]) -> Dict[int, float]:
        raw = data.get("scores") or data.get("frequency") or {}
        out: Dict[int, float] = {}
        if isinstance(raw, dict):
            items = raw.items()
        elif isinstance(raw, list):
            items = enumerate(raw)
        else:
            items = []
        for key, value in items:
            try:
                lid = int(key)
                score = float(value)
            except Exception:
                continue
            out[lid] = score
        return out

    def get_candidate_ids(self, index: Any, config: Any) -> List[int]:
        nlist = int(getattr(index, "nlist", 0))
        if nlist <= 0:
            return []

        data = self._load_profile()
        if not data:
            return LargestPlacementStrategy().get_candidate_ids(index, config)
        self.profile = dict(data)

        profile_nlist = data.get("nlist")
        try:
            profile_nlist_int = int(profile_nlist)
        except Exception:
            profile_nlist_int = 0
        if profile_nlist_int > 0 and profile_nlist_int != nlist:
            if self._profile_required:
                raise ValueError(
                    "ProfileBFDPlacementStrategy nlist mismatch: "
                    f"profile={profile_nlist_int}, index={nlist}, path={self._profile_path}"
                )
            return LargestPlacementStrategy().get_candidate_ids(index, config)

        scores = self._scores_from_profile(data)
        items: List[Tuple[int, float]] = [
            (int(lid), float(score))
            for lid, score in scores.items()
            if 0 <= int(lid) < nlist and float(score) > self._min_score
        ]
        if not items:
            if self._profile_required:
                raise ValueError(
                    f"ProfileBFDPlacementStrategy found no positive scores in {self._profile_path}"
                )
            return LargestPlacementStrategy().get_candidate_ids(index, config)

        items.sort(key=lambda x: (x[1], -x[0]), reverse=True)
        # 0 means "use every positive-score list in the profile".  Capping at
        # nprobe is attractive for small-budget smoke tests, but it leaves
        # large pools under-filled once the top-nprobe hot set is exhausted.
        if self._candidate_pool_size > 0:
            items = items[: self._candidate_pool_size]
        return [lid for lid, _ in items]


# NOTE: Strategy registry: maps lowercase name → strategy class.
# Register custom strategies: PLACEMENT_REGISTRY["my_strategy"] = MyClass
PLACEMENT_REGISTRY: Dict[str, Type[BasePlacementStrategy]] = {
    "none": NonePlacementStrategy,
    "random": RandomPlacementStrategy,
    "largest": LargestPlacementStrategy,
    "frequency": FrequencyPlacementStrategy,
    "stats_restore": StatsRestorePlacementStrategy,
    "profile_bfd": ProfileBFDPlacementStrategy,
}


def get_placement_strategy(spec: Any, **kwargs: Any) -> BasePlacementStrategy:
    """Factory: resolve a placement strategy from a name, instance, or None.

    NOTE: Accepts:
      - None / "" / "none" → NonePlacementStrategy (no preloading)
      - str name           → looked up in PLACEMENT_REGISTRY; kwargs forwarded to ctor
      - BasePlacementStrategy instance → returned as-is

    Args:
        spec:   Strategy specification (see above).
        **kwargs: Constructor kwargs forwarded when spec is a string name.

    Raises:
        ValueError: If spec is a string not found in PLACEMENT_REGISTRY,
                    or if spec is an unsupported type.
    """
    if spec is None or (isinstance(spec, str) and spec.strip().lower() in {"", "none"}):
        return NonePlacementStrategy()
    if isinstance(spec, BasePlacementStrategy):
        return spec
    if isinstance(spec, str):
        name = spec.strip().lower()
        cls = PLACEMENT_REGISTRY.get(name)
        if cls is None:
            raise ValueError(
                f"unsupported placement strategy: {spec!r}. "
                f"Available: {sorted(PLACEMENT_REGISTRY)}"
            )
        return cls(**kwargs)
    raise ValueError(
        f"invalid placement strategy spec: {spec!r}. "
        "Expected None, str, or BasePlacementStrategy instance."
    )
