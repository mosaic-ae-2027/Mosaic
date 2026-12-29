"""
Searchers package for different search implementations.
"""

from enum import Enum

from .base import BaseSearcher


class SearcherType(Enum):
    """Enum for managing available searcher types and their CLI mappings.

    Searcher classes are imported lazily (only the selected one is loaded), so a
    backend's heavy dependencies (e.g. pyserini for BM25, tevatron for FAISS) are
    required only when that backend is actually used.
    """

    BM25 = "bm25"
    FAISS = "faiss"
    REASONIR = "reasonir"
    E5_IVF = "e5_ivf"
    CUSTOM = "custom"  # Your custom searcher class, yet to be implemented

    def __init__(self, cli_name):
        self.cli_name = cli_name

    @classmethod
    def get_choices(cls):
        """Get list of CLI choices for argument parser."""
        return [searcher_type.cli_name for searcher_type in cls]

    @classmethod
    def get_searcher_class(cls, cli_name):
        """Get searcher class by CLI name (imported lazily)."""
        if cli_name == "bm25":
            from .bm25_searcher import BM25Searcher

            return BM25Searcher
        if cli_name == "faiss":
            from .faiss_searcher import FaissSearcher

            return FaissSearcher
        if cli_name == "reasonir":
            from .faiss_searcher import ReasonIrSearcher

            return ReasonIrSearcher
        if cli_name == "e5_ivf":
            from .e5_ivf_searcher import E5IvfSearcher

            return E5IvfSearcher
        if cli_name == "custom":
            from .custom_searcher import CustomSearcher

            return CustomSearcher
        raise ValueError(f"Unknown searcher type: {cli_name}")


__all__ = ["BaseSearcher", "SearcherType"]
