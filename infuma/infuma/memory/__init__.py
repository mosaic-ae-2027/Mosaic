"""
Memory management module for InfUMA Manager.

Provides cross-component memory orchestration with priority support.

NOTE: Removed CrossComponentAllocator (redundant with policy/strategies.py)
and MemoryStatsCollector (redundant with monitoring/resource_monitor.py).
"""

from .orchestrator import MemoryOrchestrator

__all__ = [
    "MemoryOrchestrator",
]
