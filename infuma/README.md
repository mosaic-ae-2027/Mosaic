# InfUMA - Priority-Aware Manager for Multi-Component Memory Orchestration

InfUMA provides unified memory management across arbitrary process components (faiss, kvcached, etc.) through IPC mechanisms.

## Features

- **Multi-Component Support**: Register and manage faiss, kvcached, and custom components
- **Priority Tiers**: CRITICAL, HIGH, NORMAL, LOW priorities with preemption
- **IPC Abstraction**: Shared Memory (POSIX) and Unix Domain Sockets
- **Memory Orchestration**: Cross-component allocation with emergency reclamation
- **Policy Enforcement**: QoS monitoring and violation detection
- **CLI Interface**: Rich terminal UI with real-time monitoring
- **Daemon Mode**: Background service with JSON-RPC API

## Installation

```bash
# Basic installation
pip install infuma

# With CLI support
pip install infuma[cli]

# Development install
pip install -e ".[all]"
```

## Quick Start

```python
from infuma import InfUMAManager
from infuma.types import (
    ComponentType,
    CompositeIpcConfig,
    MemoryConfig,
    PriorityTier,
    ShmIpcConfig,
)

# Create Manager
manager = InfUMAManager()

# Register Faiss component
faiss_handle = manager.register(
    name="faiss-index-0",
    component_type=ComponentType.FAISS,
    ipc_config=ShmIpcConfig(device_ids=[0, 1]),
    memory_config=MemoryConfig(
        min_guarantee=4*1024**3,   # 4GB
        max_limit=16*1024**3,      # 16GB
        priority_tier=PriorityTier.HIGH
    )
)

# Register KVCached component (CRITICAL priority)
kv_handle = manager.register(
    name="kvcached-llama",
    component_type=ComponentType.KVCACHED,
    ipc_config=CompositeIpcConfig(
        shm_name="kvcached_vLLM_1234",
        tp_size=4
    ),
    memory_config=MemoryConfig(
        min_guarantee=8*1024**3,
        max_limit=32*1024**3,
        priority_tier=PriorityTier.CRITICAL,
        preemption_enabled=False
    )
)

# Priority-aware memory allocation
result = manager.allocate_memory(
    component="kvcached-llama",
    bytes_requested=2*1024**3,
    priority_boost=True
)

print(f"Allocated: {result.allocated_bytes} bytes")
if result.preempted_from:
    print(f"Preempted from: {result.preempted_from}")
```

## CLI Usage

The CLI uses a daemon-based architecture. The daemon maintains the component registry and all CLI commands communicate with it via Unix sockets.

```bash
# 1. Start the daemon (in foreground or background)
infuma daemon start &

# Verify daemon is running
infuma daemon status

# 2. Register components (persisted in daemon)
infuma component register faiss-index-0 --type faiss --device-ids 0,1 --priority high
infuma component register kvcached-llama --type kvcached --ipc-name kvcached_vLLM_1234 --priority critical

# 3. List components (shows all registered in daemon)
infuma component list

# 4. Check memory status
infuma memory stats

# 5. Allocate memory with priority boost
infuma memory alloc kvcached-llama 4GB --priority-boost

# 6. Check policy violations
infuma policy violations

# 7. Stop daemon when done
infuma daemon stop

# Show help
infuma --help
```

**Note**: All component management commands require the daemon to be running. If you see "Daemon not running", start it with `infuma daemon start`.

## Architecture

```
┌─────────────────────────────────────────┐
│           InfUMAManager                  │
├─────────────────────────────────────────┤
│  ┌─────────┐ ┌────────────┐ ┌────────┐  │
│  │ Registry│ │Orchestrator│ │ Policy │  │
│  └─────────┘ └────────────┘ └────────┘  │
├─────────────────────────────────────────┤
│  ┌─────────┐ ┌────────────┐ ┌────────┐  │
│  │ Connectors│ │IPC Backends│ │Health  │  │
│  │ - Faiss │ │ - SHM      │ │Monitor │  │
│  │ - KVCached│ - Socket  │ └────────┘  │
│  └─────────┘ └────────────┘             │
└─────────────────────────────────────────┘
```

## Priority Tiers

| Tier | Preemption | Use Case |
|------|------------|----------|
| CRITICAL | No | LLM serving, production inference |
| HIGH | Yes | Search engines, analytics |
| NORMAL | Yes | Background tasks |
| LOW | Yes | Batch processing, training |

## Development

```bash
# Run tests
pytest

# Run specific test
pytest tests/test_manager.py

# Format code
black infuma/
ruff check infuma/

# Type checking
mypy infuma/
```

## Documentation

- [Design Guide](docs/design_guide.md)
- [CLI Guide](docs/cli_guide.md)

## License

MIT License - see LICENSE file for details.
