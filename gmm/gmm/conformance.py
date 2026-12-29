"""Registration-time conformance checks for connectors.

These are the lightweight checks the registry runs when a component kind is
registered or a component is instantiated: the factory must be a real connector
and its declared ``CapabilityProfile`` must be internally consistent. The deep
SHM byte-contract conformance kit (running a connector against the MemInfo /
ServingInfo layouts) is a separate, heavier facility.
"""

from typing import Any, List, Optional, Sequence

from .connectors.base import ComponentConnector
from .exceptions import ConformanceError
from .types import (
    MEM_INFO_FIELDS,
    MemoryConfig,
    MemoryInfo,
    ShmStateField,
    capability_profile_problems,
)

_KNOWN_DTYPES = frozenset(
    {
        "int8", "int16", "int32", "int64",
        "uint8", "uint16", "uint32", "uint64",
        "float32", "float64", "bool",
    }
)


def check_factory_conformance(kind: str, factory: Any) -> None:
    """Reject a factory that is not a ``ComponentConnector`` subclass."""
    if not (isinstance(factory, type) and issubclass(factory, ComponentConnector)):
        raise ConformanceError(
            f"connector kind '{kind}': factory {factory!r} is not a "
            f"ComponentConnector subclass"
        )


def check_capabilities_conformance(kind: str, capabilities: Any) -> None:
    """Reject an undeclared or contradictory capability profile."""
    if capabilities is None:
        raise ConformanceError(
            f"connector kind '{kind}' declares no CapabilityProfile"
        )
    problems = capability_profile_problems(capabilities)
    if problems:
        raise ConformanceError(
            f"connector kind '{kind}' declares an ill-formed capability profile: "
            + "; ".join(problems)
        )


def check_connector_conformance(kind: str, connector: ComponentConnector) -> None:
    """Validate an instantiated connector's declared capabilities and SHM layout."""
    check_capabilities_conformance(kind, getattr(connector, "capabilities", None))
    layout_problems = connector_layout_problems(connector)
    if layout_problems:
        raise ConformanceError(
            f"connector kind '{kind}' declares a non-conformant SHM layout: "
            + "; ".join(layout_problems)
        )


def connector_layout_problems(connector_or_cls: Any) -> List[str]:
    """Return SHM-layout problems for a connector's declared state layouts.

    A registered connector MUST declare a ``mem_info_layout`` (the required
    MemInfo byte-contract): a missing/``None`` layout is a conformance problem,
    and a declared layout is validated against the shared ``MEM_INFO_FIELDS``
    base contract. ``serving_info_layout`` is optional (only components that
    publish serving telemetry declare it) but, when declared, is validated too.
    """
    problems: List[str] = []
    mem_layout = getattr(connector_or_cls, "mem_info_layout", None)
    if mem_layout is None:
        problems.append(
            "mem_info: no MemInfo layout declared (a connector must declare "
            "mem_info_layout satisfying the MEM_INFO_FIELDS byte-contract)"
        )
    else:
        problems.extend(
            f"mem_info: {p}"
            for p in shm_layout_problems(mem_layout, base_contract=MEM_INFO_FIELDS)
        )
    serving_layout = getattr(connector_or_cls, "serving_info_layout", None)
    if serving_layout is not None:
        problems.extend(
            f"serving_info: {p}" for p in shm_layout_problems(serving_layout)
        )
    return problems


def check_connector_layout(connector_or_cls: Any) -> None:
    """Raise ``ConformanceError`` if a connector's declared SHM layout is ill-formed."""
    problems = connector_layout_problems(connector_or_cls)
    if problems:
        name = getattr(connector_or_cls, "component_name", None) or getattr(
            connector_or_cls, "__name__", repr(connector_or_cls)
        )
        raise ConformanceError(
            f"connector '{name}' declares a non-conformant SHM layout: "
            + "; ".join(problems)
        )


# --------------------------------------------------------------------------- #
# SHM field-layout conformance (MemInfo / ServingInfo byte-contracts)
# --------------------------------------------------------------------------- #

def shm_layout_problems(
    fields: Sequence[ShmStateField],
    base_contract: Optional[Sequence[ShmStateField]] = None,
) -> List[str]:
    """Return a list of well-formedness problems for an SHM field layout.

    Checks that offsets are non-negative, sizes positive, dtypes known, and that
    no two fields overlap. When ``base_contract`` is given, the layout's leading
    fields must match it exactly (byte-for-byte) — this is how a component's
    MemInfo superset is validated against the shared 3-field base contract.
    """
    problems: List[str] = []
    if not fields:
        return ["layout has no fields"]

    for f in fields:
        if f.offset < 0:
            problems.append(f"field '{f.name}' has negative offset {f.offset}")
        if f.size <= 0:
            problems.append(f"field '{f.name}' has non-positive size {f.size}")
        if f.dtype not in _KNOWN_DTYPES:
            problems.append(f"field '{f.name}' has unknown dtype '{f.dtype}'")

    # Overlap check over offset-sorted fields.
    ordered = sorted(fields, key=lambda x: x.offset)
    for prev, nxt in zip(ordered, ordered[1:]):
        if nxt.offset < prev.offset + prev.size:
            problems.append(
                f"field '{nxt.name}' (offset {nxt.offset}) overlaps '{prev.name}' "
                f"(offset {prev.offset}, size {prev.size})"
            )

    if base_contract is not None:
        if len(fields) < len(base_contract):
            problems.append(
                f"layout has {len(fields)} fields, fewer than the "
                f"{len(base_contract)}-field base contract"
            )
        else:
            for actual, exp in zip(fields, base_contract):
                if (
                    actual.offset != exp.offset
                    or actual.size != exp.size
                    or actual.dtype != exp.dtype
                    or actual.name != exp.name
                ):
                    problems.append(
                        f"base-contract field '{exp.name}' mismatch: expected "
                        f"(name={exp.name}, offset={exp.offset}, size={exp.size}, "
                        f"dtype={exp.dtype}), got (name={actual.name}, "
                        f"offset={actual.offset}, size={actual.size}, dtype={actual.dtype})"
                    )
    return problems


def check_shm_layout(
    name: str,
    fields: Sequence[ShmStateField],
    base_contract: Optional[Sequence[ShmStateField]] = None,
) -> None:
    """Raise ``ConformanceError`` if the SHM field layout ``name`` is ill-formed."""
    problems = shm_layout_problems(fields, base_contract=base_contract)
    if problems:
        raise ConformanceError(
            f"SHM layout '{name}' is non-conformant: " + "; ".join(problems)
        )


# --------------------------------------------------------------------------- #
# Behavioral connector conformance (budget-bounds / release-ack)
# --------------------------------------------------------------------------- #

def connector_contract_problems(
    connector: ComponentConnector,
    memory_config: MemoryConfig,
) -> List[str]:
    """Return a list of behavioral-contract problems for an in-process connector.

    Exercises budget-bounds and release-acknowledgement against the connector's
    declared granularity:

    - elastic components honour a set budget within ``[min, max]`` and never drop
      silently below ``min_guarantee``; a reduction is reflected by the reported
      budget (release-acknowledgement);
    - atomic components report only points in their declared ``BudgetDomain``;
      an infeasible partial request is rejected rather than honoured verbatim.
    """
    problems: List[str] = []
    caps = getattr(connector, "capabilities", None)
    problems.extend(f"capability: {p}" for p in capability_profile_problems(caps))

    stats = connector.get_memory_stats()
    if not isinstance(stats, MemoryInfo):
        problems.append(
            f"get_memory_stats() returned {type(stats).__name__}, expected MemoryInfo"
        )
        return problems

    lo = int(memory_config.min_guarantee)
    hi = int(memory_config.max_limit)

    if caps is not None and caps.is_atomic:
        domain = connector.get_budget_domain()
        if domain.minimum_bytes != lo or domain.maximum_bytes != hi:
            problems.append(
                "atomic: declared budget domain disagrees with MemoryConfig bounds"
            )
        if not domain.is_discrete:
            problems.append("atomic: budget domain is not discrete")
        connector.set_memory_budget(hi)
        if int(connector.get_current_budget()) != hi:
            problems.append("atomic: full budget was not honoured (expected full_size)")
        connector.set_memory_budget(lo)
        if int(connector.get_current_budget()) != lo:
            problems.append("atomic: lower residency budget was not honoured")
        partial = (lo + hi) // 2 if hi > lo else hi // 2
        try:
            connector.set_memory_budget(partial)
        except Exception:
            pass
        got = int(connector.get_current_budget())
        if got not in domain.discrete_points_bytes:
            problems.append(
                f"atomic: partial budget {partial} was honoured verbatim as {got} "
                f"(must remain in {domain.discrete_points_bytes})"
            )
    else:
        mid = (lo + hi) // 2 if hi > lo else lo
        connector.set_memory_budget(mid)
        if int(connector.get_current_budget()) != mid:
            problems.append("elastic: a set budget within [min, max] was not reflected")
        # release-acknowledgement: a reduction must be *reflected*, not ignored.
        # A connector that keeps reporting the pre-reduction budget fails here.
        connector.set_memory_budget(lo)
        if int(connector.get_current_budget()) != lo:
            problems.append(
                "elastic: budget reduction was not acknowledged "
                "(connector still reports the pre-reduction budget)"
            )
        # floor: below min_guarantee must be refused or clamped, never silently below.
        try:
            connector.set_memory_budget(lo - 1)
        except Exception:
            pass  # raising is a valid way to enforce the floor
        if int(connector.get_current_budget()) < lo:
            problems.append("elastic: budget dropped silently below min_guarantee")
    return problems


def check_connector_contract(
    connector: ComponentConnector,
    memory_config: MemoryConfig,
) -> None:
    """Raise ``ConformanceError`` if the connector violates its behavioral contract."""
    problems = connector_contract_problems(connector, memory_config)
    if problems:
        raise ConformanceError(
            f"connector '{connector.component_name}' failed the conformance kit: "
            + "; ".join(problems)
        )
