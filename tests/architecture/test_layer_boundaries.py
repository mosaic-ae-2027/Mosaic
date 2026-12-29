from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    result: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            result.add(node.module)
        elif isinstance(node, ast.Import):
            result.update(alias.name for alias in node.names)
    return result


def _python_files(path: Path) -> list[Path]:
    return sorted(item for item in path.rglob("*.py") if "tests" not in item.parts)


def _assert_no_import_prefixes(path: Path, forbidden: tuple[str, ...]) -> None:
    violations = {
        str(source.relative_to(ROOT)): sorted(
            name
            for name in _imports(source)
            if any(name == prefix or name.startswith(f"{prefix}.") for prefix in forbidden)
        )
        for source in _python_files(path)
    }
    violations = {name: imports for name, imports in violations.items() if imports}
    assert violations == {}


def _literal_assignment(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"missing assignment: {path}:{name}")


def test_ams_is_independent_of_component_and_allocation_layers() -> None:
    _assert_no_import_prefixes(
        ROOT / "ams",
        ("cmm", "gmm", "kvcached", "experiments.ame"),
    )


def test_gmm_public_online_contract_is_component_opaque() -> None:
    _assert_no_import_prefixes(
        ROOT / "gmm/gmm/online",
        ("ams", "cmm", "kvcached", "experiments.ame"),
    )


def test_cmm_core_and_kvcached_adapter_do_not_depend_on_experiments() -> None:
    _assert_no_import_prefixes(ROOT / "cmm", ("experiments.ame",))
    _assert_no_import_prefixes(
        ROOT / "kvcached/kvcached/cmm_adapter", ("experiments.ame",)
    )
    _assert_no_import_prefixes(ROOT / "orchestration", ("experiments.ame",))


def test_opencode_runtime_sees_only_the_ams_hook_facade() -> None:
    package = ROOT / "agent_playground/opencode-agent-team/src/opencode_agent_team"
    for filename in ("cli.py", "proxy.py", "runner.py"):
        ams_imports = {
            name for name in _imports(package / filename) if name == "ams"
        }
        assert ams_imports == {"ams"}
    proxy = (package / "proxy.py").read_text(encoding="utf-8")
    runner = (package / "runner.py").read_text(encoding="utf-8")
    for private_type in (
        "ContinuationLeaseCoordinator",
        "SemanticSnapshotPublisher",
        "ComponentBudgetQuote",
    ):
        assert private_type not in proxy
        assert private_type not in runner


def test_online_launcher_uses_only_canonical_controller_entries() -> None:
    launcher = "\n".join(
        (ROOT / path).read_text(encoding="utf-8")
        for path in (
            "scripts/run_multi_ours_online_gmm.sh",
            "scripts/run_multiple_ours_online_gmm.sh",
            "scripts/start_multi_sglang_server_ours.sh",
        )
    )
    assert "orchestration/online_quote_controller.py" in launcher
    assert "orchestration/online_budget_controller.py" in launcher
    assert "control_opencode_v14" not in launcher
    assert "experiments/ame" not in launcher


def test_live_snapshots_are_constant_space_control_surfaces() -> None:
    quote = ROOT / "orchestration/online_quote_controller.py"
    budget = ROOT / "orchestration/online_budget_controller.py"
    assert _literal_assignment(quote, "_ONLINE_SNAPSHOT_DECISIONS") == 1
    assert _literal_assignment(budget, "_ONLINE_SNAPSHOT_DECISIONS") <= 4


def test_generic_runtime_has_no_model_or_backend_identity() -> None:
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for root in (ROOT / "gmm/gmm/online", ROOT / "cmm")
        for path in _python_files(root)
    ).lower()
    for identity in ("qwen3", "qwen4", "qwen8", "opencode-parent", "opencode-child"):
        assert identity not in source
