"""Dependency updates arrive through pull requests the maintainers open, never from a bot.

A version-update bot opens pull requests against ``main`` on its own schedule. None is configured
in this repository. Dependabot alerts stay on: they report advisories and open nothing. External
PyPI dependency promotions observe a 7-day cooldown with internal Avitai siblings exempted, PR wheel
verification pins resolution to ``uv.lock`` via ``-c``, and unpinned upstream compatibility runs
weekly in ``upstream-compat.yml``.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load_workflow(name: str) -> dict:
    return yaml.load(
        (WORKFLOWS / name).read_text(),
        Loader=yaml.BaseLoader,  # noqa: S506  # BaseLoader keeps `on:` as a string
    )


def test_no_dependabot_version_updates_are_configured() -> None:
    """No Dependabot configuration exists, so Dependabot opens no pull request."""
    assert sorted(path.name for path in (ROOT / ".github").glob("dependabot.y*ml")) == []


def test_pyproject_configures_uv_version_floor_and_external_cooldown() -> None:
    """``pyproject.toml`` pins ``uv>=0.13.4`` and a 7-day cooldown with Avitai siblings exempt."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    uv_cfg = pyproject["tool"]["uv"]
    assert uv_cfg["required-version"] == ">=0.13.4"
    assert uv_cfg["exclude-newer"] == "7 days"
    exempt = uv_cfg["exclude-newer-package"]
    assert exempt["calibrax"] is False
    assert exempt["substrax"] is False


def test_build_verification_locks_wheel_install_to_uv_lock_constraints() -> None:
    """PR build verification constrains wheel installs via ``uv export --frozen`` + ``-c``."""
    workflow = _load_workflow("build-verification.yml")
    steps = workflow["jobs"]["build"]["steps"]
    install_runs = [step["run"] for step in steps if "uv pip install" in step.get("run", "")]
    assert len(install_runs) >= 1
    for run_script in install_runs:
        lines = [
            line.strip()
            for line in run_script.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        export_lines = [line for line in lines if line.startswith("uv export ")]
        pip_lines = [line for line in lines if "uv pip install" in line and "dist/*.whl" in line]
        assert len(export_lines) >= 1
        assert len(pip_lines) >= 1
        for line in export_lines:
            assert "--frozen" in line
            assert "--no-dev" in line
            assert "--no-emit-project" in line
        for line in pip_lines:
            assert ' -c "$RUNNER_TEMP/constraints.txt"' in line
            assert " -r " not in line
            assert "--requirement" not in line
            assert "--refresh" not in line


def test_upstream_compat_workflow_is_non_blocking_and_bypasses_cooldown() -> None:
    """Weekly upstream compatibility canary runs off PRs and passes ``--exclude-newer false``."""
    workflow = _load_workflow("upstream-compat.yml")
    triggers = set(workflow["on"])
    assert {"schedule", "workflow_dispatch"} <= triggers
    assert "pull_request" not in triggers
    assert "push" not in triggers

    jobs = workflow["jobs"]
    assert {"fresh-pypi-install", "latest-jax-stack"} <= set(jobs)

    fresh = jobs["fresh-pypi-install"]
    uses = str(fresh.get("uses", ""))
    assert re.fullmatch(
        r"avitai/substrax/\.github/workflows/python-gates\.yml@[0-9a-f]{40}",
        uses,
    ), f"fresh-pypi-install must call python-gates.yml pinned by full commit SHA, got {uses!r}"
    assert "steps" not in fresh
    params = fresh.get("with") or {}
    assert params.get("package") == "calibrax"
    assert params.get("only-build") == "true"
    modules = str(params.get("import-modules", "")).split()
    assert "calibrax" in modules
    assert "flax.nnx" in modules

    latest_runs = "\n".join(step.get("run", "") for step in jobs["latest-jax-stack"]["steps"])
    assert "--exclude-newer false" in latest_runs
