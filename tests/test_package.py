"""The package's version has one source, ``pyproject.toml``, which the installed package reports."""

from __future__ import annotations

import importlib.metadata
import tomllib
from pathlib import Path

import yaml
from packaging.requirements import Requirement

import calibrax


_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYPROJECT = _REPO_ROOT / "pyproject.toml"
_PUBLISH_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "publish.yml"


def _pyproject() -> dict:
    return tomllib.loads(_PYPROJECT.read_text())


def _declared_version() -> str:
    return _pyproject()["project"]["version"]


def test_the_version_is_the_one_pyproject_declares() -> None:
    assert calibrax.__version__ == _declared_version()


def test_the_version_is_the_installed_distributions() -> None:
    assert calibrax.__version__ == importlib.metadata.version("calibrax")


def test_the_version_is_a_release_string() -> None:
    """MAJOR.MINOR.PATCH, the form the release tags ``vX.Y.Z`` and PyPI use."""
    parts = calibrax.__version__.split(".")

    assert len(parts) == 3
    assert all(part.isdigit() for part in parts)


def test_publish_workflow_verifies_unlocked_fresh_wheel_install() -> None:
    """Publish must test the built wheel in an isolated, lockfile-free environment before upload."""
    workflow = yaml.safe_load(_PUBLISH_WORKFLOW.read_text())
    jobs = workflow["jobs"]
    verify = jobs["verify-fresh-install"]

    needs_verify = verify["needs"]
    assert ({needs_verify} if isinstance(needs_verify, str) else set(needs_verify)) == {"build"}
    assert not any(step.get("uses", "").startswith("actions/checkout@") for step in verify["steps"])
    run_scripts = "\n".join(step.get("run", "") for step in verify["steps"])
    assert "uv run --isolated --no-project --no-config" in run_scripts
    assert "import calibrax" in run_scripts
    assert "from flax import nnx" in run_scripts

    for downstream in ("create-github-release", "publish-testpypi", "publish-pypi"):
        raw_needs = jobs[downstream]["needs"]
        downstream_needs = {raw_needs} if isinstance(raw_needs, str) else set(raw_needs)
        assert "verify-fresh-install" in downstream_needs, downstream
    assert "needs.verify-fresh-install.result == 'success'" in jobs["publish-pypi"]["if"]


def test_jax_dependency_is_capped_below_0_12_2_until_flax_fix_ships() -> None:
    """Core jax/jaxlib and cuda12 extra cap jax below 0.12.2 (avitai/substrax#186, google/flax#5709)."""
    config = _pyproject()
    base = {Requirement(d).name: Requirement(d) for d in config["project"]["dependencies"]}
    for pkg in ("jax", "jaxlib"):
        assert base[pkg].specifier.contains("0.12.1")
        assert not base[pkg].specifier.contains("0.12.2")

    cuda12 = {
        Requirement(d).name: Requirement(d)
        for d in config["project"]["optional-dependencies"]["cuda12"]
    }
    assert cuda12["jax"].specifier.contains("0.12.1")
    assert not cuda12["jax"].specifier.contains("0.12.2")
