"""Policy tests for the PyPI publishing workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
PUBLISH_WORKFLOW = ROOT / ".github" / "workflows" / "publish.yml"
RELEASING_DOC = ROOT / "RELEASING.md"


def _load_publish_workflow() -> dict[str, object]:
    # BaseLoader keeps every scalar a string, so the `on:` key stays `on` rather than True.
    return yaml.load(PUBLISH_WORKFLOW.read_text(), Loader=yaml.BaseLoader)  # noqa: S506  # BaseLoader keeps `on:` a string


def test_publish_workflow_does_not_create_releases_on_push() -> None:
    """No commit or tag push should create a GitHub release by itself."""
    workflow = _load_publish_workflow()

    assert "push" not in workflow["on"]  # type: ignore[operator]


def test_manual_release_target_generates_release_notes() -> None:
    """Only an explicit manual release target should generate release notes."""
    workflow = _load_publish_workflow()

    workflow_inputs = workflow["on"]["workflow_dispatch"]["inputs"]  # type: ignore[index]
    target_options = workflow_inputs["target"]["options"]
    release_job = workflow["jobs"]["create-github-release"]  # type: ignore[index]
    release_step = release_job["steps"][-1]

    assert "github-release" in target_options
    assert "version_tag" in workflow_inputs
    assert release_job["if"] == (
        "github.event_name == 'workflow_dispatch' && github.event.inputs.target == 'github-release'"
    )
    assert release_job["permissions"]["contents"] == "write"
    # Pinned to a major version on purpose: this is the action that publishes releases,
    # so a major bump should be a deliberate edit here rather than something that rides
    # in unnoticed. Updated to v3 with the dependabot bump that moved the workflow.
    assert release_step["uses"] == "softprops/action-gh-release@v3"
    assert release_step["with"]["generate_release_notes"] == "true"
    assert release_step["with"]["tag_name"] == "${{ github.event.inputs.version_tag }}"


def test_publish_pypi_waits_for_manual_release_creation() -> None:
    """Manual generated-release publishing must wait for release creation and fresh-install."""
    workflow = _load_publish_workflow()

    publish_job = workflow["jobs"]["publish-pypi"]  # type: ignore[index]
    condition = publish_job["if"]

    assert publish_job["needs"] == ["build", "verify-fresh-install", "create-github-release"]
    assert "github.event.inputs.target == 'github-release'" in condition
    assert "needs.create-github-release.result == 'success'" in condition
    assert "needs.verify-fresh-install.result == 'success'" in condition


def test_publish_workflow_verifies_unlocked_fresh_wheel_install() -> None:
    """Publish must test the built wheel in an isolated, lockfile-free environment before upload."""
    workflow = _load_publish_workflow()
    jobs: dict[str, Any] = workflow["jobs"]  # type: ignore[assignment]
    verify = jobs["verify-fresh-install"]

    needs_verify = verify["needs"]
    assert ({needs_verify} if isinstance(needs_verify, str) else set(needs_verify)) == {"build"}
    assert not any(
        str(step.get("uses", "")).startswith("actions/checkout@") for step in verify["steps"]
    )
    run_scripts = "\n".join(str(step.get("run", "")) for step in verify["steps"])
    assert "uv run --isolated --no-project --no-config" in run_scripts
    assert "import calibrax" in run_scripts
    assert "from flax import nnx" in run_scripts

    for downstream in ("create-github-release", "publish-testpypi", "publish-pypi"):
        raw_needs = jobs[downstream]["needs"]
        downstream_needs = {raw_needs} if isinstance(raw_needs, str) else set(raw_needs)
        assert "verify-fresh-install" in downstream_needs, downstream


def test_releasing_docs_describe_generated_release_note_automation() -> None:
    """Human release docs should match the automated tag-push release path."""
    releasing = RELEASING_DOC.read_text()

    assert "No commit or tag push creates a release by itself" in releasing
    assert "softprops/action-gh-release@v3" in releasing
    assert "generate_release_notes: true" in releasing
    assert "target=github-release" in releasing
