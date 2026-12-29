"""Policy tests for the PyPI publishing workflow."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
PUBLISH_WORKFLOW = ROOT / ".github" / "workflows" / "publish.yml"
RELEASING_DOC = ROOT / "RELEASING.md"
ARTIFACT = "python-package-distributions"
PUBLISHERS = ("publish-testpypi", "publish-pypi")
# What building distributions looks like in a step; the shared gate's Build job does it.
BUILDS = re.compile(
    r"\bpython -m build\b|\buv build\b|\bactions/setup-python@|\bactions/upload-artifact@"
)


def _load_publish_workflow() -> dict[str, Any]:
    # BaseLoader keeps every scalar a string, so the `on:` key stays `on` rather than True.
    return yaml.load(PUBLISH_WORKFLOW.read_text(), Loader=yaml.BaseLoader)  # noqa: S506  # BaseLoader keeps `on:` a string


def _jobs() -> dict[str, Any]:
    return _load_publish_workflow()["jobs"]


def _needs_set(job: dict[str, Any]) -> set[str]:
    raw_needs = job["needs"]
    return {raw_needs} if isinstance(raw_needs, str) else set(raw_needs)


def _builds(step: dict[str, Any]) -> bool:
    """Whether a step builds distributions; a comment line runs nothing."""
    commands = [
        line for line in str(step.get("run", "")).splitlines() if not line.lstrip().startswith("#")
    ]
    return bool(BUILDS.search(" ".join([str(step.get("uses", "")), *commands])))


@pytest.mark.parametrize(
    ("step", "builds"),
    [
        ({"run": "uv build\ntwine check dist/*"}, True),
        ({"run": "python -m build --sdist"}, True),
        ({"uses": "actions/upload-artifact@v7"}, True),
        ({"run": "  # python -m build comment\nls dist"}, False),
    ],
)
def test_a_build_step_is_told_from_a_comment_naming_one(
    step: dict[str, Any], *, builds: bool
) -> None:
    assert _builds(step) is builds


def test_the_publishing_workflow_builds_nothing_itself() -> None:
    """A release ships the distributions the shared gate built, not a second build of its own."""
    building = [
        f"{name}: {step.get('uses', step.get('run', ''))}"
        for name, job in _jobs().items()
        for step in job.get("steps", [])
        if _builds(step)
    ]

    assert building == []


@pytest.mark.parametrize("job", PUBLISHERS)
def test_each_index_receives_the_distributions_ci_built(job: str) -> None:
    """Each publish job downloads the checked distributions artifact from the shared gate."""
    spec = _jobs()[job]
    download = next(
        step
        for step in spec["steps"]
        if str(step.get("uses", "")).startswith("actions/download-artifact@")
    )

    assert "verify-fresh-install" in _needs_set(spec)
    assert download["with"]["name"] == ARTIFACT
    assert download["with"]["path"] == "dist/"


def test_publish_workflow_does_not_create_releases_on_push() -> None:
    """No commit or tag push should create a GitHub release by itself."""
    workflow = _load_publish_workflow()

    assert "push" not in workflow["on"]


def test_manual_release_target_generates_release_notes() -> None:
    """Only an explicit manual release target should generate release notes."""
    workflow = _load_publish_workflow()

    workflow_inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    target_options = workflow_inputs["target"]["options"]
    release_job = workflow["jobs"]["create-github-release"]
    release_step = release_job["steps"][-1]

    assert "github-release" in target_options
    assert "version_tag" in workflow_inputs
    assert "check-release" in _needs_set(release_job)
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


def test_every_release_checks_the_distributions_against_its_tag() -> None:
    """A release or PyPI run checks the version against the tag using substrax's shared action."""
    jobs = _jobs()
    gate_sha = str(jobs["verify-fresh-install"]["uses"]).rsplit("@", maxsplit=1)[1]
    check = jobs["check-release"]
    steps = check["steps"]
    download = next(
        step for step in steps if str(step.get("uses", "")).startswith("actions/download-artifact@")
    )
    verify = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("avitai/substrax/.github/actions/check-release@")
    )

    assert _needs_set(check) == {"verify-fresh-install"}
    assert check["if"] == (
        "github.event_name == 'release' || github.event.inputs.target == 'pypi' || "
        "github.event.inputs.target == 'github-release'"
    )
    assert download["with"] == {"name": ARTIFACT, "path": "dist/"}
    assert verify["uses"] == f"avitai/substrax/.github/actions/check-release@{gate_sha}"
    assert verify["with"] == {
        "target": "${{ github.event.inputs.target }}",
        "version-tag": "${{ github.event.inputs.version_tag }}",
    }
    assert "run" not in verify


def test_publish_pypi_waits_for_manual_release_creation() -> None:
    """PyPI publishing waits for the gate, tag check, and manual release creation."""
    publish_job = _jobs()["publish-pypi"]
    condition = publish_job["if"]

    assert publish_job["needs"] == [
        "verify-fresh-install",
        "check-release",
        "create-github-release",
    ]
    assert "needs.build.result" not in condition
    assert "needs.verify-fresh-install.result == 'success'" in condition
    assert "needs.check-release.result == 'success'" in condition
    assert "needs.create-github-release.result == 'success'" in condition
    assert "needs.create-github-release.result == 'skipped'" in condition


def test_publish_workflow_verifies_unlocked_fresh_wheel_install() -> None:
    """Publish must call substrax's shared python-gates build gate before upload."""
    jobs = _jobs()
    verify = jobs["verify-fresh-install"]

    uses = str(verify.get("uses", ""))
    assert re.fullmatch(
        r"avitai/substrax/\.github/workflows/python-gates\.yml@[0-9a-f]{40}",
        uses,
    ), f"verify-fresh-install must call python-gates.yml pinned by full commit SHA, got {uses!r}"
    assert "steps" not in verify
    params = verify.get("with") or {}
    assert params.get("package") == "calibrax"
    assert params.get("only-build") == "true"
    modules = str(params.get("import-modules", "")).split()
    assert "calibrax" in modules
    assert "flax.nnx" in modules

    for downstream in ("check-release", "publish-testpypi", "publish-pypi"):
        assert "verify-fresh-install" in _needs_set(jobs[downstream]), downstream


def test_releasing_docs_describe_generated_release_note_automation() -> None:
    """Human release docs should match the automated tag-push release path."""
    releasing = RELEASING_DOC.read_text()

    assert "No commit or tag push creates a release by itself" in releasing
    assert "softprops/action-gh-release@v3" in releasing
    assert "generate_release_notes: true" in releasing
    assert "target=github-release" in releasing
    assert "refs/tags/v<version>" in releasing
    assert "python-package-distributions" in releasing
