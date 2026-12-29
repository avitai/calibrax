# Releasing Calibrax

Calibrax publishes through `.github/workflows/publish.yml`.
No commit or tag push creates a release by itself. Release timing and versioning
stay under operator control. Every publish builds and checks the distributions
through the shared `substrax` build gate (including unlocked wheel fresh-install
verification) and uploads that checked artifact (`python-package-distributions`);
the workflow builds nothing itself. The manual `target=github-release` workflow
path creates a GitHub Release for an explicit existing tag with
`softprops/action-gh-release@v3` and `generate_release_notes: true`, then
publishes to PyPI with trusted publishing. Publishing an existing GitHub Release
also runs the PyPI upload path.

## Release Checklist

1. Activate the local environment.

   ```bash
   source activate.sh
   ```

2. Bump `version` in `pyproject.toml`, its one source (`calibrax.__version__` reads the installed
   metadata), then run `uv lock` so the lock records it and `uv sync --locked --inexact` so the
   editable install reports it.
3. Update `CHANGELOG.md` by moving unreleased entries under the new version and
   date.
4. Run the release checks.

   ```bash
   uv run pytest
   uv run pre-commit run --all-files
   uv run mkdocs build --strict --clean
   rm -rf dist/
   uv build
   uv run twine check dist/*
   ```

5. Commit the version and changelog updates on a branch and open a pull request. `main` changes
   only through a pull request whose checks passed, merged by rebase:

   ```bash
   gh pr create --base main --fill
   gh pr merge --rebase   # once its checks have passed
   ```

   macOS tests run separately on the nightly schedule (`macos.yml`) and on manual dispatch,
   rather than blocking each release cut.

6. Pull `main` and create and push an annotated tag on the merged release commit. Only the tag is
   pushed: `main` itself changes only through pull requests.

   ```bash
   git switch main
   git pull --ff-only
   target_sha=$(git rev-parse HEAD)
   git tag -a vX.Y.Z -m "calibrax X.Y.Z" "$target_sha"
   git push origin vX.Y.Z
   ```

7. Run `Publish to PyPI` from the tag, with `target=github-release` and `version_tag=vX.Y.Z`:

   ```bash
   gh workflow run publish.yml --ref vX.Y.Z -f target=github-release -f version_tag=vX.Y.Z
   ```

   The workflow builds and checks the distributions through the shared gate,
   then verifies that the distribution version matches the tag (`refs/tags/v<version>`
   and `version_tag` for `target=github-release`), creates the GitHub Release
   with generated release notes, and publishes those same distributions to PyPI.
   A published GitHub Release and a `target=pypi` run stop on the same check.

## Manual Release Recovery

If the manual generated-release workflow is interrupted before creating the
GitHub Release, use GitHub generated notes manually from the exact tagged
commit.

   ```bash
   gh release create vX.Y.Z --target "$target_sha" --generate-notes
   ```

Publishing that release triggers the same PyPI upload workflow.

## TestPyPI

Use the manual `workflow_dispatch` path in `publish.yml` with
`target=testpypi` when validating trusted publishing setup before a real
release.

## PyPI Trusted Publishing

PyPI must trust:

- Owner: `avitai`
- Repository: `calibrax`
- Workflow: `publish.yml`
- Environment: `pypi`

If PyPI rejects the publish with `invalid-publisher`, verify the trusted
publisher registration before looking for repository secrets. The expected
publisher identity is:

```text
repo:avitai/calibrax:environment:pypi
```

For TestPyPI, the expected environment is `testpypi`.
