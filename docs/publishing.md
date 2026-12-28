# Publishing and citation

RejuvenateKit releases are built by GitHub Actions and published to PyPI with Trusted
Publishing. The workflow uses short-lived OpenID Connect credentials and requires no stored PyPI
API token.

## One-time maintainer setup

Create a pending Trusted Publisher for the `rejuvenatekit` project on PyPI with these exact
values:

| Field | Value |
|---|---|
| Owner | `weston-wang` |
| Repository | `RejuvenationKit` |
| Workflow filename | `publish.yml` |
| Environment | `pypi` |

Create a GitHub environment named `pypi`. Requiring a reviewer for that environment is strongly
recommended so publishing remains a deliberate action.

Enable the repository in Zenodo before publishing the GitHub release. Zenodo reads
`CITATION.cff` and archives each enabled release; after the first archive, add its concept DOI to
the README and package metadata.

## Release checklist

1. Update the version in `pyproject.toml`, `src/rejuvenatekit/__init__.py`, and `CITATION.cff`.
2. Add a dated changelog entry and update `date-released` in `CITATION.cff`.
3. Run Ruff, formatting, strict mypy, pytest, the documentation build, and `python -m build`.
4. Confirm `python -m twine check dist/*` passes.
5. Commit and push the release preparation.
6. Create a GitHub release whose tag is exactly `v<package-version>`.
7. Approve the protected `pypi` environment deployment, if configured.
8. Verify installation in a clean environment with
   `python -m pip install rejuvenatekit==<package-version>`.
9. Verify the Zenodo archive and update citation links when necessary.

The publishing workflow rejects a GitHub release whose tag does not match the version declared in
`pyproject.toml`. PyPI versions are immutable: never reuse a version after it has been uploaded.

## The documentation site

`.github/workflows/docs.yml` builds the site with `mkdocs build --strict` on every pull request
and publishes it from `main` to GitHub Pages. One repository setting switches it on, and only an
owner can do it: *Settings → Pages → Build and deployment → Source: GitHub Actions*. Until then
the build still runs as a check and nothing is published, so the workflow is safe to merge before
the setting is changed.

The package name and the repository name differ -- the distribution is `rejuvenatekit`, the
repository is `RejuvenationKit` -- and the trusted publisher matches on the repository name
exactly, so copy it from the table above rather than from the package metadata.

## Installing an unpublished source snapshot

Before the next version is tagged or appears on PyPI, install the current branch directly. Pin the
resulting commit SHA in a reproducible study environment:

```bash
python -m pip install \
  "rejuvenatekit[visualization] @ git+https://github.com/weston-wang/RejuvenationKit.git@main"
```

## Citation

Use GitHub's **Cite this repository** control or the metadata in `CITATION.cff`. Once Zenodo has
archived the project, prefer the DOI for the exact software version used in an analysis. Record
the RejuvenateKit version in every exported audit bundle and research report.
