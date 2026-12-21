# Releasing

RejuvenateKit publishes to PyPI through GitHub's OIDC trusted publishing, so no API token
is ever stored in the repository or in Actions secrets. The workflow is
`.github/workflows/publish.yml`.

## One-time setup (a repository owner must do this)

Claude cannot do this part: PyPI projects and GitHub environments are account-level
settings.

1. **Create the PyPI trusted publisher.** On PyPI, under *Your projects → Publishing* (or
   *Account → Publishing* for a project that does not exist yet), add a pending publisher:

   | Field | Value |
   |---|---|
   | PyPI project name | `rejuvenatekit` |
   | Owner | `weston-wang` |
   | Repository name | `RejuvenationKit` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

2. **Do the same on TestPyPI**, with environment name `testpypi`. This is what makes the
   dry run below possible.

3. **Create the GitHub environments.** In *Settings → Environments*, add `pypi` and
   `testpypi`. Protection rules are optional; a required reviewer on `pypi` is a
   reasonable precaution, since that environment is what authorises a real publish.

No secrets are added in either step. Trusted publishing exchanges a short-lived GitHub
OIDC token for an upload token at publish time.

## Dry run before the first real release

Run the *Publish to PyPI* workflow manually (*Actions → Publish to PyPI → Run workflow*)
with `target = testpypi`. It builds, validates, installs the built wheel into a clean
virtual environment, runs the command line from it, and uploads to TestPyPI. Then check
the result from outside the repository:

```bash
python -m venv /tmp/check && /tmp/check/bin/pip install \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ rejuvenatekit
/tmp/check/bin/rejuvenatekit reprogramming --help
```

TestPyPI will not accept the same version twice, so a repeat dry run needs a bumped
version.

## Cutting a release

1. Update `version` in `pyproject.toml`, `__version__` in `src/rejuvenatekit/__init__.py`
   and the `version`/`date-released` fields in `CITATION.cff`, and move the `Unreleased`
   section of `CHANGELOG.md` under the new number.
2. Merge that to `main` and confirm CI is green.
3. Create a GitHub release whose tag is `v<version>` — the workflow refuses to build if
   the tag and the package version disagree.
4. Publishing starts automatically. The run builds, validates with `twine check --strict`,
   installs the wheel and exercises the CLI before anything is uploaded.

## Archiving a release

Enable the Zenodo GitHub integration for the repository before the first release that
should have a DOI; Zenodo archives each published release and mints a DOI from
`CITATION.cff`. Add the resulting concept DOI to `CITATION.cff` and to the README badge
row once it exists.
