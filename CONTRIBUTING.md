# Contributing to memwell

Thanks for helping. Small, focused pull requests are easiest to review.

## Setup

```bash
git clone https://github.com/Skelf-Research/memwell
cd memwell
uv sync
uv run pytest
```

## Before you open a pull request

- `uv run ruff check .` and `uv run ruff format --check .` pass.
- `uv run pytest` passes, and new behaviour has a test. Tests use the hash embedder, so they
  need no network or model downloads; please keep it that way.
- If you change the HTTP API, update the API table in `README.md`.

## Releasing

1. Move the `[Unreleased]` entries in `CHANGELOG.md` under a new `## [X.Y.Z] - YYYY-MM-DD` heading
   and bump `version` in `pyproject.toml`.
2. Tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`.
3. The Release workflow publishes a GitHub Release with that changelog section as its notes.
   It fails if the section is missing.

## Issues

Bug reports should include what you ran, what you expected and what happened. Issues labelled
`good first issue` are a good place to start.

By contributing you agree that your work is released under the MIT License.
