# Decisions

## 001 - Development tooling
- Context: A project for detecting steel defects, implemented as a service based on experimental work, is being developed on WSL Ubuntu within its own dedicated environment.
- Decision: Initialized a project by using `uv` and added tools: `mypy`, `ruff`, `.pre-commit`, `pytest`  & configured at `pyproject.toml` & configured `CI` using `GitHubActions`
- Why:
    - `uv` for creating environments due to its provided comfort features and ecosystem
    - `mypy`: best tool for mismatch annotations cases
    - `ruff`: tool where linter and formatter integrated together and have high productivity
    - `.pre-commit`: for pre-commit hooks, to detect code violations on commit stage before pushing
    - `pytest`: tool for writing tests in python
    - `GitHubActions`: CI part: Necessary practice for integrating code, running checks on actions. GitHubActions runs code checks on actions in GitHub and doesn't let it get to main branch
