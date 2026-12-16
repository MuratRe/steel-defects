# Decisions

## 001 - Development tooling
- Context: A project for detecting steel defects, implemented as a service based on experimental work, is being developed on WSL Ubuntu within its own dedicated environment.
- Decision: Initialized a project by using `uv` and added tools: `mypy`, `ruff`, `.pre-commit`, `pytest`  & configured at `pyproject.toml` & configured `CI` using `GitHubActions`
- Why:
    - `uv`: `uv.lock` pins exact versions of every package, so the same environment is reproduced with one command on the PC, the laptop, in CI and later in Docker. It also installs Python itself, so one tool replaces pip + venv + pyenv.
    - `mypy`: Modules sharing data between each other and mypy finds out types mismatch at their junctions before launching
    - `ruff`: tool where linter and formatter integrated together and have high productivity instead of combination of diffrent tools
    - `pre-commit`: for pre-commit hooks, to detect code violation. Using local launch for mypy, ruff to have equal version locally, on, hooks and CI
    - `pytest`: test for checking correctness of code functionality: Data Converter, API and etc.
    - `GitHubActions`: Checks code in clean machine, catching errors and violations missed by pre-commit hooks
