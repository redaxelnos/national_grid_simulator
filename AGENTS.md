# AGENTS.md

## Local Verification Commands

Run these commands from the repository root before opening a pull request. They match the checks executed in `.github/workflows/ci.yml`.

### 1. Install Python Dependencies (Python 3.11)

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install ruff==0.17.6
```

### 2. Lint and Format Check (Ruff)

```bash
ruff check .
ruff format --check .
```

### 3. Syntax Compilation Check

```bash
python -m py_compile national_grid_simulator.py
```

### 4. Dependency Import Smoke Check

Do not import `national_grid_simulator.py` directly in smoke checks because it invokes top-level Streamlit UI calls and runtime `DATABASE_URL` lookups. Verify all declared runtime dependencies instead:

```bash
python -c "
import streamlit
import streamlit_folium
import folium
import pydeck
import pandas
import numpy
import shapely
import requests
import psycopg2
print('All national_grid_simulator dependencies imported successfully')
"
```

## Additional Local Code Quality Checks

Run pre-commit hooks or auto-format with Ruff locally:

```bash
pre-commit run --all-files
ruff format .
```

## Standards

- Ruff configuration is defined in `pyproject.toml` (pinned to `ruff==0.17.6` in CI and `.pre-commit-config.yaml`).
- Do not disable lint rules, add `# noqa` suppressions for fixable issues, or mask failures with `--exit-zero`.
