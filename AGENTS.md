# AGENTS.md

## Dependency Management

- `pyproject.toml` is the source of truth for direct runtime dependencies (`requires-python = ">=3.11"`).
- `requirements.txt` is an exact-pinned (`==`) lockfile compiled for Linux Python 3.11 (`x86_64-unknown-linux-gnu`) and must use LF line endings. Do not hand-edit `requirements.txt`.

### Regenerating `requirements.txt`

After adding, removing, or modifying a direct dependency in `pyproject.toml`, regenerate `requirements.txt` with:

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt
```

To intentionally upgrade pinned package versions:

```bash
uv pip compile pyproject.toml --upgrade --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt
```

### Verifying the Lockfile Locally

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt && git diff --exit-code requirements.txt
```

Verify LF line endings and exact `==` or 40-character commit-SHA VCS pins (matching `verify-lockfile` in `.github/workflows/ci.yml`):

```bash
python -c "
import re
from pathlib import Path
vcs_pin_re = re.compile(r'^[A-Za-z0-9_.-]+\s*@\s*git\+https://.+@[0-9a-f]{40}(#.*)?$')
data = Path('requirements.txt').read_bytes()
assert b'\r' not in data, 'requirements.txt contains CRLF line endings'
for i, line in enumerate(data.decode('utf-8').splitlines(), 1):
    stripped = line.strip()
    if not stripped or stripped.startswith('#'):
        continue
    assert '==' in stripped or vcs_pin_re.match(stripped), f'Line {i} is not exact-pinned: {line}'
print('requirements.txt format verified (LF + exact == or commit-SHA VCS pins)')
"
```
## Local Verification Commands

Run these commands from the repository root before opening a pull request. They match the consolidated `verify` and `verify-lockfile` jobs executed in `.github/workflows/ci.yml`.

### 1. Install Python Dependencies (Python 3.11)

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install ruff==0.17.6 pytest==9.2.0 pyyaml
```

### 2. Lint and Format Check (Ruff)

```bash
ruff check .
ruff format --check .
```

### 3. Syntax Compilation Check

```bash
python -m compileall -q .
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
import sqlalchemy
import ev_grid_shared
print('All national_grid_simulator dependencies imported successfully')
"
```

### 5. Unit Test Suite

Run the full offline unit and AppTest suite inside the same environment via `python -m pytest` (ensuring the repository root is on `sys.path`). Tests that require live network APIs or a live PostGIS database are tagged with `@pytest.mark.live` or `@pytest.mark.postgis` (enforced with `--strict-markers` in `pyproject.toml`) and excluded from offline CI and scheduled tract-refresh runs using the shared marker filter:

```bash
python -m pytest -v -m "not live and not postgis"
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
