import re
from pathlib import Path
from unittest.mock import patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = REPO_ROOT / "national_grid_simulator.py"
SECRETS_PATH = REPO_ROOT / ".streamlit" / "secrets.toml"

CARTO_KEY_URL_PATTERN = re.compile(
    r'https://basemaps\.cartocdn\.com/rastertiles/([A-Za-z0-9_\-]+)/\{z\}/\{x\}/\{y\}\.png\?key=([^"\'&\s\\]+)'
)
CANARY_CARTO_KEY = "CANARY_CARTO_KEY_INERT_001"


@pytest.fixture
def temp_secrets_toml():
    """Manage .streamlit/secrets.toml safely and restore original state after each test."""
    existed = SECRETS_PATH.exists()
    original_content = SECRETS_PATH.read_text(encoding="utf-8") if existed else None

    def _write(content: str | None):
        st.cache_resource.clear()
        st.secrets._reset()
        if content is None:
            if SECRETS_PATH.exists():
                SECRETS_PATH.unlink()
        else:
            SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
            SECRETS_PATH.write_text(content, encoding="utf-8")

    try:
        yield _write
    finally:
        st.cache_resource.clear()
        st.secrets._reset()
        if existed and original_content is not None:
            SECRETS_PATH.write_text(original_content, encoding="utf-8")
        elif SECRETS_PATH.exists():
            SECRETS_PATH.unlink()


def _run_app_and_capture_folium_html(basemap_style: str | None = None) -> str:
    captured_html: list[str] = []

    def fake_st_folium(fig, *args, **kwargs):
        captured_html.append(fig.get_root().render())
        return {}

    with patch("streamlit_folium.st_folium", side_effect=fake_st_folium):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.run()
        at.sidebar.radio(key="selection_mode_radio").set_value("Draw Custom Boundary").run()
        if basemap_style is not None:
            captured_html.clear()
            at.sidebar.selectbox(key="basemap_style_selector").select(basemap_style).run()

    assert captured_html, "Expected st_folium to be called with a Folium map"
    return captured_html[-1]


def test_empty_secrets_emits_no_carto_key_in_folium_html(temp_secrets_toml):
    temp_secrets_toml("")
    html = _run_app_and_capture_folium_html()

    assert not CARTO_KEY_URL_PATTERN.findall(html)
    assert "?key=" not in html
    assert "https://basemaps.cartocdn.com/rastertiles/darkmatter/{z}/{x}/{y}.png" in html
    assert "L.Control.Draw" in html


def test_canary_carto_api_key_is_never_leaked_in_folium_html(temp_secrets_toml):
    temp_secrets_toml(f'CARTO_API_KEY = "{CANARY_CARTO_KEY}"\n')
    html = _run_app_and_capture_folium_html()

    assert not CARTO_KEY_URL_PATTERN.findall(html)
    assert "?key=" not in html
    assert CANARY_CARTO_KEY not in html
    assert "https://basemaps.cartocdn.com/rastertiles/darkmatter/{z}/{x}/{y}.png" in html


@pytest.mark.parametrize(
    ("style_label", "expected_slug"),
    [
        ("Voyager", "voyager"),
        ("Positron", "positron"),
        ("Dark Matter", "darkmatter"),
    ],
)
def test_all_basemap_styles_render_keyless_urls_and_draw_controls(
    temp_secrets_toml, style_label, expected_slug
):
    temp_secrets_toml("")
    html = _run_app_and_capture_folium_html(basemap_style=style_label)

    assert not CARTO_KEY_URL_PATTERN.findall(html)
    assert "?key=" not in html
    assert (
        f"https://basemaps.cartocdn.com/rastertiles/{expected_slug}/{{z}}/{{x}}/{{y}}.png" in html
    )
    assert "L.Control.Draw" in html


def test_missing_secrets_file_renders_keyless_tiles_without_crashing(temp_secrets_toml):
    temp_secrets_toml(None)
    html = _run_app_and_capture_folium_html()

    assert not CARTO_KEY_URL_PATTERN.findall(html)
    assert "?key=" not in html
    assert "https://basemaps.cartocdn.com/rastertiles/darkmatter/{z}/{x}/{y}.png" in html
    assert "L.Control.Draw" in html


def test_tile_proxy_url_secret_is_used_without_leaking_carto_key(temp_secrets_toml):
    temp_secrets_toml(
        f'CARTO_API_KEY = "{CANARY_CARTO_KEY}"\n'
        'TILE_PROXY_URL = "https://tiles.example.internal/carto/{style}/{z}/{x}/{y}.png"\n'
    )
    html = _run_app_and_capture_folium_html(basemap_style="Dark Matter")

    assert not CARTO_KEY_URL_PATTERN.findall(html)
    assert "?key=" not in html
    assert CANARY_CARTO_KEY not in html
    assert "https://tiles.example.internal/carto/darkmatter/{z}/{x}/{y}.png" in html
    assert "L.Control.Draw" in html


def test_tile_proxy_url_supports_builtin_openstreetmap_tiles(temp_secrets_toml):
    temp_secrets_toml('TILE_PROXY_URL = "OpenStreetMap"\n')
    html = _run_app_and_capture_folium_html()

    assert not CARTO_KEY_URL_PATTERN.findall(html)
    assert "?key=" not in html
    assert "tile.openstreetmap.org" in html
    assert "L.Control.Draw" in html
