"""Runs the frontend unit tests (tests/frontend/*.test.mjs) with Node.

Skipped when Node.js 18+ is not installed; run them directly with
    node --test tests/frontend/*.test.mjs
"""
import shutil
import subprocess

import pytest

from conftest import ROOT

NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js not installed")
def test_frontend_unit_tests():
    files = sorted(str(p) for p in (ROOT / "tests" / "frontend").glob("*.test.mjs"))
    assert files
    r = subprocess.run([NODE, "--test", *files],
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr


def test_index_has_core_views_and_more_menu():
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'data-view="live"' in html and 'data-view="session"' in html
    for view in ("coach", "alert", "mimic", "compare"):
        assert f'data-view="{view}"' in html, view
    assert "pokeball" not in html.lower()
