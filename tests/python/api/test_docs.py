"""Every public class, member and function appears on an API reference page
(``docs/api/*.rst``). A failure means the pages are stale: rerun
``python docs/scripts/build_api_pages.py`` (or add the function by hand to
``docs/api/plots.rst`` / ``io.rst``)."""

import inspect
from pathlib import Path

import pytest

import geopyv_dev as gp
import geopyv_dev.calibration as cal
import geopyv_dev.speckle.deformation as deformation
import geopyv_dev.speckle.material as material

API = Path(__file__).resolve().parents[3] / "docs" / "api"
MODULES = [gp, cal, material, deformation]


def _pages():
    if not API.is_dir():
        pytest.skip("docs/api not found (installed package without the repository)")
    return "\n".join(p.read_text() for p in API.glob("*.rst"))


def _public():
    seen = set()
    for module in MODULES:
        for name in getattr(module, "__all__", []):
            obj = getattr(module, name)
            if inspect.ismodule(obj) or id(obj) in seen:
                continue
            seen.add(id(obj))
            yield name, obj


def test_every_public_member_documented():
    pages = _pages()
    missing = []
    for name, obj in _public():
        if inspect.isclass(obj):
            if f":: {name}" not in pages:
                missing.append(name)
            missing += [f"{name}.{m}" for m in vars(obj)
                        if not m.startswith("_") and f":: {name}.{m}\n" not in pages]
        elif f" {name}\n" not in pages and f".{name}\n" not in pages:
            missing.append(name)
    assert not missing, f"not on any API page: {missing}"
