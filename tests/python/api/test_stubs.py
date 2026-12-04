"""The ``.pyi`` stubs (written by ``tools/generate_stubs.py``) match the
package at runtime: the same public names, members, argument names, kinds
and defaults. A failure means the stubs are stale: rerun the generator."""

import ast
import importlib
import inspect
from pathlib import Path

import pytest

import geopyv_dev

PACKAGE = Path(geopyv_dev.__file__).parent
MODULES = {
    "geopyv_dev": "__init__.pyi",
    "geopyv_dev.calibration": "calibration.pyi",
    "geopyv_dev.plots": "plots.pyi",
    "geopyv_dev.speckle": "speckle/__init__.pyi",
    "geopyv_dev.speckle.material": "speckle/material.pyi",
    "geopyv_dev.speckle.deformation": "speckle/deformation.pyi",
}
KIND = {
    inspect.Parameter.POSITIONAL_ONLY: "positional",
    inspect.Parameter.POSITIONAL_OR_KEYWORD: "positional",
    inspect.Parameter.VAR_POSITIONAL: "*",
    inspect.Parameter.KEYWORD_ONLY: "keyword",
    inspect.Parameter.VAR_KEYWORD: "**",
}


def _stub(module_name):
    """``{name: node}`` of a stub's top level (imports by their bound name)."""
    tree = ast.parse((PACKAGE / MODULES[module_name]).read_text())
    names = {}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            names[node.name] = node
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.asname:  # `import x as x`: a re-export
                    names[alias.asname] = node
    return names


def _stub_params(node):
    a = node.args
    out = [(p.arg, "positional", False) for p in [*a.posonlyargs, *a.args]]
    n_defaults = len(a.defaults)
    out = [(name, kind, i >= len(out) - n_defaults) for i, (name, kind, _) in enumerate(out)]
    if a.vararg:
        out.append((a.vararg.arg, "*", False))
    out += [(p.arg, "keyword", d is not None) for p, d in zip(a.kwonlyargs, a.kw_defaults)]
    if a.kwarg:
        out.append((a.kwarg.arg, "**", False))
    return out


def _runtime_params(obj, add_self=False):
    sig = inspect.signature(obj)
    out = [(p.name, KIND[p.kind], p.default is not inspect.Parameter.empty) for p in sig.parameters.values()]
    if add_self and (not out or out[0][0] not in ("self", "cls")):
        out.insert(0, ("self", "positional", False))
    return out


def _public(module):
    return list(getattr(module, "__all__", [n for n in vars(module) if not n.startswith("_")]))


def _cases():
    for module_name in MODULES:
        yield pytest.param(module_name, id=module_name)


@pytest.mark.parametrize("module_name", _cases())
def test_public_names(module_name):
    module = importlib.import_module(module_name)
    assert set(_stub(module_name)) == set(_public(module))


@pytest.mark.parametrize("module_name", _cases())
def test_signatures(module_name):
    module = importlib.import_module(module_name)
    stub = _stub(module_name)
    for name in _public(module):
        obj, node = getattr(module, name), stub[name]
        if isinstance(node, ast.FunctionDef):
            assert _stub_params(node) == _runtime_params(obj), name
        elif isinstance(node, ast.ClassDef):
            members = {n.name: n for n in node.body if isinstance(n, ast.FunctionDef)}
            public = {m for m in vars(obj) if not m.startswith("_")}
            assert set(members) - {"__init__"} == public, name
            for m, n in members.items():
                if m == "__init__":
                    init = obj.__dict__.get("__init__")
                    runtime = _runtime_params(init) if inspect.isfunction(init) else _runtime_params(obj, add_self=True)
                    assert _stub_params(n) == runtime, f"{name}.__init__"
                elif any(isinstance(d, ast.Name) and d.id == "property" for d in n.decorator_list):
                    member = vars(obj)[m]
                    assert not callable(member) or isinstance(member, property), f"{name}.{m}"
                else:
                    assert _stub_params(n) == _runtime_params(getattr(obj, m), add_self=True), f"{name}.{m}"
