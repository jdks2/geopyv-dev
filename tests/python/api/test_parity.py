"""
Parity between the Python classes and the compiled classes they wrap.

Every public member of a compiled class must be declared on its Python class
(or listed in that class's ``_internal``), so nothing is reachable only through
hidden forwarding; and every declared member must exist at runtime.
"""

import pytest

import geopyv_dev as gp
from geopyv_dev._objects import _Object

WRAPPED = [gp.Subset, gp.Mesh, gp.Sequence, gp.Particle, gp.Field, gp.Validation, gp.Calibration]


def _public(names):
    return {n for n in names if not n.startswith("_")}


def _private(names):
    return {n for n in names if n.startswith("_") and not n.startswith("__")}


def _declared(cls):
    names = set()
    for klass in cls.__mro__:
        if klass in (_Object, object):
            continue
        names |= _public(vars(klass))
    return names


@pytest.mark.parametrize("cls", WRAPPED, ids=lambda c: c.__name__)
def test_every_compiled_member_is_declared(cls):
    compiled = set()
    for core_type in cls._core_types:
        compiled |= _public(dir(core_type))
    missing = compiled - _declared(cls) - set(cls._internal)
    assert not missing, f"{cls.__name__} does not declare {sorted(missing)}"


@pytest.mark.parametrize("cls", WRAPPED, ids=lambda c: c.__name__)
def test_every_private_compiled_member_is_declared(cls):
    # single-underscore compiled members (used by the plots) are declared too
    compiled = set()
    for core_type in cls._core_types:
        compiled |= _private(dir(core_type))
    declared = set()
    for klass in cls.__mro__:
        declared |= _private(vars(klass))
    missing = compiled - declared
    assert not missing, f"{cls.__name__} does not declare {sorted(missing)}"


@pytest.mark.parametrize("cls", WRAPPED, ids=lambda c: c.__name__)
def test_internal_lists_only_compiled_members(cls):
    compiled = set()
    for core_type in cls._core_types:
        compiled |= _public(dir(core_type))
    stale = set(cls._internal) - compiled
    assert not stale, f"{cls.__name__}._internal lists unknown members {sorted(stale)}"


@pytest.mark.parametrize("cls", WRAPPED, ids=lambda c: c.__name__)
def test_no_attribute_forwarding(cls):
    assert "__getattr__" not in vars(cls), f"{cls.__name__} forwards attributes"


def test_each_compiled_class_maps_to_its_python_class():
    # Building compiled objects needs images, so check the mapping _wrap uses.
    from geopyv_dev._objects import _PYTHON_CLASS, _wrap

    for cls in WRAPPED:
        for core_type in cls._core_types:
            assert _PYTHON_CLASS[core_type] is cls
    assert _wrap([1, 2]) == [1, 2]
    assert _wrap(None) is None
