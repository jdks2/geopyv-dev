"""Shared machinery for the explicit Python classes.

Each Python class (``Subset``, ``Mesh``, ...) wraps one compiled object in
``self._inner`` and declares every public member of its compiled class(es):
``_result("name")`` for a read-only getter, ``_method("name")`` for a method,
or an ordinary ``def`` where the Python layer does more than forward. Members
deliberately left undeclared are listed in the class's ``_internal``; the
parity test (``tests/python/api/test_parity.py``) fails on anything else, so
nothing is reachable only through hidden forwarding.

Docstrings and signatures are copied from the compiled members when the class
is created, so ``help()``, Sphinx and IDEs see them. Compiled objects returned
by a member (e.g. the meshes of a ``Sequence``) come back wrapped in their
Python class.
"""

import inspect

# compiled class -> Python class, filled as each _Object subclass is created
_PYTHON_CLASS = {}


def _wrap(raw):
    """Wrap a compiled object (or a list of them) in its Python class; pass
    anything else through unchanged."""
    cls = _PYTHON_CLASS.get(type(raw))
    if cls is not None:
        return cls._new_from_inner(raw)
    if isinstance(raw, list) and raw and type(raw[0]) in _PYTHON_CLASS:
        return [_wrap(item) for item in raw]
    return raw


def _compiled_member(owner, name):
    """The first compiled class of ``owner`` that has ``name``."""
    for core_type in owner._core_types:
        member = getattr(core_type, name, None)
        if member is not None:
            return member
    raise AttributeError(f"{owner.__name__}: no compiled member {name!r} to declare")


class _result:
    """Declare a read-only getter forwarded to the compiled object."""

    def __set_name__(self, owner, name):
        compiled = _compiled_member(owner, name)

        def fget(obj):
            return _wrap(getattr(obj._inner, name))

        fget.__name__ = name
        fget.__qualname__ = f"{owner.__name__}.{name}"
        setattr(owner, name, property(fget, doc=compiled.__doc__))


class _method:
    """Declare a method forwarded to the compiled object."""

    def __set_name__(self, owner, name):
        compiled = _compiled_member(owner, name)

        def method(obj, *args, **kwargs):
            return _wrap(getattr(obj._inner, name)(*args, **kwargs))

        method.__name__ = name
        method.__qualname__ = f"{owner.__name__}.{name}"
        method.__doc__ = compiled.__doc__
        try:
            method.__signature__ = inspect.signature(compiled)
        except (TypeError, ValueError):
            pass
        setattr(owner, name, method)


class _plot:
    """Declare a plot method: ``plots.<function>(self, ...)``, with the
    function's signature (its first argument becoming ``self``) and docstring."""

    def __init__(self, function):
        self.function = function

    def __set_name__(self, owner, name):
        function = self.function

        def method(obj, *args, **kwargs):
            return function(obj, *args, **kwargs)

        method.__name__ = name
        method.__qualname__ = f"{owner.__name__}.{name}"
        method.__doc__ = function.__doc__
        signature = inspect.signature(function)
        first, *rest = signature.parameters.values()
        method.__signature__ = signature.replace(parameters=[first.replace(name="self"), *rest])
        setattr(owner, name, method)


class _Object:
    """Base for the Python classes that wrap one compiled object."""

    _core_types = ()
    _internal = frozenset()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for core_type in cls._core_types:
            _PYTHON_CLASS[core_type] = cls

    @classmethod
    def _new_from_inner(cls, inner):
        obj = cls.__new__(cls)
        obj._inner = inner
        return obj

    def __repr__(self):
        return repr(self._inner)
