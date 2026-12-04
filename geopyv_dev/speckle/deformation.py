"""How the material in a :class:`geopyv_dev.Speckle` moves, as reached at
the last image: ``Uniform``, ``Rotation``, ``ShearBand`` or
``CircularShear``."""

from .._geopyv_dev import _speckle_deformation as _d

Uniform = _d.Uniform
Rotation = _d.Rotation
ShearBand = _d.ShearBand
CircularShear = _d.CircularShear

__all__ = ["Uniform", "Rotation", "ShearBand", "CircularShear"]
