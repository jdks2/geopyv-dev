"""What a :class:`geopyv_dev.Speckle` image shows: ``Sand``, ``Clay`` or
``Synthetic`` (Gaussian grains, kept for comparison). ``Sand`` and ``Clay``
also describe the soil for ``soil_properties=`` on ``Subset``, ``Mesh`` and
``Sequence``."""

from .._geopyv_dev import _speckle_material as _m

Sand = _m.Sand
Clay = _m.Clay
Synthetic = _m.Synthetic

__all__ = ["Sand", "Clay", "Synthetic"]
