Quantities, strains and time
============================

What ``Particle`` and ``Field`` measure, and the names the plots use for it.

Plot quantities
---------------

``contour``, ``history`` and ``trace`` name what they show with a quantity:

.. list-table::
   :header-rows: 1

   * - Quantity
     - Meaning
     - Unit
   * - ``u``, ``v``, ``displacement_magnitude``
     - Displacement components and size
     - px, or the calibration's units
   * - ``eps_xx``, ``eps_yy``, ``eps_xy``, ``eps_vol``
     - Strain components (tensor shear), volumetric strain
     - \-
   * - ``eps_1``, ``eps_2``, ``gamma_max``, ``theta_principal``
     - Principal strains, maximum shear strain, principal direction
     - \- (``theta_principal``: rad)
   * - ``rotation``
     - Rigid rotation of the material (polar decomposition of F)
     - deg
   * - ``gamma_max_gradient``
     - Size of the spatial gradient of ``gamma_max`` (``Field.contour`` only:
       it needs the neighbouring particles)
     - per px (or unit)

Any quantity can be followed by

- ``_accumulated``: the sum of the size of every step instead of the net change
  (a particle sheared forwards then back has a net shear of zero but an
  accumulated shear that is not);
- ``_rate``: per second, from the image times (below). Strain rates are in /s,
  velocities in px/s (or units/s).

e.g. ``"gamma_max_accumulated_rate"``. ``image_range=(start, stop)`` (half-open)
picks part of the test; every step is measured from the previous image.

Strain measures and frames
--------------------------

Strains are not stored: a particle keeps its measured steps and derives strain
on request, in any measure:

- ``"true"`` (the default): logarithmic steps added up;
- ``"small"``: ``sym(F − I)``;
- ``"green_lagrange"``: ``½(FᵀF − I)``;
- ``"hencky"``: ``ln U``.

``Particle.strain(measure, frame)`` returns ``(n_images, k)`` and
``Field.strain(measure, frame)`` ``(n_particles, n_images, k)``.
``frame="cartesian"`` gives ``[eps_xx, eps_yy, eps_xy, eps_vol]`` (``k = 4``);
``frame="principal"`` gives ``[eps_1, eps_2, gamma_max, theta_principal,
eps_vol]`` (``k = 5``). Compression is positive; ``eps_vol`` is ``−ln J`` for
true and Hencky strain and the trace for small and Green–Lagrange strain. The
plots take the measure as ``measure=``.

Image times
-----------

``Subset``, ``Mesh`` and ``Sequence`` take ``time=``: a time step in seconds,
one time per image, or ``None`` to read timestamps from the image file names
(:doc:`../tutorials/04_sequence`). The results then carry:

- ``Subset.time``, ``Mesh.time``: ``(reference, target)`` image times in
  seconds, or ``None``;
- ``Sequence.time``, ``Particle.time``, ``Field.time``: the time of every image
  as a 1-D array, or ``None``;
- ``time_source``: ``"given"``, ``"filename (<format>)"`` or ``"none"``.

Without times everything works except the ``_rate`` quantities and
``rate=True``.
