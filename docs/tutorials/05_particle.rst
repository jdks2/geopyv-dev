05 — Particle: strain-path tracking
======================================

A solved ``Sequence`` (:doc:`04_sequence`) gives you displacements at the mesh's
subsets, for each pair, relative to whatever reference image that particular pair
used. That last part is the catch: :doc:`04_sequence` showed that the reference
image can change mid-sequence (``reference_updating``) — which is exactly what
large-deformation correlation needs, but it means the raw per-pair displacements
aren't directly stackable into one continuous strain history. ``Particle`` is the
object that does that stacking properly: it interpolates displacement from the
mesh at a point (not necessarily a subset) and integrates it across every pair,
tracking whichever reference was actually used each time.

This tutorial covers: the Lagrangian and Eulerian descriptions, constructing and
solving a ``Particle``, its strains, and plotting its history and path.

Lagrangian vs Eulerian description
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

There are two ways to interpret "displacement at a point" across several images,
selected with the ``description`` argument:

**Lagrangian (``description="lagrangian"`` — default)**

The particle **moves with the material**. Its position updates after each
step using the displacement at its *current* position::

   image 0:  x₀ = [500, 500]
   image 1:  x₁ = x₀ + u(x₀)   ←  displacement evaluated at x₀
   image 2:  x₂ = x₁ + u(x₁)   ←  displacement evaluated at the new position x₁

**Eulerian (``description="eulerian"``)**

The particle **stays fixed in space**; the displacement at its original position
is evaluated fresh every image::

   image 0:  x₀ = [500, 500]
   image 1:  u(x₀)
   image 2:  u(x₀)   ←  always the same reference point

Constructing a ``Particle``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   particle = gp.Particle(
       sequence,                        # a solved Sequence or Mesh
       [500.0, 500.0],                  # initial position [x, y], px — need not be at a subset
       description="lagrangian",        # or "eulerian"
   )

   particle_eul = gp.Particle(sequence, [500.0, 500.0], description="eulerian")

``initial_displacement_gradient`` (a 2×2 array, ``[i][j] = du_i/dx_j``) gives
the particle a starting displacement gradient; it defaults to zero.

Solve
------

.. code-block:: python

   particle.solve()                                   # strain_method="overlapping_subsets"
   particle_eul.solve(strain_method="element_subsets")

At each step the particle takes its displacement and displacement gradient from
the subsets around it. ``strain_method`` says which:

- ``"overlapping_subsets"`` (default): every subset whose local mask holds the
  particle. Each subset's own result is evaluated at the particle and the results
  are averaged, nearer subsets weighing more.
- ``"element_subsets"``: the subsets at the corners of the mesh element the
  particle is in, blended with the element's weights. This gives a lower
  displacement error.

Both skip subsets that subset adaptivity has cut away from the particle.
``calibration=`` reports everything in object units (:doc:`08_calibration`).

Results
--------

What a solved ``Particle`` gives you
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   print(particle.n_images)                     # number of images
   print(particle.displacements.shape)          # (n_images, 2) — [u, v] since the first image
   print(particle.deformation_gradients.shape)  # (n_images, 2, 2) — F = I + du/dX since the first image
   print(particle.strain().shape)               # (n_images, 4) — [eps_xx, eps_yy, eps_xy, eps_vol]
   print(particle.strain("hencky", "principal").shape)  # (n_images, 5) — [eps_1, eps_2, gamma_max, theta_principal, eps_vol]
   print(particle.time)                         # (n_images,) — time of each image, seconds (None if untimed)
   print(particle.reference_image_indices)      # the image each image was measured against

Row *k* of every array is image *k* of the sequence.

A particle stores only what was measured: each step's displacement and gradient,
and the image it was measured against. Strains are worked out from those when
asked for. ``strain(measure, frame)`` takes

- ``measure``: ``"true"`` (default; logarithmic strain added up over the
  steps), ``"small"`` (``sym(F − I)``), ``"green_lagrange"`` (``½(FᵀF − I)``)
  or ``"hencky"`` (``ln U``);
- ``frame``: ``"cartesian"`` (``[eps_xx, eps_yy, eps_xy, eps_vol]``, ``eps_xy``
  the tensor shear, half the engineering shear) or ``"principal"``
  (``[eps_1, eps_2, gamma_max, theta_principal, eps_vol]``).

Compression is positive. ``eps_vol`` follows each measure's own definition:
``−ln J`` for true and Hencky strain, the trace for small and Green–Lagrange
strain.

Plotting
~~~~~~~~~~

Plots name what they show with a **quantity**: ``"u"``, ``"v"``,
``"displacement_magnitude"``, ``"eps_xx"``, ``"eps_yy"``, ``"eps_xy"``,
``"eps_vol"``, ``"eps_1"``, ``"eps_2"``, ``"gamma_max"``,
``"theta_principal"`` or ``"rotation"`` (the material's rigid rotation, in
degrees: positive from x towards y, which on an image, whose y axis points down,
is clockwise), optionally followed by

- ``_accumulated``: add up the size of every step instead of taking the net
  change (a particle sheared forwards then back has a net shear of zero but an
  accumulated shear that is not);
- ``_rate``: per second, using the image times (:doc:`04_sequence`).

Both can be used together, in that order: ``"gamma_max_accumulated_rate"``.
Every step is measured from the previous image. ``image_range=(start, stop)``
(half-open, like a slice; default every image) limits a plot to part of the test.

.. code-block:: python

   particle.inspect()                                  # initial position on the first image

   # history(): against time (image number if the sequence has no times).
   # One quantity or a list; each is the change since the range's first image.
   particle.history("u")
   particle.history(["u", "v"])
   particle.history(["eps_1", "eps_2", "gamma_max"], measure="hencky")
   particle.history("gamma_max_accumulated")
   particle.history(["eps_xx", "eps_yy"], image_range=(2, 6))

   # With _rate, the rate over each step, drawn as steps
   particle.history(["eps_xx_rate", "eps_yy_rate", "eps_xy_rate"])

   # trace(): the particle's path, each segment coloured by the quantity over that step
   particle.trace("eps_xy")
   particle.trace("eps_xy_rate")
   particle.trace("time")                              # ... or by when it got there

Save and reload
~~~~~~~~~~~~~~~~~

.. code-block:: python

   particle.save("data/particle.pyv")
   particle_loaded = gp.load("data/particle.pyv")

Following a particle in the GUI
---------------------------------

.. note::
   A short screen recording of this workflow will be added here.

1. Switch to the **Particles** tab and click **New**.
2. Pick the solved **Sequence**, then under **Coordinate** click **Place point ▶**
   and click the particle's starting position on the image.
3. Choose the **Description** (Lagrangian / Eulerian), the **Strain method**
   (Overlapping subsets / Element subsets) and the **Units** (pixels or a
   calibration), and click **Run**.
4. Once solved, the plot panel offers **History** (several quantities at once,
   against time or image number), **Trace** (the path, coloured by a quantity or by
   time) and **Inspect**, with the strain measure, the ``_accumulated`` / ``_rate``
   options and the image range of ``history`` and ``trace`` above.

Key takeaways
--------------

- ``Particle`` exists because a ``Sequence``'s reference image can change
  mid-sequence — it turns per-pair, possibly-different-reference
  displacements into one continuous strain path.
- ``"lagrangian"`` follows the material point; ``"eulerian"`` re-samples the
  same fixed location in every image.
- A particle stores only the measured steps; ``strain(measure, frame)`` works
  out true, small, Green–Lagrange or Hencky strain, Cartesian or principal, on
  request.
- Plot quantities take ``_accumulated`` and ``_rate``; ``image_range`` picks
  part of the test.

**Next:** :doc:`06_field` — placing many particles at once for a full spatial
strain picture.
