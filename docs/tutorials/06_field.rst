06 — Field: spatial arrangement of particles
==============================================

A ``Field`` places many particles simultaneously across the mesh and solves all
of their strain paths in a single call. Where a ``Particle`` (tutorial 05) tracks
**one material point**, a ``Field`` tracks **every element centroid** — covering the
full volume of the specimen at once, giving a continuous spatial picture of how
strain distributes and concentrates rather than just a reading at one point.

This tutorial covers: particle distribution, ``Field`` setup and solving, accessing
per-particle results, spatial contour plots, and save/load.

Setup
------

.. code-block:: python

   import numpy as np
   import geopyv_dev as gp

   # Reload a solved sequence from the previous tutorial
   sequence = gp.load("data/sequence.pyv")

Distributing particles
~~~~~~~~~~~~~~~~~~~~~~~~

By default ``Field`` places one particle at the centroid of each element of the
first mesh, with volume = element area × ``depth``:

.. code-block:: python

   field = gp.Field(sequence, description="lagrangian", depth=1.0)

To place particles yourself, give ``initial_positions`` and ``volumes``
together:

.. code-block:: python

   field = gp.Field(
       sequence,
       initial_positions = my_positions,   # (N, 2) array, px
       volumes           = my_volumes,     # (N,) array
   )
   print(f"n_particles : {field.n_particles}")

Set ``depth`` to the specimen thickness in physical units once calibration is
applied.

Constructor parameters
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - ``sequence``
     - —
     - Solved ``Sequence`` or ``Mesh``
   * - ``description``
     - ``"lagrangian"``
     - ``"lagrangian"`` (particles move with the material) or ``"eulerian"``
       (fixed in space); see :doc:`05_particle`
   * - ``depth``
     - 1.0
     - Out-of-plane depth; must be > 0
   * - ``initial_positions``
     - ``None``
     - ``(N, 2)`` initial particle positions; if omitted, element centroids
   * - ``volumes``
     - ``None``
     - ``(N,)`` initial particle volumes; given with ``initial_positions``

Solve
------

.. code-block:: python

   field.solve()     # strain_method="overlapping_subsets"; see tutorial 05
   print(f"solved      : {field.solved}")
   print(f"n_particles : {field.n_particles}")
   print(f"n_images    : {field.n_images}")

``field.solve()`` steps through every image, moving all particles in parallel
(one mesh loaded at a time, so large sequences fit in memory).

Results
--------

.. list-table::
   :header-rows: 1

   * - Attribute
     - Shape / type
     - Description
   * - ``field.displacements``
     - ``(n_particles, n_images, 2)``
     - Every particle's ``[u, v]`` since the first image
   * - ``field.strain(measure, frame)``
     - ``(n_particles, n_images, k)``
     - Every particle's strain (see :doc:`05_particle`)
   * - ``field.particle_at(i)``
     - ``Particle``
     - Particle ``i``, with everything a solved ``Particle`` has
   * - ``field.vol_totals``
     - ``(n_images,)``
     - Sum of all particle volumes in each image
   * - ``field.reference_image_indices``
     - list of int
     - The image each image was measured against
   * - ``field.calibration``
     - camera model or ``None``
     - The ``CameraModel`` applied during the solve (``None``: pixels)
   * - ``field.time``
     - ``(n_images,)`` or ``None``
     - Time of each image, seconds (:doc:`04_sequence`)

.. code-block:: python

   p0 = field.particle_at(0)
   print(p0.displacements)                 # (n_images, 2)
   eps = field.strain("true", "cartesian")
   eps_vol_final = eps[:, -1, 3]           # compression positive (true: −ln J)

Plotting
~~~~~~~~~~

Contours, histories and traces take the quantities of :doc:`05_particle` (with
``_accumulated`` and ``_rate``), plus ``"gamma_max_gradient"`` for contours: the
size of the spatial gradient of ``gamma_max``, which picks out the edges of
shear bands. Strains are in ``measure`` (default ``"true"``).

**Contours**

A contour shows one value per particle: the change over ``image_range``
(default the whole test). A range of one image gives that image's own value.

.. code-block:: python

   field.contour("eps_vol", cmap="RdBu_r")              # over the whole test
   field.contour("gamma_max", image_range=(1, 3))       # from image 1 to image 2
   field.contour("gamma_max", image_range=(2, 4))       # the step into image 3
   field.contour("gamma_max_accumulated")               # the size of every step added up
   field.contour("eps_xx_rate")                         # mean strain rate over the test, /s
   field.contour("displacement_magnitude_rate", image_range=(2, 4))   # speed over one step, px/s
   field.contour("u", deformed=True)                    # drawn at the particles' final positions

Two quantities change meaning as rates:

- ``eps_1``, ``eps_2``, ``gamma_max`` and ``theta_principal`` become the
  principal values, maximum shear rate and principal direction of the
  **strain-rate tensor** (the change in strain divided by the time step), not
  the rate of change of the principal strains, which differs whenever the
  principal directions rotate, as they do in a developing shear band.
- ``displacement_magnitude`` becomes the speed, the size of the change in
  displacement per second.

Rates need image times (:doc:`04_sequence`); without them a rate raises an
error saying how to supply them. The colour bar shows the units: ``/s`` for
strain rates, ``px/s`` for velocities.

**One particle against time**

.. code-block:: python

   field.history("u", particle_index=5)
   field.history(["eps_xx_rate", "eps_yy_rate"], particle_index=5)   # drawn as steps

**Paths**

.. code-block:: python

   field.trace("u")          # every path, each segment coloured by u over that step
   field.trace("u_rate")     # ... per second
   field.trace("time")       # ... or by the time each segment ends at

Save and reload
~~~~~~~~~~~~~~~~~

.. code-block:: python

   field.save("data/field.pyv")
   field_loaded = gp.load("data/field.pyv")

Solving a field in the GUI
----------------------------

.. note::
   A short screen recording of this workflow will be added here.

1. Switch to the **Fields** tab and click **New**, and pick the solved **Sequence**.
2. The GUI places the particles on a grid (``initial_positions``) rather than at
   the element centroids: draw a **Boundary ▶** and any **Exclusion ▶** on the
   image, set **Spacing (px)**, and the number of **Particles** is shown, with a
   warning for any outside the mesh. **Regenerate Grid** redraws it.
3. Set the **Description**, **Depth**, **Strain method** and **Units**, and click
   **Run**.
4. Once solved, the plot panel adds **Contour** to the Particles tab's **History**,
   **Trace** and **Inspect**: pick a quantity, strain measure and image range (or
   one step), and draw at the reference or deformed positions. Click a particle and
   **Show history** for its history.

Key takeaways
--------------

- ``Field`` places particles at element centroids by default; give
  ``initial_positions`` and ``volumes`` to place them yourself.
- ``depth`` scales particle volumes for out-of-plane thickness.
- ``field.displacements`` and ``field.strain()`` hold every particle at once;
  ``particle_at(i)`` gives one.
- ``contour``, ``history`` and ``trace`` cover spatial, temporal and path views;
  ``image_range`` picks part of the test, and ``_accumulated``/``_rate`` change
  what is measured.

**Next:** :doc:`07_validation` — checking results against known synthetic deformations
with ``Validation``.
