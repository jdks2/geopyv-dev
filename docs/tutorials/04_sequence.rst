04 — Sequence: multi-image time series
=========================================

A ``Mesh`` (:doc:`03_mesh`) solves one image pair. A ``Sequence`` is a temporal
series of meshes: it walks through every image of a folder, solving each
successive pair and carrying the geometry and each subset's motion forward between
them — the natural extension when you want to track *progressive* deformation
rather than a single before/after snapshot.

This tutorial covers: image timing, reference-image strategy, the sequence
settings, per-pair solving, and extracting/plotting results — including rates —
across a sequence.

Setup
------

Continuing with the canonical shear series (:doc:`01_images_and_masks`) — now
using the full 5-image series rather than just the first and last image:

.. code-block:: python

   import numpy as np
   import geopyv_dev as gp

   boundary_vertices = np.array([
       [300.0, 300.0], [300.0, 700.0], [700.0, 700.0], [700.0, 300.0]
   ])
   boundary = gp.PathRegion(boundary_vertices, region_mask_subsets=False)
   local_mask = gp.Mask(mask_type="local", shape="circle", size=25)
   seed_position = [500.0, 500.0]

Constructing a ``Sequence``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   sequence = gp.Sequence(
       image_dir="images/shear",        # finds shear_0.jpg ... shear_4.jpg
       boundary=boundary,
       target_number_subsets=80,
       element_size=(15.0, 70.0),
       time=0.1,                        # images taken at 10 Hz — see below
   )

The geometry for the first pair is generated immediately, the same as a standalone
``Mesh`` (:doc:`03_mesh`) — no correlation has happened yet.

Image timing
~~~~~~~~~~~~~~

``time`` records when each image was taken, so results can later be plotted as
rates (velocities, strain rates). It takes one of:

- **A number** — the time step between consecutive images, in seconds:
  ``time=0.1`` for images taken at 10 Hz gives times ``0.0, 0.1, 0.2, …``. If you
  have thinned the image directory (say, kept every 10th frame), give the spacing
  of the images you kept.
- **A list** — the time of every image in the directory, in sorted order, e.g.
  ``time=[0.0, 0.5, 2.0, 2.1, 6.0]``. The spacing can be irregular.
- **Nothing** (``None``, the default) — the times are read from the file names,
  when every name carries a timestamp. Three forms are recognised:

  .. list-table::
     :header-rows: 1

     * - Form
       - Examples
     * - Date and time, with optional fractional seconds
       - ``img_2026-10-14T13-45-02.123``, ``cam_20261014_134502123_0001``
     * - Unix epoch in s, ms, µs or ns (10, 13, 16 or 19 digits)
       - ``frame_1697283902123``
     * - Time of day, with separators (a midnight crossing is handled)
       - ``shot_13-45-02.500``

  The timestamp must be found in the same place in every name. A bare number such
  as ``shear_3`` or ``frame_000123`` is always taken as a frame counter, never a
  time, so the canonical shear series above needs ``time`` to be given. When
  timestamps are found, the images are ordered by them, and a one-line message
  says which form was matched, so a wrong match is easy to spot.

.. code-block:: python

   print(sequence.time)          # [0.  0.1 0.2 0.3 0.4] — seconds, one per image
   print(sequence.time_source)   # "given", "filename (<format>)" or "none"

Times are stored relative to the first image (except an explicit list, which is
kept as given) and are carried into every pair's ``Mesh`` as ``time`` —
``(reference, target)``, the times of *that pair's* two images —
and on into ``Particle`` and ``Field`` (:doc:`05_particle`, :doc:`06_field`).
They survive ``save``/``load``.

Solve
------

The problem: a fixed triangulation distorts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Tracking progressive deformation sounds like it should mean "solve one mesh, then
just keep displacing its same subsets image after image." It doesn't work, because
the triangulation itself is only valid geometry for however much the region has
deformed *so far*. Push it far enough and elements skew, and eventually fold over
— exactly the compatibility failure ``Mesh::solve`` guards against in
:doc:`03_mesh`.

.. image:: /_static/gifs/sequence_distortion.gif
   :alt: The same fixed triangulation, generated once from a shear-band image
         series, replayed at each image's accumulated subset positions. The interior
         mesh visibly skews into a parallelogram-like shear band across the images,
         and the worst element angle drops, even though every underlying
         correlation stayed above 0.998 C_ZNCC — this is a geometry problem, not
         a correlation one.
   :width: 460px
   :align: center

This uses the real ``images/SB`` shear-band series: the first pair's mesh, its
subsets displaced by each image's real solved displacement and replotted with the
*same* elements throughout. Correlation quality never drops — the DIC solve is
fine — but the geometry it's reporting strain on becomes progressively less
trustworthy. This is why ``Sequence`` builds a fresh mesh over the tracked region
at each reference update (``reference_update_subset_regeneration=True``, the
default), rather than never.

.. tip::
   To reproduce a shear-band series like the distortion demo above, use
   ``deformation=gp.speckle.deformation.ShearBand(nominal_shear_strain=0.08, width=100.0)``
   (:doc:`01_images_and_masks`).

Fixed reference vs advancing it
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every pair in a sequence is a reference image correlated against a target image.
There are two basic strategies for choosing the reference as you move through the
images, discussed generally (for image-based deformation measurement in
geotechnics) in Stanier, Blaber, Take & White (2016), *Improved image-based
deformation measurement for geotechnical applications*, Canadian Geotechnical
Journal:

- **Fixed reference** — always correlate against image 0. Displacements are
  cumulative and drift-free, but correlation gets harder every image as the
  deformation from image 0 grows.
- **Incremental reference** — move the reference to the previous image after
  every pair. Each individual correlation stays easy (small steps), at the cost
  of needing to add up the steps to get anything cumulative, and small per-pair
  errors can accumulate ("drift").

``reference_updating`` chooses when the reference moves on:

.. list-table::
   :header-rows: 1

   * - ``reference_updating``
     - The reference moves to the previous image…
   * - ``"correlation"`` (default, as GeoPIV-RG)
     - only when a pair against an older reference cannot be solved (a subset
       below ``min_c_zncc``); that pair is then solved again against the previous
       image.
   * - ``"every"``
     - after every pair (the incremental strategy).
   * - ``"residual"``
     - as ``"correlation"``, and also when a solved pair has a subset whose
       residual is more than 1.5 times the still pair's (images 0 → 1), allowing at
       least ``camera_noise`` grey levels of noise per image.

:ref:`The flow diagram below <sequence-flow>` shows where the reference moves in
the per-pair loop. ``sequence.reference_image_indices`` lists, for every image,
the image it was measured against.

Other sequence settings
~~~~~~~~~~~~~~~~~~~~~~~~~

``Sequence.solve`` takes every argument of ``Mesh.solve`` (each pair is a
``Mesh``), plus:

.. list-table::
   :header-rows: 1

   * - Argument
     - Default
     - Effect
   * - ``warm_start``
     - ``"temporal"``
     - Where each subset's starting guess comes from. ``"temporal"``: its own
       history (its previous displacement plus the trend of the last steps), all
       subsets at once; those that fail are solved from their solved neighbours.
       ``"spatial"``: reliability-guided from the seed, each subset from its best
       solved neighbour (:doc:`03_mesh`).
   * - ``reference_update_subset_regeneration``
     - ``True``
     - At a reference update, build a fresh mesh over the tracked region
       (``True``), or carry the same subsets forward, each moved by its own
       displacement (``False``, needs ``mesh_order=1``), so every subset keeps its
       history. Between reference updates the same mesh is always reused.
   * - ``accept_low_correlation``
     - ``False``
     - After a reference update, accept a pair whose subsets stay below
       ``min_c_zncc`` rather than stopping the sequence; such pairs are listed in
       ``sequence.low_correlation_pairs``.
   * - ``camera_noise``
     - ``1.0``
     - Raw camera noise (grey levels) for ``reference_updating="residual"``.
   * - ``mesh_dir``
     - ``None``
     - Write each pair's mesh to this folder instead of keeping it in memory.

How the images are loaded (the Gaussian load blur and the interpolation border)
is set once, with ``image_kwargs={"blur": True, "border": 20}`` on the
``Sequence`` (:doc:`01_images_and_masks`).

The boundary and exclusions follow the specimen as their ``tracking`` says
(``"flexible"`` by default for a ``PathRegion``; :doc:`01_images_and_masks`), so a
fresh mesh at a reference update covers where the region has moved to.

.. _sequence-flow:

How ``Sequence.solve`` walks through the images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: /_static/img/sequence_solve_flow.png
   :alt: Flow diagram of Sequence.solve. Start with reference image 0 and target
         image 1, then loop over Mesh.solve for the current pair. On success,
         move the reference on if reference_updating says so, then move to the
         next target image while images remain. On failure, check whether the
         reference was already the previous image: if so, stop the sequence as
         unsolvable; if not, move the reference to the previous image and solve
         the same target again.
   :width: 620px
   :align: center

Solving
~~~~~~~~~

.. code-block:: python

   sequence.solve(
       local_mask,
       seed_position,
       subset_order=1,
       min_c_zncc=0.75,
       seed_min_c_zncc=0.9,
       solver="icgn",
       reference_updating="correlation",
       warm_start="temporal",
   )
   print(f"solved  : {sequence.solved}")
   print(f"n_pairs : {sequence.n_pairs}")                         # 4 pairs from 5 images
   print(f"pair 0 mean C_ZNCC : {sequence.mesh_at(0).c_zncc.mean():.4f}")
   print(f"reference images   : {sequence.reference_image_indices}")  # [0, 0, 0, 0, 0]:
                                                                    # every pair correlated
                                                                    # against image 0

Results
--------

Each pair is a ``Mesh``: ``sequence.mesh_at(i)`` gives pair *i* (reading its
images only when needed), with the whole API of :doc:`03_mesh`:

.. code-block:: python

   m0 = sequence.mesh_at(0)
   positions = m0.positions                 # (N, 2)
   u         = m0.displacements[:, 0]       # x-displacements from pair 0's reference
   zncc      = m0.c_zncc
   print(positions[5], m0.reference_image_path, m0.target_image_path)

The sequence's own settings read back the same way (``sequence.warm_start``,
``sequence.reference_updating``, ...), and each pair's solve settings through
``mesh_at(i)`` (``sequence.mesh_at(0).min_c_zncc``).

Plotting
~~~~~~~~~~

Same two conventions as :doc:`03_mesh` — free function or method, and ``ax=``/``show=``
composition:

.. code-block:: python

   sequence.inspect(mesh_index=0, subset_index=sequence.mesh_at(0).seed_subset_index)
   sequence.convergence(mesh_index=0, quantity="c_zncc")   # one pair's histogram
   sequence.convergence(quantity="c_zncc")                 # all pairs pooled together
   sequence.mesh_at(3).contour("displacement_magnitude")   # pair 3 as solved, from its reference image

Steps and rates
~~~~~~~~~~~~~~~~

Each pair's displacements are measured from that pair's reference image — image 0
throughout, unless the reference moved on; ``sequence.mesh_at(m)`` plots them as
solved. In a progressive test you usually want *what happened between this image
and the last one* instead, and that is what
``sequence.contour`` shows for ``u``, ``v`` and ``displacement_magnitude``: the
step from the previous target image, whatever the reference was. While the
reference is unchanged this is ``u(pair m) − u(pair m−1)`` at each subset
(interpolated onto pair *m*'s subsets if the meshes differ); where the reference
has just moved to the previous image, the pair's own displacement already is
that step. ``rate=True`` divides by the time between the two target images,
giving a velocity in px/s:

.. code-block:: python

   sequence.contour("displacement_magnitude", mesh_index=3)   # the last step only
   sequence.contour("u", mesh_index=3, rate=True)             # its velocity, px/s

Rates need the sequence's times (see *Image timing* above); without them
``rate=True`` raises an error saying how to supply them. Strain rates come from a
``Field`` — see :doc:`06_field`.

Save and reload
~~~~~~~~~~~~~~~~~

.. code-block:: python

   sequence.save("data/sequence.pyv")
   sequence_loaded = gp.load("data/sequence.pyv")

Adaptive masking
------------------

``sequence.solve(..., subset_adaptivity=True)`` applies adaptive
masking (:doc:`03_mesh`) to every pair. The **first two images are taken as a still
pair**: recording should start before anything moves (small rigid camera movement
is fine). That first pair is solved plainly and only supplies the camera noise; every
later pair is screened against it, including after a reference update.
``sequence.inspect(...)`` takes the same ``seams=`` options as a ``Mesh``, and
``sequence.mesh_at(i).inspect(seams="actions")`` shows what was done in pair *i*. In the GUI, **Subset adaptivity** in the Solver section does the same.

Solving a sequence in the GUI
-------------------------------

.. note::
   A short screen recording of this workflow will be added here.

1. Switch to the **Sequences** tab and click **New**.
2. Under **Sequence**, give the first and last image (**Start (1-based)**,
   **End (1-based)**, counting the project's images from 1), and the time between
   images in **Timing**, as for a mesh.
3. **Mesh Generation**, **Local mask** and **Solver** are those of the Meshes tab
   (:doc:`03_mesh`), including **Subset adaptivity**; a sequence uses its first two
   images as the still pair, so there is no still-pair choice.
4. **Sequence Options** holds the arguments above: **Reference updating**
   (Correlation / Every / Residual, with **Camera noise** for Residual), **Warm
   start** (Temporal / Spatial), **Reference update subset regeneration** and
   **Accept low correlation**.
5. In **Define Region**, draw the boundary, any exclusions and the seed on the
   first image as in the Meshes tab. Each drawn region has a **tracking** choice
   (flexible, rigid or static; default flexible), and drawn exclusions mask their
   pixels out of the subsets.
6. Click **Run**. Once solved, step through the pairs with the arrow buttons, or
   play them at **Speed**; **Plot Type** picks ``u``, ``v``,
   ``displacement_magnitude``, ``c_zncc`` or ``update_norms``, **Frame** draws over
   the reference or the target image, and **Units** picks pixels or a calibration.
   **Export PNG** and **Export CSV** save the current view.

Key takeaways
--------------

- A ``Sequence`` is a series of ``Mesh``\ es: one mesh reused while the reference
  is unchanged, and a fresh one over the tracked region at each reference update
  — reusing one mesh for the whole test is what causes the distortion
  demonstrated above.
- The default ``reference_updating="correlation"`` keeps image 0 as the reference
  and moves it to the previous image only when a pair against it cannot be
  solved; ``"every"`` moves it after every pair; ``"residual"`` also watches the
  fit's residual.
- ``sequence.mesh_at(i)`` gives pair *i* as a ``Mesh``, with that API's getters
  and plots.
- ``time`` (a time step, one time per image, or timestamps read from the file
  names) lets results be plotted as rates; ``sequence.contour`` shows each
  step from the previous image, ``sequence.mesh_at(m).contour`` the pair as solved.

**Next:** :doc:`05_particle` — tracking material points through time with
``Particle``.
