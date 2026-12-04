07 — Validation: comparing results against known deformations
==============================================================

``Validation`` quantifies how accurately ``geopyv_dev`` recovers the deformation that
was applied when generating a synthetic speckle sequence. It compares the *measured*
displacements and strains of a solved ``Field`` with the *true* ones, which the
``Speckle`` that generated the images knows exactly.

For every particle, ``Validation`` builds a true twin: the Speckle's exact
displacement over the same image pairs the field was solved over (the same
reference images), passed through the same strain code as the measured particle.
Any difference between the two is therefore DIC error alone, in every strain
measure. This is the standard way to benchmark DIC settings on synthetic images
like your own before applying them to real images.

Setup
------

``Validation`` takes the ``Speckle`` that generated the images and one **solved**,
uncalibrated ``Field`` with one image per Speckle image:

.. code-block:: python

   import geopyv_dev as gp

   speckle = gp.load("data/speckle.pyv")    # must match the field's sequence
   field   = gp.load("data/field.pyv")

   val = gp.Validation(speckle, field, label="standard")

``label`` names this validation's series in the plots. To compare several solve
settings, make one ``Validation`` per field and draw them on the same axes (below).

Solving
--------

.. code-block:: python

   val.solve(
       basis="total",      # "total": from image 0; "step": from the previous image
       exclude_worst=0,    # in each image, leave out the N particles with the largest displacement error
   )

``basis="total"`` (default) compares the total change from image 0 to each image;
``basis="step"`` compares each step from the previous image. The basis applies to
every result and plot below.

``exclude_worst`` leaves, separately in each image, the given number of particles
with the largest displacement error out of the error statistics. Use it sparingly:
it is better to investigate why particles fail than to silently discard them.
``val.contour`` still shows every particle.

Results
--------

.. list-table::
   :header-rows: 1

   * - Attribute
     - Shape
     - Description
   * - ``true_displacements``, ``measured_displacements``
     - ``(n_particles, n_images, 2)``
     - Displacement (px) in the solve's basis
   * - ``true_displacement_gradients``, ``measured_displacement_gradients``
     - ``(n_particles, n_images, 2, 2)``
     - ``[..., i, j] = du_i/dx_j`` in the solve's basis
   * - ``positions``
     - ``(n_particles, n_images, 2)``
     - Measured particle positions (px)
   * - ``n_images``, ``n_particles``, ``label``, ``basis``, ``exclude_worst``, ``solved``
     -
     - Sizes and settings

.. code-block:: python

   error = val.measured_displacements - val.true_displacements
   print(f"mean |u error| in the last image: {abs(error[:, -1, 0]).mean():.4f} px")

Plots
------

``val.error`` plots a statistic of the error (measured minus true) in one quantity,
one point per image, against the **nominal applied value** read from the Speckle:
a shear band's nominal shear strain, a rotation's or circular shear's angle (deg),
a uniform deformation's largest displacement-gradient entry (or its translation, px),
or, when the noise progresses, the noise level. The axis label says which.

.. code-block:: python

   val.error("u")                                   # standard deviation of the u error
   val.error("gamma_max", statistic="rms")          # "std", "mean" or "rms"
   val.error("eps_vol", measure="small")            # strains in any measure, as Field
   val.contour("displacement_magnitude", image_index=4)   # where the errors are

Quantities: ``u``, ``v``, ``displacement_magnitude`` (the size of the displacement
error vector), ``eps_xx``, ``eps_yy``, ``eps_xy``, ``eps_vol``, ``gamma_max`` and
``rotation`` (deg). ``error`` also takes ``log_axes`` (default ``True``),
``style="scatter"`` or ``"line"``, ``xlim`` and ``ylim``.

To compare settings, pass the same axes to each validation. Each series takes the
next colour of the axes' colour cycle (or ``color=``/``marker=``), is labelled with
its validation's ``label`` (or ``label=``), and the legend lists every series:

.. code-block:: python

   import matplotlib.pyplot as plt

   fig, axes = plt.subplots(1, 3, figsize=(15, 4))
   for val in (val_order_1, val_order_2):
       val.error("displacement_magnitude", statistic="rms", ax=axes[0], show=False)
       val.error("gamma_max", ax=axes[1], show=False)
       val.error("eps_vol", ax=axes[2], show=False)
   plt.show()

Validation against geoPIV-RG
-------------------------------

The figure below compares ``geopyv_dev`` with
`geoPIV-RG <https://doi.org/10.1680/jgele.19.00004>`_, a widely used DIC package for
geotechnics. Four synthetic image series were solved with subsets of radius 25 px, each
applying one simple motion in small steps:

* top left: a horizontal translation ``u``, up to 1 px;
* top right: a pure shear strain ``ε_xy``;
* bottom left: a rigid rotation ``θ``, in degrees;
* bottom right: a vertical normal strain ``ε_yy``.

Each panel plots the standard error of the measured displacement, in pixels, against
the size of the motion. The two ``geopyv_dev`` lines differ only in when the
reference image moves on:

* **Leapfrog** (red) is today's ``reference_updating="correlation"`` (the default): the
  first image stays the reference until a pair can no longer be solved against it.
* **Sequential** (blue) is ``reference_updating="every"``: each image is solved against
  the one before it.

The grey dashed line is geoPIV-RG (Stanier et al., 2016).

.. image:: ../_static/img/combined_25_standard_error.png
   :alt: Standard error of displacement against translation, shear strain, rotation and normal strain, for geopyv_dev (Leapfrog and Sequential) and geoPIV-RG
   :align: center

With the default (Leapfrog) updating, ``geopyv_dev``'s error is about the same as
geoPIV-RG's for translation and shear, and lower for rotation and normal strain.
Sequential updating adds a small error at every step, so its error grows along the
translation and rotation series. The figure was made with an earlier ``geopyv_dev``
release, before the names in this guide were introduced.

**Next:** :doc:`08_calibration` — converting pixel measurements to physical units
with ``Calibration``.
