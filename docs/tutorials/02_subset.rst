02 — Subset: single-point correlation
========================================

A ``Subset`` is a small patch of pixels centred on a point in the
reference image providing a sample of deformation. Defined by a position
and a local mask, the PIV/DIC solver finds the **displacement and displacement
gradient** that best deform this patch to match the same region in the target
image, spotting the difference between the two.

.. image:: /_static/img/c2_subset.png
   :alt: A 2x3 grid of subsets cropped from a speckle image — top row
         circular local masks, bottom row square ones, each column a
         larger size than the last.
   :width: 480px
   :align: center

Setup
------

A ``Subset`` is defined by:

.. list-table::
   :header-rows: 1

   * - Input
     - Meaning
   * - ``position``
     - The ``[x, y]`` centre of the subset in the reference image, px
   * - ``local_mask``
     - A ``Mask(mask_type="local", ...)`` giving the patch's shape
       (``"circle"`` or ``"square"``) and ``size`` (radius, or half the side);
       see :doc:`01_images_and_masks`
   * - ``reference_image``, ``target_image``
     - The two ``Image``\ s: the subset is defined in the first and found in the second
   * - ``subset_order``
     - 0 (translation), 1 (also stretch, shear and rotation) or 2 (also bending);
       how complex a deformation the solver may fit (see *Displacement and its
       gradients*, below). Default ``1``.

.. image:: /_static/gifs/subset_shape_order.gif
   :alt: A circle and a square subset growing and shrinking, then fixed
         in place and wiggling to show 0th-order (rigid), 1st-order (affine —
         ellipse/parallelogram), and 2nd-order (curved, banana-bend) deformation.
   :width: 480px
   :align: center

Using the shear series generated in :doc:`01_images_and_masks`:

.. code-block:: python

   import numpy as np
   import geopyv_dev as gp

   f_img = gp.Image(path="images/shear/shear_0.jpg")
   g_img = gp.Image(path="images/shear/shear_4.jpg")

   local_mask = gp.Mask(mask_type="local", shape="circle", size=25)
   position = [500.0, 500.0]

   subset = gp.Subset(position, local_mask, f_img, g_img, subset_order=1)

Nothing has been solved yet: the subset holds its reference pixels, ready for
``solve()`` (below).

Image quality: is this a good place to put a subset?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before solving, it's worth checking whether a subset is actually sitting on
usable texture — a patch dropped over a flat, low-contrast region has nothing
for the solver to lock onto and will fail (or worse, converge confidently to
the wrong answer).

.. image:: /_static/img/subset_quality.png
   :alt: A speckle field whose point density falls off from the top-left
         corner. A subset in that dense corner (good) and one far from it
         (poor) are marked; on either side, their real inspect() renders show
         the good one full of distinct speckles with a high sigma and SSSIG,
         and the poor one almost blank with both near zero.
   :width: 720px
   :align: center

Every ``Subset`` has, before solving:

.. list-table::
   :header-rows: 1

   * - Attribute
     - Meaning
     - Guidance
   * - ``pixel_intensity_std``
     - Standard deviation of the pixel intensities inside the local mask
     - Healthy texture is typically **> 15–20**; near 0 means a flat patch
   * - ``pixel_count``
     - Number of pixels the subset uses
     - Fewer than the full mask where a region masks some out

``subset.inspect()`` also shows the sum of squared intensity gradients (SSSIG):
healthy texture is typically **> 1e5**; low values leave the solver little
gradient to key on.

.. code-block:: python

   import geopyv_dev as gp

   # quality_speckle.jpg: speckle density concentrated toward one corner,
   # so one region is genuinely well-textured and another genuinely isn't —
   # see docs/scripts/build_subset_assets.py for how it's generated.
   f_quality = gp.Image(path="images/quality/quality_speckle.jpg")
   mask = gp.Mask(mask_type="local", shape="circle", size=45)

   good_sub = gp.Subset([250.0, 250.0], mask, f_quality, f_quality)
   poor_sub = gp.Subset([860.0, 860.0], mask, f_quality, f_quality)

   for name, sub in [("good", good_sub), ("poor", poor_sub)]:
       print(f"{name}: pixel_intensity_std={sub.pixel_intensity_std:.2f}")
       sub.inspect()   # shows the subset's pixels with these values annotated

They are cheap to compute from the reference image alone — check them
before committing to a solve, especially for subsets placed automatically (e.g.
by a ``Mesh``) rather than hand-picked.

Displacement and its gradients
---------------------------------

The solver describes how a subset deforms by its **displacement** at the centre
and how that displacement changes across the subset. With Δx = x − x₀ and
Δy = y − y₀ the offsets from the centre (x₀, y₀):

- **Order 0** (translation only): ``u(x, y) = u₀``, ``v(x, y) = v₀``.
- **Order 1** (default) adds the **displacement gradient**::

     u(x,y) = u₀ + du/dx·Δx + du/dy·Δy
     v(x,y) = v₀ + dv/dx·Δx + dv/dy·Δy

- **Order 2** adds the **second gradient** (d²u/dx², d²u/dxdy, d²u/dy² and the
  same for v), so the subset can bend.

After solving, ``subset.displacement`` is ``[u₀, v₀]``,
``subset.displacement_gradient`` is the 2×2 array ``[[du/dx, du/dy], [dv/dx,
dv/dy]]`` (``[i][j] = du_i/dx_j``) and ``subset.displacement_second_gradient`` holds
the order-2 terms (zero below order 2).

Order 1 is the default and the usual choice; subset adaptivity (below) needs it,
and adds order 2 only where a subset bends. Order 2 everywhere suits smoothly
curving deformation across each subset. Order 0 fits translation only.

Solve
------

``solve()`` takes only settings, all optional:

.. list-table::
   :header-rows: 1

   * - Parameter
     - Meaning
     - Default
   * - ``initial_displacement``, ``initial_displacement_gradient``
     - Starting guess for the displacement and its gradient
     - ``None`` — zero
   * - ``solver``
     - ``"icgn"`` (Inverse Compositional Gauss-Newton — Hessian computed once,
       typically 5–10x faster) or ``"fagn"`` (Forward Additive Gauss-Newton —
       Hessian rebuilt every iteration, slower but can sometimes recover from a
       poor initial guess ICGN struggles with). Both converge to the same
       answer for well-textured subsets.
     - ``"icgn"``
   * - ``max_update_norm``
     - Converged when the size of an update falls below this
     - ``1e-5``
   * - ``max_iterations``
     - Iteration limit before giving up
     - ``50``
   * - ``min_c_zncc``
     - Minimum ``C_ZNCC`` for the result to be accepted as a match
     - ``0.75``
   * - ``subset_adaptivity``
     - Look for a band edge or bend across the subset and correct for it (below)
     - ``False``
   * - ``rigid_grains``
     - The speckles are rigid grains that keep their shape, not painted speckle;
       the reference is corrected for the mismatch this leaves
     - ``False``

.. code-block:: python

   subset.solve(
       initial_displacement = None,     # starting guess [u, v]; None -> zero
       solver               = "icgn",   # "icgn" or "fagn"
       max_update_norm      = 1e-5,     # converged when an update is smaller than this
       max_iterations       = 50,       # iteration limit
       min_c_zncc           = 0.75,     # lowest C_ZNCC accepted as a match
   )

   u, v = subset.displacement
   print(f"u      : {u:.4f} px   (x-displacement)")
   print(f"v      : {v:.4f} px   (y-displacement)")
   print(f"C_ZNCC : {subset.c_zncc:.6f}  (1.0 = perfect match)")
   print(f"iters  : {subset.iterations}")
   print(f"converged : {subset.converged}")

``solve()`` leaves the images unchanged, so many subsets can share the same pair.

Results
--------

Everything above is available on the solved ``subset``:

.. list-table::
   :header-rows: 1

   * - Attribute
     - Meaning
   * - ``displacement``, ``displacement_gradient``, ``displacement_second_gradient``
     - The solved displacement ``[u, v]``, its gradient (``[i][j] = du_i/dx_j``)
       and, for order 2, its second gradient
   * - ``c_zncc``
     - Zero-Normalised Cross-Correlation coefficient — 1.0 is a perfect match
   * - ``c_znssd``
     - Zero-Normalised Sum of Squared Differences — complementary error metric
   * - ``converged``
     - ``True`` if the update size dropped below ``max_update_norm`` within
       ``max_iterations`` *and* ``c_zncc`` reached ``min_c_zncc``
   * - ``iterations``
     - Number of iterations actually run
   * - ``history``
     - Per-iteration arrays ``{"update_norm", "c_zncc", "c_znssd"}`` — the full
       path the solver took, useful for diagnosing slow or failed convergence
   * - ``max_update_norm`` / ``min_c_zncc`` / …
     - Every solve setting, as this particular solve used it (see below)

Why these particular thresholds? ``max_update_norm=1e-5`` stops iterating once a
further update would change the result by a negligible amount —
tight enough that no further iteration would change the reported displacement
at any precision that matters, but not so tight that well-behaved solves waste
iterations chasing noise. ``min_c_zncc=0.75`` is a floor on ``C_ZNCC``: below
it, the "match" is more likely a coincidental correlation than a genuine
tracked patch, so the result is flagged ``converged=False`` even if the norm
criterion was satisfied. Both dashed reference lines are drawn directly on the
convergence plot below, precisely because they're the pass/fail lines a real
solve is judged against.

``subset.inspect()`` shows the solved subset with its quality metrics
annotated, and ``subset.convergence()`` plots ``history`` against both
thresholds above. Following the axes convention from :doc:`00_introduction`'s
*General approaches*, you can let either create its own figure, or hand it an
axes you built yourself to combine with other plots:

.. code-block:: python

   import matplotlib.pyplot as plt

   # Auto-generated figures
   subset.inspect()
   subset.convergence()

   # Or embedded in a figure you control
   fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
   subset.inspect(ax=ax1, show=False)
   subset.convergence(ax=ax2, show=False)
   plt.tight_layout()
   plt.savefig("subset_summary.png", dpi=300)

Adaptive masking
------------------

``subset.solve(subset_adaptivity=True)`` runs the plain order-1 solve
and then the tests and corrections described in :doc:`03_mesh` (*Adaptive masking*):
a cut along a band edge (the subset then moves to the middle of the pixels it keeps
and is solved again there), a bend (order 2), or nothing. There are no neighbours, so there is no screen: the subset is always
tested. ``subset.inspect(seams=True)`` draws the cut line and masked side and lists the
scores. An order-2 subset is rebuilt at order 1, with a warning. Lossless images
only.

Selecting and solving a subset in the GUI
----------------------------------------------

.. note::
   A short screen recording of this workflow will be added here.

1. Switch to the **Subsets** tab and click **New**.
2. Name the subset, and pick reference/target images from the dropdowns.
3. Choose the local mask's **Shape** (circle/square) and **Size** (radius or half
   side, px), and the solver settings: **Solver** (ICGN/FAGN), **Subset order**
   (1/2), **Max update norm**, **Max iterations**, **Min C_ZNCC**, **Subset
   adaptivity** and **Rigid grains**. Hover over any label for what it sets. After
   an adaptive solve the results list the action taken, any move and any flags,
   and the viewer draws the cut line(s) in red with the masked side shaded grey.
4. Click on the reference image in the viewer to place the subset centre.
5. Click **Run** to solve.
6. Once solved, switch between the **Displacement**, **Inspect**, and
   **Convergence** view buttons to read off results — the same information as
   ``subset.displacement``, ``subset.inspect()``, and ``subset.convergence()`` above.

**Next:** :doc:`03_mesh` — extending to full-field measurements with ``Mesh``.
