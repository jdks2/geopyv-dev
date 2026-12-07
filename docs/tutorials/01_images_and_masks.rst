01 — Images and Masks
=======================

Before measuring deformation, you need two things:

- An **``Image``** — a greyscale photograph with pre-computed interpolation coefficients.
- A **``Mask``** — defining which pixels to include in a subset or which region to analyse.

Before that, let's think about the surface we want to track.

Speckle
--------

Why texture?
~~~~~~~~~~~~~~~~~~~~~~~~

A plain, uniform surface has no features to track — every patch looks the same.
PIV/DIC requires a **random, high-contrast texture** so each subset has a unique intensity
fingerprint that can be matched reliably between images. In geotechnics, this is usually achieved
using dyed sand (mixed in or distributed across the surface), or flicking paint onto a
contrasting surface (e.g. a membrane or structure). In general:

- Speckle diameter — pixel size : **d/p > 4**
- Coverage ≈ **40–60%** of the surface
- Avoid repeated patterns (lattices, gratings, etc. cause false matches)
- Subset radius — speckle diameter : **R/d ≳ 4**

The last point matters when choosing the camera resolution and the speckle size together.
Neighbouring pixels within one speckle carry much the same information, so a subset holds
roughly one independent sample per speckle-sized area, not one per pixel. At R ≈ 4d a circular
subset holds about 20 such samples, which is enough texture for a reliable match. It is also
enough to judge whether the subset's motion is more complex than it can fit. Smaller subsets
still solve, but that judgement weakens quickly. Larger subsets average the deformation over a
wider area. So plan the imaging so that the subset size you want to use, set by the detail you
need to resolve, satisfies R/d ≳ 4.

Why validate against a known deformation?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Real footage never comes with a ground truth attached — you can measure how a real surface
moved, but you can't independently check the answer against what it *actually* did. A
deformation you specify yourself, on the other hand, is exactly known at every pixel, which
makes it possible to quantify a solver's accuracy and precision directly (bias, standard
error, breakdown at large strains) rather than just eyeballing plausibility. See
:doc:`07_validation` for the full treatment of validating solves this way.

The ``Speckle`` class
~~~~~~~~~~~~~~~~~~~~~~~~

``geopyv_dev`` includes a ``Speckle`` class that generates exactly this kind of synthetic
speckle series — a known, reproducible deformation baked into a stack of images — so that
solver accuracy can be checked against ground truth, and so that tutorial examples don't
depend on a camera. Every image pair in these tutorials is produced this way.

A ``Speckle`` is built from three things: where the images go, what they show (a
**material**, from ``gp.speckle.material``) and how it moves (a **deformation**, from
``gp.speckle.deformation``):

.. code-block:: python

   speckle = gp.Speckle(
       "images/band", "band", 5,                       # folder, file name start, number of images
       material=gp.speckle.material.Sand(110, 40, 0.2),
       deformation=gp.speckle.deformation.ShearBand(nominal_shear_strain=0.05, width=60),
   )
   speckle.solve(seed=1)                               # writes band_0.png ... band_4.png

.. list-table::
   :header-rows: 1

   * - Argument
     - Meaning (default)
   * - ``image_dir``, ``prefix``, ``n_images``
     - the folder, the file name start (images are ``<prefix>_<i><extension>``) and the
       number of images; image 0 is always the undeformed reference
   * - ``material``
     - ``Sand``, ``Clay`` (below) or ``Synthetic`` (Gaussian blobs on black: ``grain_radius``
       and ``n_grains`` or ``coverage``; kept for comparison, prefer sand or clay)
   * - ``deformation``
     - as reached at the last image: ``Uniform(displacement, displacement_gradient,
       displacement_second_gradient)``, ``Rotation(angle)``, ``ShearBand(nominal_shear_strain,
       width, profile="sin" | "linear" | "smooth", corner_length)`` or
       ``CircularShear(angle, inner_radius, outer_radius, corner_length)``; each takes
       ``origin=`` (default the image centre). A shear band's ``nominal_shear_strain`` is the
       offset across it divided by its width, whatever the profile.
   * - ``progression``
     - ``"deformation"`` (default: the deformation grows, noise at its full level throughout) or
       ``"noise"`` (the noise grows, the full deformation in every image after the reference)
   * - ``progression_spacing``, ``log_spacing_min``
     - ``"linear"`` (default) or ``"log"`` steps from 0 to 1, the log steps starting at
       ``log_spacing_min`` (1e-5)
   * - ``extension``
     - ``".png"`` (default), ``".tif"``, ``".tiff"``, ``".bmp"``; ``".jpg"`` / ``".jpeg"`` are
       accepted with a warning: JPEG is lossy, and its compression differs between images of a
       moving texture, which shows up as measurement error
   * - ``image_size``
     - ``(width, height)`` in px (``(1001, 1001)``)
   * - ``position_noise``, ``intensity_noise``
     - standard deviations of random grain-position noise (px) and of intensity noise (a fraction
       of 200 grey levels: 0.01 is 2 grey levels) (0, none)

The generation process itself is simple: the grains are placed once, up front. Every
output image is then rendered **directly from those reference positions** — the
deformation, scaled by how far along the progression that image is, is applied
analytically to them, not chained image to image. ``speckle.displacement(i, positions)``
and ``speckle.displacement_gradient(i, positions)`` give the applied (true) displacement
and gradient at reference positions in image ``i``, and ``speckle.save(path)`` keeps the
whole description in a ``.pyv`` file.

Soil images
~~~~~~~~~~~

For tests on soils, ``Speckle`` can instead draw a soil image from what can be measured on
photographs of the bulk material: the average brightness and spread of the **matrix** and of the
**seeding** (dyed grains), and the **artificial seeding ratio** — the share of the image that
shows dye (0 none, 1 all). The first three arguments of ``Sand`` and ``Clay`` are
``matrix_brightness``, ``artificial_seeding_brightness`` and ``artificial_seeding_ratio``.

- ``Clay`` — dyed sand grains scattered on a clay matrix. The clay has its own fine,
  low-contrast pattern which stretches and shears with the clay; the grains are rigid.
- ``Sand`` — packed sand: grains in several layers, a share ``artificial_seeding_ratio`` of them
  dyed, so the gaps between surface grains show deeper grains. At each pixel the nearest grain is
  seen. All layers move together (plane strain).

In both, grains never cross each other (they may touch), move with the material at their centre
and turn with it. They keep their shape, as real sand grains do, unless ``rigid_grains=False``
(on ``Sand`` or ``Clay``), where each grain is stretched with the material at its centre. Lens blur and noise can then be added. The same
``Sand`` or ``Clay`` describes the soil for ``soil_properties=`` on ``Subset``, ``Mesh`` and
``Sequence``.

.. list-table::
   :header-rows: 1

   * - Argument
     - Meaning (default)
   * - ``matrix_brightness``
     - average brightness of the matrix: the clay, or the natural sand grains (grey levels,
       0-255; required)
   * - ``matrix_spread``
     - clay: strength of the clay's pattern; sand: grain-to-grain spread of the natural grains;
       a fraction of ``matrix_brightness`` (0.05 clay, 0.15 sand)
   * - ``artificial_seeding_brightness``
     - average brightness of the dyed grains (required)
   * - ``artificial_seeding_spread``
     - grain-to-grain spread of the dyed grains, a fraction of ``artificial_seeding_brightness`` (0.09)
   * - ``artificial_seeding_ratio``
     - the artificial seeding ratio, the share of the image showing dye, 0 to 1 (required). Clay:
       share covered by dyed grains (below 0.55, the most that grains placed at random without
       crossing can cover); sand: chance that a grain is dyed.
   * - ``grain_sizes``
     - ``"uniform"`` (default): every grain the same size (``d_p``) and aspect ratio
       (``aspect_ratio``); ``"distribution"``: sizes from ``particle_size_distribution``, aspect
       ratios spread by ``aspect_ratio_std``. In clay the grains are the seeding sand.
   * - ``particle_size_distribution``
     - ``"distribution"``: the grains' cumulative size curve, an ``(n, 2)`` array of particle size (any length
       unit; EQPC, the diameter of a circle with the grain's projected area) and % by mass
       passing. A full curve, or a few points such as x10, x50 and x90 (extended log-normally
       past its ends).
   * - ``d_p``
     - the median particle diameter (x50) / pixel size (6). Grains smaller than a pixel
       cannot be drawn; deeper layers or the matrix stand in for them. Particle images below
       about 4 px give peak-locking.
   * - ``aspect_ratio``
     - aspect ratio, narrowest / widest width (1). With ``"distribution"``, the mean.
   * - ``aspect_ratio_std``
     - ``"distribution"``: its standard deviation over the grains (0); drawn per grain,
       independently of size.
   * - ``outline_report``
     - optional path to a QicPic particle report (.docx): the outline statistics of that sand's
       single grains (two grains overlapping at a pinch are left out), and its aspect ratio
       (mean, and with ``"distribution"`` its standard deviation) unless given above. Without it,
       the statistics of Leighton Buzzard sand are used.
   * - ``depth_layers``
     - ``Sand``: number of grain layers (6)
   * - ``matrix_pattern_size``
     - ``Clay``: feature size of the clay's pattern in px (10)
   * - ``rigid_grains``
     - ``True`` (default): each grain keeps its shape and turns with the material; ``False``:
       each grain is stretched with the material at its centre
   * - ``lens_blur``
     - lens blur width in px over the whole image (0, none)
   * - ``grain_tilt``
     - brighter towards one side of each grain: median change over one radius, as a fraction of the
       grain's brightness, in a random direction (0.14)
   * - ``grain_dome``
     - spread of each grain's change from edge to centre (mean 0: some brighter in the middle, some
       darker) (0.17)
   * - ``grain_rim``
     - darker by this fraction at each grain's edge (0, none); the lens blur already darkens edges
   * - ``grain_texture``, ``grain_texture_size``
     - spread of a patchy texture inside each grain (0.085), and its feature size in grain
       diameters (0.10)

Each grain's outline is an ellipse (its aspect ratio) times irregularity waves of 3 to 24 bulges, drawn
from the outline statistics with random phases and redrawn while it has a deeper dent than real grains
have. Grains of aspect ratio 1 with no spread and no ``outline_report`` are circles. Sphericity is not a
setting: a QicPic sphericity is set mostly by fine surface roughness and pixel steps (a traced perfect
circle scores 0.948), not by the outline a camera sees.

Inside its outline a grain's brightness varies: the tilt, dome, rim and texture are fixed to the
grain (they move and turn with it) and keep its mean brightness. The defaults are calibrated so that
measurements of real Leighton Buzzard grains (tilt 0.16 per radius, dome spread 0.16, texture 5 %)
come out after a 0.8 px blur and noise of 2 grey levels; the dark rim seen there comes from the lens
blur alone, so ``grain_rim`` is 0. Set all four to 0 for flat grains.

After ``solve()``, ``grains_at(i)`` gives the true grains of image ``i``: a table (centre, size, aspect ratio,
orientation, brightness, dyed, depth layer) and a map of which grain each pixel shows (the grain's
row + 1 where it covers more than half of the pixel, 0 for the matrix, -1 for a pixel shared along an edge).

Lens blur and noise simulate experimental error and are both optional: by default there is
neither (``lens_blur`` on the material; ``position_noise`` and ``intensity_noise`` on the
``Speckle``, where an intensity of 0.01 is 2 grey levels). The defaults come from measurements on real images of a
footing test (sand over clay) and a T-bar test in clay with dyed sand.

.. code-block:: python

   clay = gp.Speckle(
       "images/clay", "clay", 2,
       material=gp.speckle.material.Clay(
           180, 105, 0.1,
           grain_sizes="distribution",
           particle_size_distribution=np.array([[200, 10], [310, 50], [500, 90]]),
           d_p=6, aspect_ratio=0.74, aspect_ratio_std=0.11,
       ),
       deformation=gp.speckle.deformation.Uniform(displacement_gradient=[[0, 0.01], [0, 0]]),
       intensity_noise=0.01,
   )
   clay.solve(seed=1)

What a deforming image series looks like
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: /_static/gifs/quad_deformation.gif
   :alt: Four side-by-side speckle panels, each looping forever. Top-left (u):
         the texture scrolls sideways like a conveyor belt. Top-right (rot):
         the texture spins continuously about its centre. Bottom-left (dvdy):
         the texture squashes vertically and relaxes back, pulsing. Bottom-right
         (shear): a shear deformation grows, relaxes, reverses direction, and
         relaxes again.
   :width: 460px
   :align: center

Four simple motions an image series might carry: a rigid translation
(**u**), a **rotation**, a vertical stretch alone (displacement gradient **dv/dy**),
and a **shear** combining ``dv/dx`` and ``du/dy``. The last of these — pure shear — is the
deformation used to build the example series below.

The rest of these tutorials use one shared example: **five images of increasing
shear strain**, at ``images/shear/shear_0.jpg`` … ``shear_4.jpg``. It's a synthetic
``Speckle`` series with a pure shear (du/dy = dv/dx = 0.01), so it's exactly reproducible.
These older images are JPEG; use PNG for your own:

.. code-block:: python

   import geopyv_dev as gp

   speckle = gp.Speckle(
       "images/shear", "shear", 5,
       material=gp.speckle.material.Synthetic(10, 7000),
       deformation=gp.speckle.deformation.Uniform(displacement_gradient=[[0.0, 0.01], [0.01, 0.0]]),
       extension=".jpg",
   )
   speckle.solve(seed=42)

   f_img = gp.Image(path="images/shear/shear_0.jpg")
   g_img = gp.Image(path="images/shear/shear_4.jpg")

Image
------

Why images are preloaded
~~~~~~~~~~~~~~~~~~~~~~~~~~~

DIC solves are iterative: the same reference/target image pair gets re-sampled at
sub-pixel positions thousands of times over the course of solving one mesh, and
millions of times over a full sequence. Re-deriving an interpolant from raw pixels on
every lookup would make that hopelessly slow, so ``Image`` does the expensive part —
**once, up front, at load time** — and every subsequent lookup is then a cheap sum.

Image preprocessing
~~~~~~~~~~~~~~~~~~~~~~~

Loading an ``Image`` does three things:

1. Converts to greyscale.
2. Applies a mild **Gaussian blur** (σ = 1.1) — this suppresses pixel-level aliasing
   that would otherwise leak into the sub-pixel interpolation.
3. Pre-computes the **bi-quintic B-spline coefficients** of the image (with a
   ``border`` of padding round it, 20 px by default). The DIC solver needs
   intensities, and their gradients, at arbitrary sub-pixel positions (e.g.
   x = 127.43); with the coefficients ready, each lookup is a small sum over the
   neighbouring 6 × 6 coefficients instead of a fresh spline fit. They stay
   internal: nothing in Python reads them.

``gp.Image(path, blur=True, border=20)``: ``blur=False`` skips step 2, and
``border`` sets the padding (at least 3).

.. code-block:: python

   import geopyv_dev as gp

   img = gp.Image(path="photo.jpg")   # from file
   img = gp.Image(pixel_intensities=array)         # from numpy array (already greyscale)

Key attributes:

.. list-table::
   :header-rows: 1

   * - Attribute
     - Shape
     - Description
   * - ``pixel_intensities``
     - (H, W)
     - Greyscale pixel values 0–255
   * - ``blur``
     - bool
     - Whether the Gaussian load blur was applied
   * - ``border``
     - int
     - Padding used for coefficient computation
   * - ``path``
     - str | None
     - Source path

What you can extract from an ``Image``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Once loaded, an ``Image`` is ready to hand to a ``Subset``, ``Mesh``, or ``Sequence``
— but you can also inspect it directly:

.. code-block:: python

   import numpy as np

   print(f_img.pixel_intensities.shape)        # (1001, 1001) — greyscale array
   print(f_img.pixel_intensities.dtype)        # float64
   print(f_img.blur)                  # True — Gaussian load blur applied
   print(f_img.border)                # interpolation border padding, px
   print(f_img.path)                  # 'images/shear/shear_0.jpg'

   # A quick visual sanity check with matplotlib:
   import matplotlib.pyplot as plt
   plt.imshow(f_img.pixel_intensities, cmap="gist_gray")
   plt.show()

Mask
-----

A ``Mask`` defines a region of pixels using a binary mask. There are two fundamentally
different types, both accessed through the same class via ``mask_type``:

.. list-table::
   :header-rows: 1

   * - ``mask_type``
     - Purpose
     - Key parameters
   * - ``"local"``
     - Defining a subset
     - ``shape`` (``"circle"`` / ``"square"``), ``size``
   * - ``"global"``
     - Defining a Region of Interest (RoI)
     - ``reference_image``, ``boundary``, ``exclusions``

.. tip::
   Every ``Subset``, ``Mesh`` and ``Sequence`` needs a ``"local"`` mask. A
   ``"global"`` mask is only ever passed to a single ``Subset``
   (``global_mask=``); a ``Mesh`` builds its own from its regions.

.. code-block:: python

   # Local: the same shape is used round every subset centre.
   mask_c = gp.Mask(mask_type="local", shape="circle", size=25)
   mask_s = gp.Mask(mask_type="local", shape="square", size=25)

   print(mask_c.pixel_count)          # 1961 pixels in a circle of radius 25
   print(mask_c.pixel_offsets[:3])    # each pixel's [x, y] offset from the centre
   print(mask_c.binary.shape)         # (51, 51): 1 = used, 0 = not

Local vs global — the difference
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. image:: /_static/img/mask_local_vs_global.png
   :alt: Left, a local mask — a circle and a square patch shape drawn around a
         single subset centre on the speckle image. Right, a global mask — a
         binary black-and-white image showing a rectangular active region with
         a smaller rectangular exclusion hole cut out of it.
   :width: 600px
   :align: center

A **local** mask is a small *shape* — just pixel offsets relative to wherever a
subset ends up centred; the same ``Mask`` object is reused at every subset in a
mesh. A **global** mask is a *pre-computed binary image* the size of the whole
photograph — every pixel is resolved once, up front, against a boundary polygon and
any exclusions, rather than re-evaluated per subset.

Global masks
~~~~~~~~~~~~~

A **global mask** computes a binary image of shape (H, W) based on a boundary polygon
and optional exclusion regions. Pixels inside the boundary (and outside exclusions)
are set to 1 (active); all others are 0.

Global masks are passed to ``Subset`` or created standalone with ``Mask(mask_type="global")``.

.. code-block:: python

   import numpy as np

   boundary_nodes = np.array([
       [250.0, 250.0], [250.0, 750.0], [750.0, 750.0], [750.0, 250.0]
   ])
   excl_nodes = np.array([
       [560.0, 560.0], [560.0, 680.0], [680.0, 680.0], [680.0, 560.0]
   ])

   global_mask = gp.Mask(
       mask_type="global",
       reference_image=f_img,
       boundary=gp.PathRegion(boundary_nodes, region_mask_subsets=True),
       exclusions=[gp.PathRegion(excl_nodes, region_mask_subsets=True)],
   )
   print(global_mask.binary.shape)   # (1001, 1001), dtype uint8 — 1 = active

Region
~~~~~~~

``CircleRegion`` and ``PathRegion`` describe the boundary of a mesh or an
exclusion from it, in image px, and how it should follow the specimen through a
``Sequence``. A region is only a description: solving never changes it. Where it
went in each image is read from the solved ``Sequence``
(``sequence.boundary_positions``) or, in the field's units, from a ``Field``
(``field.boundary_positions``). A plain ``(N, 2)`` numpy array is accepted
wherever a region is, as a static region that does not mask subsets.

.. list-table:: ``CircleRegion(centre, radius=50.0, *, vertex_spacing=20.0, tracking="flexible", region_mask_subsets=True, tracking_local_mask=None)``
   :header-rows: 1

   * - Parameter
     - Description
   * - ``centre``
     - ``[x, y]`` centre of the circle
   * - ``radius``
     - Radius in px (default ``50.0``)
   * - ``vertex_spacing``
     - Distance between the polygon's vertices in px (default ``20.0``) — at
       least 6 vertices are always generated
   * - ``tracking``
     - How it follows the specimen (see below; default ``"flexible"``)
   * - ``region_mask_subsets``
     - Mask its pixels out of the subsets: outside a boundary, inside an
       exclusion (default ``True``)
   * - ``tracking_local_mask``
     - The local ``Mask`` of the subset that registers a ``"rigid"`` region
       (default: a circle of the region's radius)

.. list-table:: ``PathRegion(positions, *, centre=None, tracking="flexible", region_mask_subsets=True, tracking_local_mask=None)``
   :header-rows: 1

   * - Parameter
     - Description
   * - ``positions``
     - ``(N, 2)`` polygon vertices ``[x, y]``; with ``tracking="defined"``, the
       polygon in every image, ``(n_images, N, 2)``
   * - ``centre``
     - ``[x, y]`` centre for ``"rigid"`` tracking (default: the vertices' mean)
   * - ``tracking``, ``region_mask_subsets``
     - As for ``CircleRegion``
   * - ``tracking_local_mask``
     - As for ``CircleRegion`` (default: a circle of radius 25)

``tracking`` says how the region moves from image to image:

.. list-table::
   :header-rows: 1

   * - ``tracking``
     - Meaning
   * - ``"flexible"``
     - Every vertex moves with the measured displacement: the region deforms
       (default)
   * - ``"rigid"``
     - The region translates and rotates as one body, registered by its own
       subset at its centre (exclusions; a rigid boundary is tracked as
       flexible)
   * - ``"static"``
     - The region stays where it was given
   * - ``"defined"``
     - The position in every image is given (``PathRegion`` only)

.. code-block:: python

   # CircleRegion: circle centred at (500, 500), radius 200 px
   circle_region = gp.CircleRegion([500.0, 500.0], radius=200.0, vertex_spacing=15.0)

   # PathRegion: a rigid exclusion
   path_region = gp.PathRegion(excl_nodes, tracking="rigid")

   # A polygon given in each of 5 images
   moving = gp.PathRegion(np.stack([excl_nodes + 2.0 * k for k in range(5)]), tracking="defined")

.. image:: /_static/gifs/region_motion.gif
   :alt: Four panels, each a circular region with a red spoke marking
         orientation. Flexible squashes into an ellipse while drifting.
         Rigid rotates (the spoke sweeps around) and translates while
         staying perfectly circular. Static never changes. Defined ripples
         through an irregular three-lobed wobble.
   :width: 460px
   :align: center

What you can read from a region
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   print(circle_region.positions)            # (N, 2) vertices in the first image
   print(circle_region.centre)               # [x, y]
   print(circle_region.radius, circle_region.vertex_spacing)
   print(circle_region.tracking)             # 'flexible'
   print(circle_region.region_mask_subsets)  # True
   print(circle_region.tracking_local_mask)  # the rigid-registration subset's Mask

   # After solving a Sequence over it:
   # sequence.boundary_positions    -> (n_images, N, 2) px, one polygon per image
   # sequence.exclusion_positions   -> one such array per exclusion

Loading an image in the GUI
-------------------------------

.. note::
   A short screen recording of this workflow will be added here.

Run ``geopyv-gui`` (installed with the package; see :doc:`../gui`). It opens
with the **Images** tab active:

1. Click **Import** at the bottom of the left-hand file list.
2. Pick one or more image files (``.png``/``.tif``/``.tiff``/``.bmp``, or the
   lossy ``.jpg``/``.jpeg``) from the file dialog — they're copied into
   the project's image directory and appear in the list.
3. Click an entry in the list to select it — it's shown immediately in the central
   viewer.
4. **Blur** and **Border** on the Images tab set how every image is loaded for
   solving, as ``blur=`` and ``border=`` above; they are saved with the project
   and apply to every Subset, Mesh and Sequence solved in it.

Summary
--------

.. list-table::
   :header-rows: 1

   * - Object
     - When to use
   * - ``Image``
     - Always — wraps every photograph
   * - ``Mask(mask_type="local")``
     - Passed to ``Subset``, ``Mesh``, ``Sequence`` as each subset's shape
   * - ``Mask(mask_type="global")``
     - When you need pixel-level masking of the image
   * - ``CircleRegion``
     - Circular boundary or exclusion that should track the deformation
   * - ``PathRegion``
     - Polygonal boundary or exclusion with optional tracking

**Next:** :doc:`02_subset` — correlating a single subset to find a point displacement.
