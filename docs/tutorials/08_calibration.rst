08 — Calibration: pixel to physical coordinates
=================================================

Every DIC measurement starts in **image space** — dimensions are in pixels and things are
distorted by the camera lens. ``Calibration`` maps those measurements to the
**object space** — undistorted measurements in physically meaningful units. For this, a 
known target is used, namely a ChArUco board. 

Why calibrate?
---------------

Uncalibrated PIV/DIC yields pixel displacements and distorted strains. Without calibration,
you cannot:

- Measure undistorted, real-world deformations.
- Compare results across different tests.

Calibration solves the full camera model — intrinsic matrix, lens distortion, and
extrinsic pose — from a set of images of a known planar target. The result is a
``CameraModel``, which maps image points onto the specimen face
(``image_to_object``) and back (``object_to_image``).

Why ChArUco over dot grids?
-----------------------------

Traditional calibration grids use a regular array of dots. In a geotechnics lab the
camera looks at the specimen through a transparent acrylic viewing window — which contributes
to overall image distortion — and dots on the inner wall provide scaling. 

Instead, ChArUco boards combine a chessboard pattern with embedded ArUco markers. Images of the
board are taken by the camera through the viewing window. This gives three advantages:

1. **Sub-pixel corner accuracy** — chessboard corners are detected more precisely
   than dot centroids. 
2. **Partial occlusion tolerance** — ArUco markers identify which corner is which
   even when part of the board is hidden by equipment or the window frame. Dots
   require the full grid to be visible or manual specification of positions. 
3. **No test occlusions** — permanent markers can create occlusions within the region of interest.

Incorporating the viewing window
----------------------------------

The viewing window is a refracting element in the optical path. Calibrating with the
board **without the window** does not capture the window's contribution to the overall distortion.

Instead, image the ChArUco board **through the viewing window** — in the same
optical configuration used during the test. The pinhole model then absorbs the
window's refractive effect into the intrinsic matrix and distortion coefficients,
so the calibration automatically corrects for it.

Camera stability after calibration
-------------------------------------

The calibration is valid only for the exact camera configuration used when the
calibration images were taken. Changing any of the following invalidates it:

- **Aperture** — alters the depth of field and the effective principal point.
- **Focus** — shifts the image plane and changes the focal length.
- **Zoom** — rescales the focal length.
- **Relative camera position or orientation** — changes the distortion effects.

Set focus, aperture, and zoom before calibration and do not touch them again.
If any of these must be changed (e.g. focus for the actual specimen distance), repeat
the calibration at the new settings (this can be done after the test). 

Setup
------

Acquire at least 10 images of the ChArUco board at varied orientations and distances
— from roughly the same working distance as the test — through the viewing window.
Name them consistently (e.g. ``cal_0.png``, ``cal_1.png``, …) in one directory.

.. code-block:: python

   import geopyv_dev as gp

   cal = gp.Calibration(
       "data/calibration/", "cal",   # folder, and the start of the file names ("" = all)
       board_columns=11,
       board_rows=8,
       square_length=16.0,
       marker_length=12.0,
       units="mm",                   # unit of the two lengths and of every calibrated result
   )
   cal.board()                       # the board these settings describe

The settings must match the physical board you printed:

.. list-table::
   :header-rows: 1

   * - Argument
     - Description
   * - ``board_columns``, ``board_rows``
     - Number of chessboard squares across and down
   * - ``square_length``
     - Side length of one chessboard square, in ``units``
   * - ``marker_length``
     - Side length of one ArUco marker, in ``units``
   * - ``aruco_dictionary``
     - The board's marker set, OpenCV's ``DICT_<name>`` (default ``"5X5_1000"``)
   * - ``extension``
     - Image file extension (default ``".png"``; JPEG works but gives a warning)

``cal.board()`` draws the board the settings describe — compare it with the
printed board before collecting images. It works before ``solve()``.

Solving the calibration
------------------------

.. code-block:: python

   cal.solve(
       object_plane_image_index=None,   # accepted photo that sets the object plane (default: the last)
       binarisation_threshold=None,     # grey level to binarise at before detection (default: off)
       min_corners=50,                  # fewest detected corners for a photo to be used
   )

   camera = cal.camera_model
   print(camera)   # CameraModel(fx=..., fy=..., cx=..., cy=..., units="mm")

``min_corners`` controls how many ChArUco corners must be detected for an image to
contribute to the calibration. Images with fewer corners are left out; the ones used
are listed in ``cal.accepted_images``. Increase it if poor images are degrading the
fit; decrease it if too few images pass.

``object_plane_image_index`` picks, by its position in ``cal.accepted_images``, the
photo taken with the board flat on the specimen face; that board sets the object
plane and its coordinates (origin at a corner of the board, axes along its
edges). The default is the last accepted photo. An index past the end raises a
``ValueError``.

``cal.camera_model`` is a ``CameraModel``:

.. list-table::
   :header-rows: 1

   * - Attribute
     - Shape
     - Description
   * - ``intrinsic_matrix``
     - (3, 3)
     - Focal lengths and principal point (px)
   * - ``distortion_coefficients``
     - (5,)
     - Lens distortion ``[k1, k2, p1, p2, k3]``
   * - ``surface``
     - ``Plane``
     - The specimen face; ``surface.extrinsic_matrix`` is its (4, 4) pose
   * - ``units``
     - str
     - Unit of object coordinates

Inspecting the solve
-----------------------

Four plots help you judge whether the solve is any good, all available as methods
on ``cal`` (and as free functions in ``geopyv_dev.plots``):

.. code-block:: python

   cal.inspect(image_index=0)                    # one accepted photo + its detected corners
   cal.coverage()                                # detected corners of every accepted photo
   cal.contour("distortion_magnitude")           # how far the lens moves each corner (px)
   cal.contour("reprojection_error_magnitude")   # detected vs. model-reprojected corners (px)

``inspect`` and ``coverage`` are about corner **detection** — did enough of the
board get seen, and how well is it spread across the frame? ``contour`` is about the
**fit**: ``distortion_u``, ``distortion_v`` and ``distortion_magnitude`` show how far
the lens model moves each corner (independent of the board's pose), while
``reprojection_error_u``, ``_v`` and ``_magnitude`` show the residual between each
detected corner and where the solved model puts it. A good calibration keeps the
reprojection error low and evenly spread, with no strong spatial pattern (a pattern
usually means the board wasn't rigid, or coverage was too sparse in that region).

Moving the object axes
----------------------

The object plane's origin and axes come from the board in the object-plane photo.
``Plane.adjusted`` gives the same plane with new axes — e.g. to put the origin at a
corner of the specimen:

.. code-block:: python

   from geopyv_dev.calibration import Plane

   plane = camera.surface.adjusted(origin=(120.0, 35.0), rotation=(0.0, 0.0, 0.02))
   camera = gp.CameraModel(camera.intrinsic_matrix, camera.distortion_coefficients, plane,
                           units=camera.units)

``origin`` is a point of the current plane, in its object coordinates, that becomes
the new ``(0, 0)``; ``rotation`` is an axis-angle vector (rad) in the plane's own
axes that turns the new axes about that point — ``(0, 0, a)`` turns them in the
plane by ``a``, while a rotation about an in-plane axis tilts the plane itself.
Neither ``camera`` nor ``plane`` is changed; both are fixed once made.

Calibrating objects
---------------------

Not every object in the pipeline should be calibrated:

- **``Subset``, ``Mesh``, and ``Sequence`` are never calibrated.** They are the DIC
  *solve* layer — reference/target images, subset correlation, and propagation all
  happen in pixel space, and nothing about that process depends on physical units.
- **Regions are never calibrated either.** A boundary or exclusion is a
  pixel-space description that ``Mesh``/``Sequence`` build from; its positions in
  physical units come from a calibrated ``Field`` (below). For example:

.. code-block:: python

   boundary_vertices = np.array([
       [50.0, 50.0], [50.0, 350.0], [350.0, 350.0], [350.0, 50.0]
   ])
   boundary = gp.PathRegion(boundary_vertices, region_mask_subsets=False)

   mesh = gp.Mesh(boundary=boundary, target_number_subsets=80, reference_image=f_img, target_image=g_img,
                  element_size=(15.0, 70.0))
   mesh.solve(local_mask=local_mask, seed_position=[200.0, 200.0],
              min_c_zncc=0.75, seed_min_c_zncc=0.9, solver="icgn")

Regions stay in pixels: a region is a description the mesh is built from, and
is never changed. The boundary and exclusions in physical units come from a
calibrated ``Field``: ``field.boundary_positions`` and
``field.exclusion_positions`` give their vertices in every image, converted with
the particles.

- **``Particle``/``Field`` calibrate at solve time.** This is where a physically
  meaningful, continuous position and strain path is actually constructed, so it's
  the natural place to convert to object space — see below.

Calibrated Mesh contours
----------------------------

For a quick full-field look at calibrated displacement without building a
``Particle``/``Field``, pass ``calibration=`` (a ``CameraModel`` or a solved
``Calibration``) to ``mesh.contour()``:

.. code-block:: python

   mesh.contour("displacement_magnitude", calibration=cal)

Only the **plotted value** changes — the background image and the subsets'
positions stay in pixels. The image is a photograph, and lens distortion means a
calibrated position isn't just a rescaled pixel position; drawing calibrated
positions over the image would misalign the two. ``calibration=``
only applies to ``"u"``, ``"v"`` and ``"displacement_magnitude"``; passing it alongside
``"c_zncc"``, ``"iterations"``, or ``"update_norms"`` raises a ``ValueError``, since those
aren't spatial quantities.

Applying calibration to a Field
----------------------------------

Pass the solved ``Calibration`` (or its ``CameraModel``) to ``Field.solve()``:

.. code-block:: python

   sequence = gp.load("data/sequence.pyv")

   field = gp.Field(sequence, depth=50.0)
   field.solve(calibration=cal)
   print(field.calibration)   # the CameraModel used

With ``calibration`` supplied:

- Particle initial positions are converted from pixels to object space before
  the first step.
- Each step's displacement and deformation gradient are converted to object space.
- ``field.calibration`` holds the camera model used, and plot labels show its units.
- Plots still draw over the image in pixels: each particle is drawn where it is
  on the image, and only the plotted values (displacements, strains, rates) are in
  calibrated units. ``field.displacements``, ``field.boundary_positions`` and the
  other getters are in calibrated units.
- ``field.depth`` should be set to the specimen thickness in the camera model's
  ``units`` so that volumetric strains are computed correctly.

Save and reload
-----------------

.. code-block:: python

   cal.save("data/calibration.pyv")
   cal = gp.load("data/calibration.pyv")

   cal.camera_model.save("data/camera.pyv")   # the camera model on its own
   camera = gp.load("data/camera.pyv")

A saved ``Calibration`` keeps its settings, the camera model, and the detections
behind ``inspect``/``coverage``/``contour`` (corners, ids, accepted photo paths,
reprojected corners), so a reloaded one supports all of those immediately; it can
also be solved again while the photos are still where they were.

Making a ``CameraModel`` directly
----------------------------------

A ``CameraModel`` can be built without a ``Calibration`` if you already have the
matrices from another source (e.g. a previous OpenCV calibration):

.. code-block:: python

   import numpy as np
   from geopyv_dev.calibration import Plane

   pose = np.eye(4)
   pose[2, 3] = 500.0            # specimen face 500 mm in front of the camera, facing it
   camera = gp.CameraModel(
       np.array([[2150.0, 0.0, 960.0],
                 [0.0, 2150.0, 540.0],
                 [0.0,    0.0,   1.0]]),
       [-0.12, 0.05, 0.0, 0.0, 0.0],
       Plane(pose),
       units="mm",
   )

   # Map image pixels to object coordinates
   imgpnts = np.array([[960.0, 540.0]])   # image centre
   objpnts = camera.image_to_object(imgpnts)
   print(objpnts)                          # about [[0, 0]]

   # Round-trip check
   recovered = camera.object_to_image(objpnts)

Calibrating in the GUI
------------------------

.. note::
   A short screen recording of this workflow will be added here.

1. Switch to the **Calibration** tab, click **New** and **Import board images…**
   (they are copied into the project's ``Images/Calibration/`` folder).
2. Enter the board: **Columns**, **Rows**, **Square length**, **Marker length**
   and their **Units** (default mm), and optionally the **Object-plane image**,
   **Threshold** and **Minimum corners** of ``solve`` above. Click **Solve**;
   detection and the camera fit run in OpenCV, so this needs
   ``pip install "geopyv_dev[calibration]"``.
3. View the result as **Inspect**, **Coverage**, **Lens distortion** or
   **Reprojection error** (``u``, ``v`` or magnitude).
4. **Import** instead loads a calibration saved from a script
   (``cal.save(...)``), with or without OpenCV.
5. The **Units** choice in the Meshes, Sequences, Particles and Fields tabs then
   offers this calibration: values and labels change to its units, and plots are
   still drawn over the image in pixels.
