Moving to 0.3
=============

Version 0.3.0 reworks the Python interface so that every object works the same
way and every name says what it is. It is a clean break: the old names are
gone, not kept as aliases. This page lists what changed, with before/after
examples for the larger changes and old → new tables for the renames.

Every object now has the same shape:

.. code-block:: python

   thing = gp.Thing(data, ...)          # construct from data; flat named arguments
   thing.solve(setting=...)             # keyword-only settings; changes thing, returns None
   thing.result                         # read-only results (raise before solve)
   thing.setting                        # every setting the solve used, read back by name
   thing.plot(..., ax=None, show=True, block=True, save=None)
   thing.save(path)                     # gp.load(path) gives the same class back
   thing.child_at(i)                    # mesh_at, particle_at, grains_at

Saved files
-----------

0.3.0 reads only ``.pyv`` files written by 0.3.0: files saved by earlier
versions must be solved again. Everything a solve used is now stored in the
file and can be read back from the loaded object (``mesh.min_c_zncc``,
``sequence.warm_start``, ...).

Before and after
----------------

Subset
~~~~~~

.. code-block:: python

   # 0.2
   subset = gp.Subset(coord, template, f_img, g_img)
   subset.solve(p_0=..., tolerance=0.75, max_norm=1e-3)
   u, v = subset.p[:2]

   # 0.3
   subset = gp.Subset(position, local_mask, reference_image, target_image)
   subset.solve(initial_displacement=(0.0, 0.0), min_c_zncc=0.75, max_update_norm=1e-5)
   u, v = subset.displacement
   gradient = subset.displacement_gradient          # [[du/dx, du/dy], [dv/dx, dv/dy]]

``max_update_norm`` now defaults to 1e-5 for a Subset too (it was 1e-3).

Mesh
~~~~

.. code-block:: python

   # 0.2
   mesh = gp.Mesh(boundary, target_nodes=80, f_img=f_img, g_img=g_img,
                  size=(15.0, 70.0), exclusions=[hole], exclusions_hard=[True])
   mesh.solve(template, seed_coord, seed_warp=[0.0] * 6, tolerance=0.75,
              solver_options={"masking": "adaptive"})
   nodes, p = mesh.nodes, mesh.p

   # 0.3
   hole = gp.PathRegion(hole_vertices)               # masks its pixels by default
   mesh = gp.Mesh(boundary, target_number_subsets=80, reference_image=f_img,
                  target_image=g_img, element_size=(15.0, 70.0), exclusions=[hole])
   mesh.solve(local_mask, seed_position, seed_displacement=(0.0, 0.0),
              min_c_zncc=0.75, subset_adaptivity=True)
   positions = mesh.positions
   displacements, gradients = mesh.displacements, mesh.displacement_gradients

Sequence
~~~~~~~~

.. code-block:: python

   # 0.2
   sequence.solve(template, seed_coord, seed_warp=[0.0] * 6, tolerance=0.75,
                  options=gp.SequenceOptions(guide=True, sync=True, sequential=False),
                  border=20, save="meshes/")
   u = sequence.displacements(3)[:, 0]
   updates = sequence.reference_updates

   # 0.3  (image loading is set on the Sequence: image_kwargs={"blur": True, "border": 20})
   sequence.solve(local_mask, seed_position, min_c_zncc=0.75,
                  reference_updating="correlation", mesh_dir="meshes/")
   u = sequence.mesh_at(3).displacements[:, 0]
   references = sequence.reference_image_indices    # per image, the image it was measured against

Particle and Field
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # 0.2
   field = gp.Field(sequence, track=True)
   field.solve(factor=0.0, true_incs=True, strain_method=None, calibration=cal.params)
   u = field.particles[3].warps[:, 0]
   field.contour(quantity="R", window=(0, 5), absolute=True)

   # 0.3
   field = gp.Field(sequence, description="lagrangian")
   field.solve(calibration=cal.camera_model)
   u = field.displacements[3, :, 0]
   field.contour("displacement_magnitude_accumulated", image_range=(0, 5))

Every step (rates, trace colours, ``Sequence.contour``) is now measured from the
previous image. The old default measured it from the pair's reference image
("leapfrog"); that option is gone.

Speckle
~~~~~~~

One ``gp.Speckle`` makes every synthetic series: you choose what the specimen
looks like (``material=``) and how it deforms (``deformation=``):

.. code-block:: python

   # 0.3
   speckle = gp.Speckle(
       "images/shear", "shear", 5,
       material=gp.speckle.material.Sand(matrix_brightness=120,
                                         artificial_seeding_brightness=220,
                                         artificial_seeding_ratio=0.2),
       deformation=gp.speckle.deformation.ShearBand(nominal_shear_strain=0.08, width=100.0),
   )
   speckle.solve(seed=42)

There is no default material, and the output is PNG by default (JPEG gives a
warning).

Calibration
~~~~~~~~~~~

.. code-block:: python

   # 0.3
   cal = gp.Calibration("images/board", "cal", board_columns=11, board_rows=8,
                        square_length=15.0, marker_length=11.0, units="mm")
   cal.solve(object_plane_image_index=None, min_corners=50)
   camera = cal.camera_model                        # what calibration= takes
   field.solve(calibration=camera)

Renamed and removed
-------------------

Images, masks and regions
~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 0.2
     - 0.3
   * - ``Image(filepath=)``, ``.filepath``
     - ``Image(path=)``, ``.path``
   * - ``Image(image_gs=)``, ``.image_gs``
     - ``pixel_intensities``
   * - ``Image.qcqt``
     - removed
   * - ``f_img``, ``g_img``, ``f_img_path``, ``g_img_path``
     - ``reference_image``, ``target_image``, ``reference_image_path``, ``target_image_path``
   * - ``Mask(mask_type="global", f_img=)``
     - ``Mask(mask_type="global", reference_image=)``
   * - ``Mask.n_px``, ``Mask.coords``, ``Mask.subset_mask``
     - ``Mask.pixel_count``, ``Mask.pixel_offsets``, ``Mask.binary`` (0.3.1; ``binary``
       is now a local mask's square too, not only a global mask's image)
   * - ``Mask.dimension``, ``Mask.m_n_px``, ``Mask.mask()``
     - removed in 0.3.1 (``shape`` says circle or square; subsets apply masks themselves)
   * - template (``template_shape``, ``template_size``, ``template_mask``)
     - ``local_mask`` (a ``Mask`` with ``.shape`` and ``.size``)
   * - ``template_sizes``, ``template_n_px``
     - ``local_mask_sizes``, ``pixel_count``
   * - region ``hard=``
     - ``region_mask_subsets=``
   * - ``Mesh(exclusions_hard=)``
     - each exclusion's own ``region_mask_subsets``
   * - ``CircleRegion(size=)``
     - ``vertex_spacing=``
   * - ``PathRegion(nodes=)``
     - ``PathRegion(positions)``
   * - ``PathRegion(radius=)`` (rigid tracking subset)
     - ``tracking_local_mask=`` (a local ``Mask``)
   * - region history and mutation (``update``, ``store_*``, ``history_*``,
       ``current_*``, ``counter``, ``ref_index``), ``Calibration.calibrate(region)``
     - removed; regions are fixed descriptions with ``tracking=``
       (``"flexible"``, ``"rigid"``, ``"static"``, ``"defined"``), followed
       inside the ``Sequence``; read back ``sequence.boundary_positions`` /
       ``exclusion_positions``
   * - ``Region(compensate=)``
     - removed

Correlation settings and results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 0.2
     - 0.3
   * - ``coord``, ``seed_coord``
     - ``position``, ``seed_position``
   * - ``p``, ``p_0``, ``seed_warp``
     - ``displacement`` / ``displacement_gradient`` / ``displacement_second_gradient``;
       ``initial_displacement`` (+ ``initial_displacement_gradient``);
       ``seed_displacement`` (+ ``seed_displacement_gradient``)
   * - ``tolerance``, ``seed_tolerance``
     - ``min_c_zncc``, ``seed_min_c_zncc``
   * - ``max_norm``, ``norm`` / ``norms``
     - ``max_update_norm``, ``update_norm`` / ``update_norms``
   * - ``sigma_intensity``
     - ``pixel_intensity_std``
   * - ``Subset.history`` (list of tuples)
     - dict of arrays ``{"update_norm", "c_zncc", "c_znssd"}``
   * - ``solver_options={...}``, ``algorithm=`` / ``method=``
     - flat arguments: ``solver="icgn" | "fagn"``, ``subset_adaptivity``,
       ``rigid_grains``, ``max_threads``
   * - ``masking="adaptive"``
     - ``subset_adaptivity=True``
   * - ``texture="rigid"``, ``rigid_speckles``
     - ``rigid_grains=True``
   * - ``preconditioning``, ``layer_rg_*``
     - removed (``warm_start`` and ``max_threads`` remain)
   * - ``Mesh(noise=)``
     - ``still_pair=``
   * - ``Mesh(size=)``, ``target_nodes``
     - ``element_size=(min, max)``, ``target_number_subsets``
   * - ``Mesh.nodes``, ``seed_node``, ``areas``
     - ``positions``, ``seed_subset_index``, ``element_areas``
   * - ``Mesh.boundary``, ``Mesh.exclusions`` (index arrays)
     - ``boundary_indices``, ``exclusion_indices``
   * - ``Mesh.warps``, ``Mesh.seams``, ``Mesh.dt``
     - removed (``mesh.time`` gives both image times)
   * - ``Mesh.solve(override_active=)``
     - removed (a ``Sequence`` sets it for ``accept_low_correlation``)
   * - plot quantities ``"C_ZNCC"``, ``"norm"``, ``"R"``, ...
     - the getter names: ``"c_zncc"``, ``"update_norms"``, ``"displacement_magnitude"``

Sequences
~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 0.2
     - 0.3
   * - ``SequenceOptions(guide, sync, sequential, override_)``
     - removed: the reference strategy is ``reference_updating``, low correlation
       ``accept_low_correlation``; ``guide`` and ``sync`` are always on
   * - ``sequential=True``
     - ``reference_updating="every"``
   * - ``trigger``, ``residual_ratio``
     - ``reference_updating="residual"`` with ``camera_noise`` (ratio fixed at 1.5)
   * - ``guidance``
     - ``warm_start="temporal" | "spatial"``
   * - ``topology``
     - ``reference_update_subset_regeneration``
   * - ``override_log``
     - ``low_correlation_pairs``
   * - ``reference_updates``
     - ``reference_image_indices``
   * - ``solve(save=)``
     - ``solve(mesh_dir=)``
   * - ``solve(border=, load_blur=)``
     - ``Sequence(image_kwargs={"border": ..., "blur": ...})``
   * - per-pair methods (``displacements(i)``, ``c_zncc(i)``, ``nodes(i)``,
       ``iterations(i)``, ...), ``mesh_solutions``, ``mesh_solution_at``
     - ``sequence.mesh_at(i)`` (a ``Mesh``), ``n_pairs``
   * - ``n_frames()``, ``inc_no``
     - ``n_images``
   * - ``increment_displacements(mode=)``, ``mode="leapfrog"``
     - removed; every step is from the previous image

Particles and fields
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 0.2
     - 0.3
   * - ``track=True | False``
     - ``description="lagrangian" | "eulerian"``
   * - ``Particle(initial_warp=)``
     - ``initial_position``, ``initial_displacement_gradient``
   * - ``incs``, ``warps``
     - ``displacements``, ``deformation_gradients``, ``strain(measure, frame)``
   * - ``field.particles``
     - ``field.particle_at(i)``, ``n_particles``; whole-field arrays
       ``field.displacements``, ``field.strain()``
   * - ``solve(factor=, true_incs=)``
     - removed
   * - ``strain_method`` (meshless, mesh shape functions), ``MeshlessParams``
     - ``strain_method="overlapping_subsets" | "element_subsets"``
   * - ``measure="engineering"``
     - ``measure="small"``
   * - quantity ``"R"``, ``"warps"``
     - ``"displacement_magnitude"``; flat names (``"eps_xx"``, ``"gamma_max"``,
       ``"rotation"``, ...; see :doc:`api/quantities`)
   * - ``window=``, ``increment=``
     - ``image_range=(start, stop)``
   * - ``rate=True``, ``absolute=True``
     - quantity suffixes ``_rate``, ``_accumulated`` (e.g. ``"gamma_max_accumulated_rate"``)
   * - ``image_0_path``, ``Field.region``
     - internal; ``boundary_positions`` / ``exclusion_positions``
   * - ``calibration=cal.params``
     - ``calibration=cal.camera_model`` (or the solved ``Calibration``)

Speckle
~~~~~~~

.. list-table::
   :header-rows: 1

   * - 0.2
     - 0.3
   * - one class per pattern, ``image_cfg`` / ``scale_cfg`` / ``noise_cfg`` dicts
     - ``gp.Speckle(image_dir, prefix, n_images, material=, deformation=, ...)``
       with ``position_noise``, ``intensity_noise``, ``progression_spacing``
   * - ``WarpMode``, ``comp``, ``warp(i, coords)``
     - ``gp.speckle.deformation.Uniform`` / ``Rotation`` / ``ShearBand`` /
       ``CircularShear``; ``displacement(i, coords)``,
       ``displacement_gradient(i, coords)``
   * - ``option``, ``tau``, ``r1`` / ``r2``
     - ``profile``, ``corner_length``, ``inner_radius`` / ``outer_radius``
   * - soil settings dict, ``soil_properties={...}``
     - ``gp.speckle.material.Sand`` / ``Clay`` / ``Synthetic``, also taken by
       ``soil_properties=``
   * - ``seed_brightness``, ``seed_spread``, ``asr``
     - ``artificial_seeding_brightness``, ``artificial_seeding_spread``,
       ``artificial_seeding_ratio``
   * - ``grains``, ``psd``, ``aspect_ratio_sd``, ``aspect`` (≥ 1)
     - ``grain_sizes``, ``particle_size_distribution``, ``aspect_ratio_std``,
       ``aspect_ratio`` (≤ 1, narrowest / widest)
   * - ``outlines``, ``pattern_size``, ``texture_size``, ``blur``
     - ``outline_report``, ``matrix_pattern_size``, ``grain_texture_size``, ``lens_blur``
   * - ``n_speckles``, ``speckle_radius``, cluster grains, ``speckle_limit``
     - ``n_grains``, ``grain_radius``; cluster grains and ``speckle_limit`` removed
   * - ``speckle_positions``, ``grains(i)``
     - ``grains_at(i)`` (every material)
   * - ``ShearBand`` ``"quadratic"`` profile
     - removed (``Uniform(displacement_second_gradient=...)`` for the two-sided form)

Calibration
~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 0.2
     - 0.3
   * - ``calibration_dir``, ``common_name``
     - ``image_dir``, ``prefix``
   * - ``board_parameters`` tuple, cv2 ``dictionary``
     - ``board_columns``, ``board_rows``, ``square_length``, ``marker_length``,
       ``aruco_dictionary="5X5_1000"``, ``units="mm"``
   * - constructor ``show=True``
     - ``cal.board()``
   * - ``solve(ext_id=, binary_threshold=, acceptance_threshold=)``
     - ``solve(object_plane_image_index=, binarisation_threshold=, min_corners=)``
   * - ``cal.params``, ``CalibrationParams``
     - ``cal.camera_model``, ``gp.CameraModel(intrinsic_matrix,
       distortion_coefficients, surface=gp.calibration.Plane(extrinsic_matrix), units=)``
   * - ``intmat``, ``dist``, ``extmat``
     - ``intrinsic_matrix``, ``distortion_coefficients``, ``Plane.extrinsic_matrix``
   * - ``i2o``, ``o2i``
     - ``image_to_object``, ``object_to_image``
   * - ``modify(dangles, centre)``
     - ``Plane.adjusted(rotation=, origin=)`` (returns a new Plane)
   * - ``visualise``, ``error``
     - ``coverage()``, ``contour(quantity=...)``

Validation
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 0.2
     - 0.3
   * - one Validation over several fields
     - one ``gp.Validation(speckle, field, label=None)`` per field; stack plots with ``ax=``
   * - ``solve(cumulative=, skim=)``
     - ``solve(basis="total" | "step", exclude_worst=0)``
   * - ``standard_error``, ``mean_error``, ``strain_error``,
       ``noise_standard_error``, ``noise_mean_error``
     - ``error(quantity, statistic="std" | "mean" | "rms")``
   * - ``spatial_error``
     - ``contour(quantity, image_index)``
   * - ``scale=``, ``plot=``
     - ``log_axes=``, ``style="scatter" | "line"``

Module level
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 0.2
     - 0.3
   * - ``gp.save(obj, path)``
     - ``obj.save(path)``
   * - plot ``save=False``
     - ``save=None``
   * - geometry, mesh, particle and field helper functions
       (``field_distribute_particles``, ``mask_image``, ...)
     - removed from ``gp.``; a Field places its particles itself
       (``initial_positions=`` for your own)
