Speckle
=======

Synthetic image series with a known deformation; see :doc:`../tutorials/01_images_and_masks`.

Speckle
-------

.. currentmodule:: geopyv_dev

Construct
~~~~~~~~~

.. autoclass:: Speckle
   :no-members:

.. autoproperty:: Speckle.log_spacing_min
.. autoproperty:: Speckle.material
.. autoproperty:: Speckle.extension
.. autoproperty:: Speckle.progression_spacing
.. autoproperty:: Speckle.image_size
.. autoproperty:: Speckle.progression
.. autoproperty:: Speckle.position_noise
.. autoproperty:: Speckle.n_images
.. autoproperty:: Speckle.deformation
.. autoproperty:: Speckle.image_dir
.. autoproperty:: Speckle.intensity_noise
.. autoproperty:: Speckle.prefix

Solve
~~~~~

.. automethod:: Speckle.solve

Results
~~~~~~~

.. automethod:: Speckle.save
.. automethod:: Speckle.displacement
.. automethod:: Speckle.displacement_gradient
.. automethod:: Speckle.grains_at
.. autoproperty:: Speckle.solved
.. autoproperty:: Speckle.rigid_grains

Sand
----

.. currentmodule:: geopyv_dev.speckle.material

Construct
~~~~~~~~~

.. autoclass:: Sand
   :no-members:

.. autoproperty:: Sand.grain_dome
.. autoproperty:: Sand.aspect_ratio
.. autoproperty:: Sand.matrix_spread
.. autoproperty:: Sand.grain_texture
.. autoproperty:: Sand.grain_rim
.. autoproperty:: Sand.depth_layers
.. autoproperty:: Sand.aspect_ratio_std
.. autoproperty:: Sand.rigid_grains
.. autoproperty:: Sand.artificial_seeding_brightness
.. autoproperty:: Sand.particle_size_distribution
.. autoproperty:: Sand.grain_texture_size
.. autoproperty:: Sand.grain_sizes
.. autoproperty:: Sand.matrix_brightness
.. autoproperty:: Sand.artificial_seeding_ratio
.. autoproperty:: Sand.lens_blur
.. autoproperty:: Sand.artificial_seeding_spread
.. autoproperty:: Sand.grain_tilt
.. autoproperty:: Sand.d_p
.. autoproperty:: Sand.outline_report

Clay
----

.. currentmodule:: geopyv_dev.speckle.material

Construct
~~~~~~~~~

.. autoclass:: Clay
   :no-members:

.. autoproperty:: Clay.grain_rim
.. autoproperty:: Clay.artificial_seeding_ratio
.. autoproperty:: Clay.aspect_ratio
.. autoproperty:: Clay.grain_texture_size
.. autoproperty:: Clay.matrix_spread
.. autoproperty:: Clay.grain_tilt
.. autoproperty:: Clay.artificial_seeding_brightness
.. autoproperty:: Clay.d_p
.. autoproperty:: Clay.matrix_brightness
.. autoproperty:: Clay.grain_sizes
.. autoproperty:: Clay.aspect_ratio_std
.. autoproperty:: Clay.artificial_seeding_spread
.. autoproperty:: Clay.outline_report
.. autoproperty:: Clay.lens_blur
.. autoproperty:: Clay.grain_dome
.. autoproperty:: Clay.grain_texture
.. autoproperty:: Clay.particle_size_distribution
.. autoproperty:: Clay.matrix_pattern_size

Synthetic
---------

.. currentmodule:: geopyv_dev.speckle.material

Construct
~~~~~~~~~

.. autoclass:: Synthetic
   :no-members:

.. autoproperty:: Synthetic.grain_shape
.. autoproperty:: Synthetic.grain_rotation
.. autoproperty:: Synthetic.grain_overlap
.. autoproperty:: Synthetic.aspect_ratio
.. autoproperty:: Synthetic.grain_radius
.. autoproperty:: Synthetic.rigid_grains
.. autoproperty:: Synthetic.n_grains

Plots
~~~~~

.. autoproperty:: Synthetic.coverage

Uniform
-------

.. currentmodule:: geopyv_dev.speckle.deformation

Construct
~~~~~~~~~

.. autoclass:: Uniform
   :no-members:

.. autoproperty:: Uniform.displacement
.. autoproperty:: Uniform.displacement_second_gradient
.. autoproperty:: Uniform.origin
.. autoproperty:: Uniform.displacement_gradient

Rotation
--------

.. currentmodule:: geopyv_dev.speckle.deformation

Construct
~~~~~~~~~

.. autoclass:: Rotation
   :no-members:

.. autoproperty:: Rotation.angle
.. autoproperty:: Rotation.origin

ShearBand
---------

.. currentmodule:: geopyv_dev.speckle.deformation

Construct
~~~~~~~~~

.. autoclass:: ShearBand
   :no-members:

.. autoproperty:: ShearBand.profile
.. autoproperty:: ShearBand.nominal_shear_strain
.. autoproperty:: ShearBand.corner_length
.. autoproperty:: ShearBand.origin
.. autoproperty:: ShearBand.width

CircularShear
-------------

.. currentmodule:: geopyv_dev.speckle.deformation

Construct
~~~~~~~~~

.. autoclass:: CircularShear
   :no-members:

.. autoproperty:: CircularShear.angle
.. autoproperty:: CircularShear.corner_length
.. autoproperty:: CircularShear.outer_radius
.. autoproperty:: CircularShear.origin
.. autoproperty:: CircularShear.inner_radius
