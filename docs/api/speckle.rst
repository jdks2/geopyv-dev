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

.. autoproperty:: Speckle.extension
.. autoproperty:: Speckle.n_images
.. autoproperty:: Speckle.image_dir
.. autoproperty:: Speckle.progression_spacing
.. autoproperty:: Speckle.log_spacing_min
.. autoproperty:: Speckle.material
.. autoproperty:: Speckle.prefix
.. autoproperty:: Speckle.image_size
.. autoproperty:: Speckle.progression
.. autoproperty:: Speckle.intensity_noise
.. autoproperty:: Speckle.deformation
.. autoproperty:: Speckle.position_noise

Solve
~~~~~

.. automethod:: Speckle.solve

Results
~~~~~~~

.. automethod:: Speckle.save
.. automethod:: Speckle.displacement
.. automethod:: Speckle.displacement_gradient
.. automethod:: Speckle.grains_at
.. autoproperty:: Speckle.rigid_grains
.. autoproperty:: Speckle.solved

Sand
----

.. currentmodule:: geopyv_dev.speckle.material

Construct
~~~~~~~~~

.. autoclass:: Sand
   :no-members:

.. autoproperty:: Sand.aspect_ratio
.. autoproperty:: Sand.artificial_seeding_ratio
.. autoproperty:: Sand.artificial_seeding_brightness
.. autoproperty:: Sand.grain_rim
.. autoproperty:: Sand.grain_texture_size
.. autoproperty:: Sand.rigid_grains
.. autoproperty:: Sand.grain_sizes
.. autoproperty:: Sand.artificial_seeding_spread
.. autoproperty:: Sand.grain_tilt
.. autoproperty:: Sand.lens_blur
.. autoproperty:: Sand.d_p
.. autoproperty:: Sand.outline_report
.. autoproperty:: Sand.matrix_brightness
.. autoproperty:: Sand.aspect_ratio_std
.. autoproperty:: Sand.matrix_spread
.. autoproperty:: Sand.particle_size_distribution
.. autoproperty:: Sand.grain_dome
.. autoproperty:: Sand.grain_texture
.. autoproperty:: Sand.depth_layers

Clay
----

.. currentmodule:: geopyv_dev.speckle.material

Construct
~~~~~~~~~

.. autoclass:: Clay
   :no-members:

.. autoproperty:: Clay.outline_report
.. autoproperty:: Clay.particle_size_distribution
.. autoproperty:: Clay.artificial_seeding_brightness
.. autoproperty:: Clay.d_p
.. autoproperty:: Clay.matrix_spread
.. autoproperty:: Clay.grain_sizes
.. autoproperty:: Clay.grain_dome
.. autoproperty:: Clay.matrix_pattern_size
.. autoproperty:: Clay.artificial_seeding_spread
.. autoproperty:: Clay.aspect_ratio
.. autoproperty:: Clay.matrix_brightness
.. autoproperty:: Clay.artificial_seeding_ratio
.. autoproperty:: Clay.grain_texture
.. autoproperty:: Clay.lens_blur
.. autoproperty:: Clay.grain_tilt
.. autoproperty:: Clay.aspect_ratio_std
.. autoproperty:: Clay.grain_texture_size
.. autoproperty:: Clay.grain_rim

Synthetic
---------

.. currentmodule:: geopyv_dev.speckle.material

Construct
~~~~~~~~~

.. autoclass:: Synthetic
   :no-members:

.. autoproperty:: Synthetic.rigid_grains
.. autoproperty:: Synthetic.grain_shape
.. autoproperty:: Synthetic.grain_overlap
.. autoproperty:: Synthetic.n_grains
.. autoproperty:: Synthetic.aspect_ratio
.. autoproperty:: Synthetic.grain_rotation
.. autoproperty:: Synthetic.grain_radius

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

.. autoproperty:: Uniform.displacement_second_gradient
.. autoproperty:: Uniform.displacement
.. autoproperty:: Uniform.displacement_gradient
.. autoproperty:: Uniform.origin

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

.. autoproperty:: ShearBand.width
.. autoproperty:: ShearBand.corner_length
.. autoproperty:: ShearBand.profile
.. autoproperty:: ShearBand.nominal_shear_strain
.. autoproperty:: ShearBand.origin

CircularShear
-------------

.. currentmodule:: geopyv_dev.speckle.deformation

Construct
~~~~~~~~~

.. autoclass:: CircularShear
   :no-members:

.. autoproperty:: CircularShear.inner_radius
.. autoproperty:: CircularShear.outer_radius
.. autoproperty:: CircularShear.angle
.. autoproperty:: CircularShear.origin
.. autoproperty:: CircularShear.corner_length
