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

.. autoproperty:: Speckle.n_images
.. autoproperty:: Speckle.position_noise
.. autoproperty:: Speckle.deformation
.. autoproperty:: Speckle.image_dir
.. autoproperty:: Speckle.prefix
.. autoproperty:: Speckle.image_size
.. autoproperty:: Speckle.extension
.. autoproperty:: Speckle.intensity_noise
.. autoproperty:: Speckle.progression
.. autoproperty:: Speckle.progression_spacing
.. autoproperty:: Speckle.log_spacing_min
.. autoproperty:: Speckle.material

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

.. autoproperty:: Sand.rigid_grains
.. autoproperty:: Sand.artificial_seeding_brightness
.. autoproperty:: Sand.grain_texture_size
.. autoproperty:: Sand.grain_sizes
.. autoproperty:: Sand.matrix_spread
.. autoproperty:: Sand.aspect_ratio
.. autoproperty:: Sand.grain_texture
.. autoproperty:: Sand.d_p
.. autoproperty:: Sand.outline_report
.. autoproperty:: Sand.lens_blur
.. autoproperty:: Sand.artificial_seeding_ratio
.. autoproperty:: Sand.grain_dome
.. autoproperty:: Sand.grain_rim
.. autoproperty:: Sand.grain_tilt
.. autoproperty:: Sand.aspect_ratio_std
.. autoproperty:: Sand.depth_layers
.. autoproperty:: Sand.particle_size_distribution
.. autoproperty:: Sand.matrix_brightness
.. autoproperty:: Sand.artificial_seeding_spread

Clay
----

.. currentmodule:: geopyv_dev.speckle.material

Construct
~~~~~~~~~

.. autoclass:: Clay
   :no-members:

.. autoproperty:: Clay.particle_size_distribution
.. autoproperty:: Clay.matrix_pattern_size
.. autoproperty:: Clay.aspect_ratio_std
.. autoproperty:: Clay.grain_texture_size
.. autoproperty:: Clay.grain_rim
.. autoproperty:: Clay.artificial_seeding_ratio
.. autoproperty:: Clay.grain_sizes
.. autoproperty:: Clay.d_p
.. autoproperty:: Clay.lens_blur
.. autoproperty:: Clay.matrix_brightness
.. autoproperty:: Clay.artificial_seeding_spread
.. autoproperty:: Clay.grain_dome
.. autoproperty:: Clay.artificial_seeding_brightness
.. autoproperty:: Clay.aspect_ratio
.. autoproperty:: Clay.rigid_grains
.. autoproperty:: Clay.grain_tilt
.. autoproperty:: Clay.outline_report
.. autoproperty:: Clay.grain_texture
.. autoproperty:: Clay.matrix_spread

Synthetic
---------

.. currentmodule:: geopyv_dev.speckle.material

Construct
~~~~~~~~~

.. autoclass:: Synthetic
   :no-members:

.. autoproperty:: Synthetic.n_grains
.. autoproperty:: Synthetic.grain_radius
.. autoproperty:: Synthetic.aspect_ratio
.. autoproperty:: Synthetic.rigid_grains
.. autoproperty:: Synthetic.grain_shape
.. autoproperty:: Synthetic.grain_rotation
.. autoproperty:: Synthetic.grain_overlap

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

.. autoproperty:: ShearBand.nominal_shear_strain
.. autoproperty:: ShearBand.width
.. autoproperty:: ShearBand.origin
.. autoproperty:: ShearBand.profile
.. autoproperty:: ShearBand.corner_length

CircularShear
-------------

.. currentmodule:: geopyv_dev.speckle.deformation

Construct
~~~~~~~~~

.. autoclass:: CircularShear
   :no-members:

.. autoproperty:: CircularShear.outer_radius
.. autoproperty:: CircularShear.angle
.. autoproperty:: CircularShear.inner_radius
.. autoproperty:: CircularShear.corner_length
.. autoproperty:: CircularShear.origin
