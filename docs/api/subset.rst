Subset
======

Correlation at one point; see :doc:`../tutorials/02_subset`.

.. currentmodule:: geopyv_dev

Construct
---------

.. autoclass:: Subset
   :no-members:

.. autoproperty:: Subset.position
.. autoproperty:: Subset.local_mask
.. autoproperty:: Subset.global_mask
.. autoproperty:: Subset.reference_image
.. autoproperty:: Subset.target_image
.. autoproperty:: Subset.subset_order
.. autoproperty:: Subset.time
.. autoproperty:: Subset.soil_properties

Solve
-----

.. automethod:: Subset.solve
.. autoproperty:: Subset.initial_displacement
.. autoproperty:: Subset.initial_displacement_gradient
.. autoproperty:: Subset.solver
.. autoproperty:: Subset.max_update_norm
.. autoproperty:: Subset.max_iterations
.. autoproperty:: Subset.min_c_zncc
.. autoproperty:: Subset.subset_adaptivity
.. autoproperty:: Subset.rigid_grains

Results
-------

.. automethod:: Subset.save
.. autoproperty:: Subset.reference_image_path
.. autoproperty:: Subset.target_image_path
.. autoproperty:: Subset.time_source
.. autoproperty:: Subset.pixel_count
.. autoproperty:: Subset.pixel_intensity_std
.. autoproperty:: Subset.solved
.. autoproperty:: Subset.displacement
.. autoproperty:: Subset.displacement_gradient
.. autoproperty:: Subset.displacement_second_gradient
.. autoproperty:: Subset.c_zncc
.. autoproperty:: Subset.c_znssd
.. autoproperty:: Subset.converged
.. autoproperty:: Subset.iterations
.. autoproperty:: Subset.update_norm

Plots
-----

.. autoproperty:: Subset.history
.. automethod:: Subset.inspect
.. automethod:: Subset.convergence
