Sequence
========

Every image pair of a test; see :doc:`../tutorials/04_sequence`.

.. currentmodule:: geopyv_dev

Construct
---------

.. autoclass:: Sequence
   :no-members:

.. autoproperty:: Sequence.element_size
.. autoproperty:: Sequence.target_number_subsets
.. autoproperty:: Sequence.mesh_order
.. autoproperty:: Sequence.image_kwargs
.. autoproperty:: Sequence.time
.. autoproperty:: Sequence.soil_properties

Solve
-----

.. automethod:: Sequence.solve
.. autoproperty:: Sequence.reference_updating
.. autoproperty:: Sequence.camera_noise
.. autoproperty:: Sequence.warm_start
.. autoproperty:: Sequence.reference_update_subset_regeneration
.. autoproperty:: Sequence.accept_low_correlation
.. autoproperty:: Sequence.mesh_dir

Results
-------

.. automethod:: Sequence.save
.. automethod:: Sequence.mesh_at
.. autoproperty:: Sequence.image_paths
.. autoproperty:: Sequence.n_images
.. autoproperty:: Sequence.n_pairs
.. autoproperty:: Sequence.time_source
.. autoproperty:: Sequence.solved
.. autoproperty:: Sequence.all_converged
.. autoproperty:: Sequence.unsolvable
.. autoproperty:: Sequence.low_correlation_pairs
.. autoproperty:: Sequence.reference_image_indices
.. autoproperty:: Sequence.boundary_positions
.. autoproperty:: Sequence.exclusion_positions

Plots
-----

.. automethod:: Sequence.inspect
.. automethod:: Sequence.convergence
.. automethod:: Sequence.contour
