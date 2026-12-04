Mesh
====

Subsets over a region, solved outward from a seed; see :doc:`../tutorials/03_mesh`.

.. currentmodule:: geopyv_dev

Construct
---------

.. autoclass:: Mesh
   :no-members:

.. autoproperty:: Mesh.mesh_order
.. autoproperty:: Mesh.element_size
.. autoproperty:: Mesh.target_number_subsets
.. autoproperty:: Mesh.time
.. autoproperty:: Mesh.soil_properties
.. autoproperty:: Mesh.reference_image
.. autoproperty:: Mesh.target_image

Solve
-----

.. automethod:: Mesh.solve
.. autoproperty:: Mesh.local_mask
.. autoproperty:: Mesh.seed_position
.. autoproperty:: Mesh.seed_displacement
.. autoproperty:: Mesh.seed_displacement_gradient
.. autoproperty:: Mesh.seed_min_c_zncc
.. autoproperty:: Mesh.subset_order
.. autoproperty:: Mesh.solver
.. autoproperty:: Mesh.max_update_norm
.. autoproperty:: Mesh.max_iterations
.. autoproperty:: Mesh.min_c_zncc
.. autoproperty:: Mesh.subset_adaptivity
.. autoproperty:: Mesh.rigid_grains
.. autoproperty:: Mesh.max_threads

Results
-------

.. automethod:: Mesh.save
.. autoproperty:: Mesh.positions
.. autoproperty:: Mesh.elements
.. autoproperty:: Mesh.boundary_indices
.. autoproperty:: Mesh.exclusion_indices
.. autoproperty:: Mesh.time_source
.. autoproperty:: Mesh.reference_image_path
.. autoproperty:: Mesh.target_image_path
.. autoproperty:: Mesh.solved
.. autoproperty:: Mesh.local_mask_sizes
.. autoproperty:: Mesh.displacements
.. autoproperty:: Mesh.displacement_gradients
.. autoproperty:: Mesh.displacement_second_gradients
.. autoproperty:: Mesh.c_zncc
.. autoproperty:: Mesh.iterations
.. autoproperty:: Mesh.update_norms
.. autoproperty:: Mesh.seed_subset_index
.. autoproperty:: Mesh.element_areas

Plots
-----

.. automethod:: Mesh.inspect
.. automethod:: Mesh.convergence
.. automethod:: Mesh.contour
