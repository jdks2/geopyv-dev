Field
=====

Particles over the whole region; see :doc:`../tutorials/06_field` and :doc:`quantities`.

.. currentmodule:: geopyv_dev

Construct
---------

.. autoclass:: Field
   :no-members:

.. autoproperty:: Field.initial_positions
.. autoproperty:: Field.volumes
.. autoproperty:: Field.description
.. autoproperty:: Field.depth

Solve
-----

.. automethod:: Field.solve
.. autoproperty:: Field.strain_method
.. autoproperty:: Field.calibration

Results
-------

.. automethod:: Field.save
.. automethod:: Field.particle_at
.. automethod:: Field.strain
.. autoproperty:: Field.n_particles
.. autoproperty:: Field.n_images
.. autoproperty:: Field.solved
.. autoproperty:: Field.time
.. autoproperty:: Field.reference_image_indices
.. autoproperty:: Field.vol_totals
.. autoproperty:: Field.displacements
.. autoproperty:: Field.boundary_positions
.. autoproperty:: Field.exclusion_positions

Plots
-----

.. automethod:: Field.inspect
.. automethod:: Field.contour
.. automethod:: Field.history
.. automethod:: Field.trace
