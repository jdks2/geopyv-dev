Particle
========

One material point followed through a solved sequence; see :doc:`../tutorials/05_particle` and :doc:`quantities`.

.. currentmodule:: geopyv_dev

Construct
---------

.. autoclass:: Particle
   :no-members:

.. autoproperty:: Particle.initial_position
.. autoproperty:: Particle.initial_displacement_gradient
.. autoproperty:: Particle.description

Solve
-----

.. automethod:: Particle.solve
.. autoproperty:: Particle.strain_method
.. autoproperty:: Particle.calibration

Results
-------

.. automethod:: Particle.save
.. automethod:: Particle.strain
.. autoproperty:: Particle.mesh_order
.. autoproperty:: Particle.n_images
.. autoproperty:: Particle.solved
.. autoproperty:: Particle.time
.. autoproperty:: Particle.reference_image_indices
.. autoproperty:: Particle.displacements
.. autoproperty:: Particle.deformation_gradients

Plots
-----

.. automethod:: Particle.inspect
.. automethod:: Particle.history
.. automethod:: Particle.trace
