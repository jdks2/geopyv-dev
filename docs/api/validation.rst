Validation
==========

A solved field compared with the deformation its Speckle applied; see :doc:`../tutorials/07_validation`.

.. currentmodule:: geopyv_dev

Construct
---------

.. autoclass:: Validation
   :no-members:

.. autoproperty:: Validation.label

Solve
-----

.. automethod:: Validation.solve
.. autoproperty:: Validation.basis
.. autoproperty:: Validation.exclude_worst

Results
-------

.. autoproperty:: Validation.solved
.. autoproperty:: Validation.n_images
.. autoproperty:: Validation.n_particles
.. autoproperty:: Validation.true_displacements
.. autoproperty:: Validation.measured_displacements
.. autoproperty:: Validation.true_displacement_gradients
.. autoproperty:: Validation.measured_displacement_gradients
.. autoproperty:: Validation.positions

Plots
-----

.. automethod:: Validation.error
.. automethod:: Validation.contour
