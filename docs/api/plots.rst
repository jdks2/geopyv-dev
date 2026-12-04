Plot functions
==============

The plot methods of each object (``mesh.contour(...)``, ``field.history(...)``,
...) call these functions with the object as the first argument. Every one takes
``ax=`` (draw into an existing Axes), ``show=``, ``block=`` and ``save=`` (a file
path), and returns ``(fig, ax)``.

.. currentmodule:: geopyv_dev

.. autosummary::
   :nosignatures:

   inspect_subset
   convergence_subset
   inspect_mesh
   convergence_mesh
   contour_mesh
   inspect_sequence
   convergence_sequence
   contour_sequence
   inspect_particle
   history_particle
   trace_particle
   inspect_field
   contour_field
   history_field
   trace_field
   error_validation
   contour_validation
   inspect_calibration
   coverage_calibration
   contour_calibration
   board_calibration

.. autofunction:: inspect_subset
.. autofunction:: convergence_subset
.. autofunction:: inspect_mesh
.. autofunction:: convergence_mesh
.. autofunction:: contour_mesh
.. autofunction:: inspect_sequence
.. autofunction:: convergence_sequence
.. autofunction:: contour_sequence
.. autofunction:: inspect_particle
.. autofunction:: history_particle
.. autofunction:: trace_particle
.. autofunction:: inspect_field
.. autofunction:: contour_field
.. autofunction:: history_field
.. autofunction:: trace_field
.. autofunction:: error_validation
.. autofunction:: contour_validation
.. autofunction:: inspect_calibration
.. autofunction:: coverage_calibration
.. autofunction:: contour_calibration
.. autofunction:: board_calibration
