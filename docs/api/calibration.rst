Calibration
===========

Camera calibration from ChArUco board photographs, and the camera model that converts results to object units; see :doc:`../tutorials/08_calibration`.

Calibration
-----------

.. currentmodule:: geopyv_dev

Construct
~~~~~~~~~

.. autoclass:: Calibration
   :no-members:

.. autoproperty:: Calibration.image_dir
.. autoproperty:: Calibration.prefix
.. autoproperty:: Calibration.extension
.. autoproperty:: Calibration.board_columns
.. autoproperty:: Calibration.board_rows
.. autoproperty:: Calibration.square_length
.. autoproperty:: Calibration.marker_length
.. autoproperty:: Calibration.units
.. autoproperty:: Calibration.aruco_dictionary

Solve
~~~~~

.. automethod:: Calibration.solve
.. autoproperty:: Calibration.object_plane_image_index
.. autoproperty:: Calibration.binarisation_threshold
.. autoproperty:: Calibration.min_corners

Results
~~~~~~~

.. automethod:: Calibration.save
.. autoproperty:: Calibration.solved
.. autoproperty:: Calibration.camera_model
.. autoproperty:: Calibration.accepted_images
.. autoproperty:: Calibration.image_size

Plots
~~~~~

.. automethod:: Calibration.inspect
.. automethod:: Calibration.coverage
.. automethod:: Calibration.contour
.. automethod:: Calibration.board

CameraModel
-----------

.. currentmodule:: geopyv_dev

Construct
~~~~~~~~~

.. autoclass:: CameraModel
   :no-members:

.. autoproperty:: CameraModel.units
.. autoproperty:: CameraModel.intrinsic_matrix
.. autoproperty:: CameraModel.distortion_coefficients
.. autoproperty:: CameraModel.surface

Results
~~~~~~~

.. automethod:: CameraModel.image_to_object
.. automethod:: CameraModel.object_to_image
.. automethod:: CameraModel.save

Plane
-----

.. currentmodule:: geopyv_dev.calibration

Construct
~~~~~~~~~

.. autoclass:: Plane
   :no-members:

.. autoproperty:: Plane.extrinsic_matrix

Results
~~~~~~~

.. automethod:: Plane.adjusted
