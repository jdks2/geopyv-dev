Regions
=======

The boundary of a mesh and the exclusions from it, and how they follow the specimen through a sequence; see :doc:`../tutorials/01_images_and_masks`.

PathRegion
----------

.. currentmodule:: geopyv_dev

Construct
~~~~~~~~~

.. autoclass:: PathRegion
   :no-members:

.. autoproperty:: PathRegion.positions
.. autoproperty:: PathRegion.region_mask_subsets
.. autoproperty:: PathRegion.tracking_local_mask
.. autoproperty:: PathRegion.tracking
.. autoproperty:: PathRegion.centre

CircleRegion
------------

.. currentmodule:: geopyv_dev

Construct
~~~~~~~~~

.. autoclass:: CircleRegion
   :no-members:

.. autoproperty:: CircleRegion.region_mask_subsets
.. autoproperty:: CircleRegion.centre
.. autoproperty:: CircleRegion.tracking_local_mask
.. autoproperty:: CircleRegion.vertex_spacing
.. autoproperty:: CircleRegion.radius
.. autoproperty:: CircleRegion.tracking

Results
~~~~~~~

.. autoproperty:: CircleRegion.positions
