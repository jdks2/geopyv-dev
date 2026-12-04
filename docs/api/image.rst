Image and Mask
==============

Loaded images and the masks that shape a subset; see :doc:`../tutorials/01_images_and_masks`.

Image
-----

.. currentmodule:: geopyv_dev

Construct
~~~~~~~~~

.. autoclass:: Image
   :no-members:

.. autoproperty:: Image.path
.. autoproperty:: Image.border
.. autoproperty:: Image.blur
.. autoproperty:: Image.pixel_intensities

Mask
----

.. currentmodule:: geopyv_dev

Construct
~~~~~~~~~

.. autoclass:: Mask
   :no-members:

.. autoproperty:: Mask.mask_type
.. autoproperty:: Mask.size
.. autoproperty:: Mask.shape

Results
~~~~~~~

.. automethod:: Mask.mask
.. autoproperty:: Mask.n_px
.. autoproperty:: Mask.coords
.. autoproperty:: Mask.binary
.. autoproperty:: Mask.dimension
.. autoproperty:: Mask.subset_mask
.. autoproperty:: Mask.m_n_px
