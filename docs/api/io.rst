Saving and loading
==================

Every object saves itself with ``obj.save(path)`` to a ``.pyv`` file (the
GUI's format too); ``load`` reads any ``.pyv`` file back as the object that was
saved. Version 0.3.0 reads only files written by 0.3.0 (see :doc:`../migration`).

.. autofunction:: geopyv_dev.load

GUI
---

.. autofunction:: geopyv_dev.run_gui

``run_gui`` is what the ``geopyv-gui`` command runs; see :doc:`../gui`.
