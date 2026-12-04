

from ._geopyv_dev import *
import geopyv_dev._geopyv_dev as _core

from .calibration import Calibration
from . import calibration
from . import speckle

from .plots import (
    inspect_subset,
    inspect_mesh,
    inspect_sequence,
    inspect_particle,
    inspect_field,
    inspect_calibration,
    coverage_calibration,
    contour_calibration,
    board_calibration,
    convergence_subset,
    convergence_mesh,
    convergence_sequence,
    contour_mesh,
    contour_sequence,
    contour_field,
    history_particle,
    history_field,
    trace_particle,
    trace_field,
    error_validation,
    contour_validation,
)
from ._objects import _Object, _result, _method, _plot, _wrap

if not hasattr(_core, "run_gui"):
    # extension built without the GUI (e.g. the docs build): keep the name
    def run_gui():
        """Open the geopyv desktop GUI and block until its window is closed.

        Releases the GIL while the window is open. Must be called from the main
        thread, at most once per process. Normally launched via the
        ``geopyv-gui`` command rather than called directly.
        """
        raise RuntimeError("this build of geopyv_dev was made without the GUI")


# ---------------------------------------------------------------------------
# Auto-wrap helpers
# ---------------------------------------------------------------------------


def _report_time_source(inner):
    """Say once, at construction, when times were read from file names, so a
    wrong match is visible."""
    source = inner.time_source
    if source.startswith("filename"):
        print(f"geopyv: image times read from the file names ({source[len('filename ('):-1]})")


# ---------------------------------------------------------------------------
# IO — every object saves itself (obj.save(path)); gp.load reads any of them
# ---------------------------------------------------------------------------

def load(path):
    """Load a .pyv file and return an auto-wrapped solution object."""
    return _wrap(_core.load(path))


# ---------------------------------------------------------------------------
# Solve-wrapping classes — shadow the PyO3 originals
# ---------------------------------------------------------------------------

class Subset(_Object):
    """A subset: the pixels of a local mask around a position in the
    reference image, found in the target image by :meth:`solve`."""

    _core_types = (_core.Subset,)

    def __init__(self, position, local_mask, reference_image, target_image, *, subset_order=1,
                 global_mask=None, time=None, soil_properties=None):
        self._inner = _core.Subset(position, local_mask, reference_image, target_image,
                                   subset_order=subset_order, global_mask=global_mask,
                                   time=time, soil_properties=soil_properties)
        if time is None:
            _report_time_source(self._inner)

    solve = _method()
    save = _method()

    position = _result()
    local_mask = _result()
    global_mask = _result()
    reference_image = _result()
    target_image = _result()
    reference_image_path = _result()
    target_image_path = _result()
    subset_order = _result()
    time = _result()
    time_source = _result()
    soil_properties = _result()
    pixel_count = _result()
    pixel_intensity_std = _result()

    solved = _result()
    initial_displacement = _result()
    initial_displacement_gradient = _result()
    solver = _result()
    max_update_norm = _result()
    max_iterations = _result()
    min_c_zncc = _result()
    subset_adaptivity = _result()
    rigid_grains = _result()

    displacement = _result()
    displacement_gradient = _result()
    displacement_second_gradient = _result()
    c_zncc = _result()
    c_znssd = _result()
    converged = _result()
    iterations = _result()
    update_norm = _result()
    history = _result()

    # used by the plots
    _f_coords = _result()
    _f = _result()
    _sssig = _result()
    _f_m = _result()
    _delta_f = _result()
    _grad_f = _result()
    _eta_u = _result()
    _eta_v = _result()
    _seams = _result()
    _residual_map = _method()

    inspect = _plot(inspect_subset)

    convergence = _plot(convergence_subset)


class Mesh(_Object):
    """Subsets over a region, solved outward from a seed (reliability-guided).
    ``solve()`` mutates in place and returns ``None``."""

    _core_types = (_core.Mesh,)

    def __init__(self, boundary, target_number_subsets, reference_image, target_image, *,
                 element_size=(1.0, 1000.0), exclusions=None, mesh_order=1,
                 time=None, still_pair=None, soil_properties=None):
        self._inner = _core.Mesh(
            boundary, target_number_subsets, reference_image, target_image,
            element_size=element_size, exclusions=exclusions,
            mesh_order=mesh_order, time=time, still_pair=getattr(still_pair, "_inner", still_pair),
            soil_properties=soil_properties,
        )
        if time is None:
            _report_time_source(self._inner)

    solve = _method()
    save = _method()

    positions = _result()
    elements = _result()
    boundary_indices = _result()
    exclusion_indices = _result()
    mesh_order = _result()
    element_size = _result()
    target_number_subsets = _result()
    time = _result()
    time_source = _result()
    soil_properties = _result()
    reference_image = _result()
    target_image = _result()
    reference_image_path = _result()
    target_image_path = _result()
    solved = _result()

    local_mask = _result()
    local_mask_sizes = _result()
    seed_position = _result()
    seed_displacement = _result()
    seed_displacement_gradient = _result()
    seed_min_c_zncc = _result()
    subset_order = _result()
    solver = _result()
    max_update_norm = _result()
    max_iterations = _result()
    min_c_zncc = _result()
    subset_adaptivity = _result()
    rigid_grains = _result()
    max_threads = _result()

    displacements = _result()
    displacement_gradients = _result()
    displacement_second_gradients = _result()
    c_zncc = _result()
    iterations = _result()
    update_norms = _result()
    seed_subset_index = _result()
    element_areas = _result()

    # used by the plots and trials
    _seams = _result()
    _tracks = _result()
    _warps = _result()
    _element_warps = _result()
    _centroid_correction = _method()

    inspect = _plot(inspect_mesh)

    convergence = _plot(convergence_mesh)

    contour = _plot(contour_mesh)


class Sequence(_Object):
    """A sequence of images solved pair by pair. ``solve()`` mutates in place
    and returns ``None``; each pair's Mesh is ``mesh_at(i)``."""

    _core_types = (_core.Sequence,)

    def __init__(self, image_dir, boundary, target_number_subsets, *, element_size=(1.0, 1000.0),
                 exclusions=None, mesh_order=1, time=None, soil_properties=None, image_kwargs=None):
        self._inner = _core.Sequence(
            image_dir, boundary, target_number_subsets,
            element_size=element_size, exclusions=exclusions, mesh_order=mesh_order, time=time,
            soil_properties=soil_properties, image_kwargs=image_kwargs,
        )
        if time is None:
            _report_time_source(self._inner)

    solve = _method()
    save = _method()
    mesh_at = _method()

    image_paths = _result()
    n_images = _result()
    n_pairs = _result()
    element_size = _result()
    target_number_subsets = _result()
    mesh_order = _result()
    image_kwargs = _result()
    time = _result()
    time_source = _result()
    soil_properties = _result()
    solved = _result()

    reference_updating = _result()
    camera_noise = _result()
    warm_start = _result()
    reference_update_subset_regeneration = _result()
    accept_low_correlation = _result()
    mesh_dir = _result()

    all_converged = _result()
    unsolvable = _result()
    low_correlation_pairs = _result()
    reference_image_indices = _result()
    boundary_positions = _result()
    exclusion_positions = _result()

    # used by the plots and trials
    _increment_displacements = _method()
    _solve_stats = _result()

    inspect = _plot(inspect_sequence)

    convergence = _plot(convergence_sequence)

    contour = _plot(contour_sequence)


class Field(_Object):
    """Particles spread over a solved Sequence (or Mesh), each followed through
    every image. ``solve()`` mutates in place and returns ``None``."""

    _core_types = (_core.Field,)

    def __init__(self, sequence, *, description="lagrangian", depth=1.0, initial_positions=None,
                 volumes=None):
        self._inner = _core.Field(getattr(sequence, "_inner", sequence), description=description,
                                  depth=depth, initial_positions=initial_positions, volumes=volumes)

    solve = _method()
    save = _method()
    particle_at = _method()
    strain = _method()

    initial_positions = _result()
    volumes = _result()
    n_particles = _result()
    n_images = _result()
    description = _result()
    depth = _result()
    solved = _result()
    strain_method = _result()
    calibration = _result()
    time = _result()
    reference_image_indices = _result()
    vol_totals = _result()
    displacements = _result()
    boundary_positions = _result()
    exclusion_positions = _result()

    # used by the plots
    _contour_values = _method()
    _contour_positions = _method()
    _contour_triangles = _method()
    _positions = _method()
    _step_values = _method()
    _first_image_path = _result()

    inspect = _plot(inspect_field)

    contour = _plot(contour_field)

    history = _plot(history_field)

    trace = _plot(trace_field)


class Particle(_Object):
    """A particle followed through a solved Sequence or Mesh. ``solve()``
    mutates in place and returns ``None``."""

    _core_types = (_core.Particle,)

    def __init__(self, source, initial_position, *, initial_displacement_gradient=None,
                 description="lagrangian"):
        self._inner = _core.Particle(getattr(source, "_inner", source), initial_position,
                                     initial_displacement_gradient=initial_displacement_gradient,
                                     description=description)

    solve = _method()
    save = _method()
    strain = _method()

    initial_position = _result()
    initial_displacement_gradient = _result()
    description = _result()
    mesh_order = _result()
    n_images = _result()
    solved = _result()
    strain_method = _result()
    calibration = _result()
    time = _result()
    reference_image_indices = _result()
    displacements = _result()
    deformation_gradients = _result()

    # used by the plots
    _coordinates = _method()
    _history_values = _method()
    _step_values = _method()
    _first_image_path = _result()

    inspect = _plot(inspect_particle)

    history = _plot(history_particle)

    trace = _plot(trace_particle)


class Validation(_Object):
    """Validation of a solved Field against the displacement its Speckle
    applied.

    Parameters
    ----------
    speckle : Speckle
        The Speckle whose images the field was solved on.
    field : Field
        A solved, uncalibrated Field with one image per Speckle image.
    label : str, optional
        Legend label of this validation's series in the plots.

    Each measured particle is compared with a true twin: the Speckle's exact
    displacement over the same image pairs (same reference images), passed
    through the same strain code, so a difference is DIC error alone.
    """

    _core_types = (_core.Validation,)

    def __init__(self, speckle, field, label=None):
        self._inner = _core.Validation(getattr(speckle, "_inner", speckle), getattr(field, "_inner", field), label)

    solve = _method()

    label = _result()
    solved = _result()
    n_images = _result()
    n_particles = _result()
    basis = _result()
    exclude_worst = _result()
    true_displacements = _result()
    measured_displacements = _result()
    true_displacement_gradients = _result()
    measured_displacement_gradients = _result()
    positions = _result()

    # used by the plots
    _nominal = _method()
    _error = _method()
    _errors = _method()
    _contour_triangles = _method()
    _first_image_path = _result()

    error = _plot(error_validation)

    contour = _plot(contour_validation)

# The public API (and what the stubs describe).
__all__ = [
    "Image",
    "Mask",
    "CircleRegion",
    "PathRegion",
    "Subset",
    "Mesh",
    "Sequence",
    "Particle",
    "Field",
    "Speckle",
    "Validation",
    "Calibration",
    "CameraModel",
    "load",
    "run_gui",
    "calibration",
    "speckle",
    "plots",
    "inspect_subset",
    "inspect_mesh",
    "inspect_sequence",
    "inspect_particle",
    "inspect_field",
    "inspect_calibration",
    "coverage_calibration",
    "contour_calibration",
    "board_calibration",
    "convergence_subset",
    "convergence_mesh",
    "convergence_sequence",
    "contour_mesh",
    "contour_sequence",
    "contour_field",
    "history_particle",
    "history_field",
    "trace_particle",
    "trace_field",
    "error_validation",
    "contour_validation",
]
