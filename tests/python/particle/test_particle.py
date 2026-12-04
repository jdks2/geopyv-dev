"""
Phase 3 validation tests for geopyv_dev.particle.

Each test asserts the same hard-coded golden values as the Phase 1 fixture
(geopyv/tests/particle/fixtures.py), but imports from `geopyv_dev` instead
of replicating method bodies.

Tolerance tiers (per plan):
  Tier A  atol=1e-12  pure matrix algebra
  Tier B  rtol=1e-8   floating-point arithmetic chains
"""

import numpy as np
import pytest

from geopyv_dev import Particle
from geopyv_dev._geopyv_dev import _internal

barycentric_coordinates = _internal.barycentric_coordinates
shape_functions = _internal.shape_functions
warp_increment = _internal.warp_increment
locate_element = _internal.locate_element
element_centroid_positions = _internal.element_centroid_positions
accumulated_strains = _internal.accumulated_strains
volumetric_strains = _internal.volumetric_strains

# ---------------------------------------------------------------------------
# Shared test data — mirrors fixtures.py
# ---------------------------------------------------------------------------

TRI_NODES = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

NODES_O1 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
ELEMS_O1 = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)

NODES_O2 = np.array([
    [0.0, 0.0],  # 0
    [1.0, 0.0],  # 1
    [0.0, 1.0],  # 2
    [1.0, 1.0],  # 3
    [0.5, 0.0],  # 4 mid(0,1)
    [0.5, 0.5],  # 5 mid(1,2)
    [0.0, 0.5],  # 6 mid(0,2)
    [1.0, 0.5],  # 7 mid(1,3)
    [0.5, 1.0],  # 8 mid(2,3)
])
ELEMS_O2 = np.array([
    [0, 1, 2, 4, 5, 6],
    [1, 3, 2, 7, 8, 5],
], dtype=np.int64)

CENTROIDS_O1 = np.array([
    np.mean(NODES_O1[[0, 1, 2]], axis=0),
    np.mean(NODES_O1[[1, 3, 2]], axis=0),
])


# ===========================================================================
# Tests: barycentric_coordinates
# Tolerance: Tier A (atol=1e-12)
# ===========================================================================

def test_local_coordinates_centroid():
    z, e, t, _ = barycentric_coordinates([1/3, 1/3], TRI_NODES)
    np.testing.assert_allclose([z, e, t], [1/3, 1/3, 1/3], atol=1e-12)


def test_local_coordinates_vertex0():
    z, e, t, _ = barycentric_coordinates([0.0, 0.0], TRI_NODES)
    np.testing.assert_allclose([z, e, t], [1.0, 0.0, 0.0], atol=1e-12)


def test_local_coordinates_vertex1():
    z, e, t, _ = barycentric_coordinates([1.0, 0.0], TRI_NODES)
    np.testing.assert_allclose([z, e, t], [0.0, 1.0, 0.0], atol=1e-12)


def test_local_coordinates_vertex2():
    z, e, t, _ = barycentric_coordinates([0.0, 1.0], TRI_NODES)
    np.testing.assert_allclose([z, e, t], [0.0, 0.0, 1.0], atol=1e-12)


def test_local_coordinates_partition_of_unity():
    z, e, t, _ = barycentric_coordinates([0.3, 0.25], TRI_NODES)
    np.testing.assert_allclose(z + e + t, 1.0, atol=1e-12)


def test_local_coordinates_interior_point():
    z, e, t, _ = barycentric_coordinates([0.25, 0.25], TRI_NODES)
    np.testing.assert_allclose([z, e, t], [0.5, 0.25, 0.25], atol=1e-12)


def test_local_coordinates_reconstruction():
    coord = np.array([0.2, 0.3])
    z, e, t, _ = barycentric_coordinates(coord, TRI_NODES)
    recovered = np.array([z, e, t]) @ TRI_NODES
    np.testing.assert_allclose(recovered, coord, atol=1e-12)


# ===========================================================================
# Tests: shape_functions
# Tolerance: Tier A (atol=1e-12)
# ===========================================================================

def test_shape_function_order1_centroid_N():
    N, dN, d2N = shape_functions(1, 1/3, 1/3, 1/3)
    np.testing.assert_allclose(N, [1/3, 1/3, 1/3], atol=1e-12)


def test_shape_function_order1_dN():
    _, dN, _ = shape_functions(1, 0.5, 0.25, 0.25)
    expected = np.array([[1, 0, -1], [0, 1, -1]])
    np.testing.assert_array_equal(dN, expected)


def test_shape_function_order1_d2N_is_None():
    _, _, d2N = shape_functions(1, 1/3, 1/3, 1/3)
    assert d2N is None


def test_shape_function_order1_vertex():
    N, _, _ = shape_functions(1, 1.0, 0.0, 0.0)
    np.testing.assert_allclose(N, [1.0, 0.0, 0.0], atol=1e-12)


def test_shape_function_order2_centroid_N():
    N, _, _ = shape_functions(2, 1/3, 1/3, 1/3)
    expected = np.array([-1/9, -1/9, -1/9, 4/9, 4/9, 4/9])
    np.testing.assert_allclose(N, expected, atol=1e-12)


def test_shape_function_order2_partition_of_unity():
    N, _, _ = shape_functions(2, 0.4, 0.35, 0.25)
    np.testing.assert_allclose(np.sum(N), 1.0, atol=1e-12)


def test_shape_function_order2_vertex():
    N, _, _ = shape_functions(2, 1.0, 0.0, 0.0)
    np.testing.assert_allclose(N, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_shape_function_order2_midpoint_node3():
    N, _, _ = shape_functions(2, 0.5, 0.5, 0.0)
    np.testing.assert_allclose(N, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], atol=1e-12)


def test_shape_function_order2_d2N():
    _, _, d2N = shape_functions(2, 0.3, 0.4, 0.3)
    expected = np.array([
        [4, 0, 4, 0,  0, -8],
        [0, 0, 4, 4, -4, -4],
        [0, 4, 4, 0, -8,  0],
    ])
    np.testing.assert_array_equal(d2N, expected)


# ===========================================================================
# Tests: warp_increment
# Tolerance: Tier A (atol=1e-12)
# ===========================================================================

def test_warp_increment_pure_translation_order1():
    u, v = 3.5, -2.1
    disps = np.tile([u, v], (3, 1))
    w = warp_increment([1/3, 1/3], TRI_NODES, disps, 1)
    np.testing.assert_allclose(w[:2], [u, v], atol=1e-12)
    np.testing.assert_allclose(w[2:], 0.0, atol=1e-12)


def test_warp_increment_pure_x_stretch_order1():
    disps = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    w = warp_increment([1/3, 1/3], TRI_NODES, disps, 1)
    np.testing.assert_allclose(w[0], 1/3, atol=1e-12)
    np.testing.assert_allclose(w[1], 0.0, atol=1e-12)
    np.testing.assert_allclose(w[2], 1.0, atol=1e-12)   # du/dx
    np.testing.assert_allclose(w[3:6], 0.0, atol=1e-12)


def test_warp_increment_pure_y_stretch_order1():
    disps = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    w = warp_increment([1/3, 1/3], TRI_NODES, disps, 1)
    np.testing.assert_allclose(w[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(w[1], 1/3, atol=1e-12)
    np.testing.assert_allclose(w[2:5], 0.0, atol=1e-12)
    np.testing.assert_allclose(w[5], 1.0, atol=1e-12)   # dv/dy


def test_warp_increment_simple_shear_order1():
    # u = 0.3 y, v = 0.1 x: p order [u, v, du/dx, dv/dx, du/dy, dv/dy]
    disps = np.stack([0.3 * TRI_NODES[:, 1], 0.1 * TRI_NODES[:, 0]], axis=1)
    w = warp_increment([1/3, 1/3], TRI_NODES, disps, 1)
    np.testing.assert_allclose(w[2:6], [0.0, 0.1, 0.3, 0.0], atol=1e-12)


def test_warp_increment_pure_translation_order2():
    u, v = 1.5, 2.5
    disps = np.tile([u, v], (6, 1))
    nodes6 = NODES_O2[:6]
    w = warp_increment([1/3, 1/3], nodes6, disps, 2)
    np.testing.assert_allclose(w[:2], [u, v], atol=1e-11)
    np.testing.assert_allclose(w[2:], 0.0, atol=1e-11)


# ===========================================================================
# Tests: element_centroid_positions + locate_element
# ===========================================================================

def test_compute_centroids_shape():
    c = element_centroid_positions(NODES_O1, ELEMS_O1)
    assert c.shape == (2, 2)


def test_compute_centroids_values():
    c = element_centroid_positions(NODES_O1, ELEMS_O1)
    np.testing.assert_allclose(c[0], np.mean(NODES_O1[[0, 1, 2]], axis=0), atol=1e-12)
    np.testing.assert_allclose(c[1], np.mean(NODES_O1[[1, 3, 2]], axis=0), atol=1e-12)


def test_element_locator_centroid_elem0():
    c = element_centroid_positions(NODES_O1, ELEMS_O1)
    idx = locate_element(list(c[0]), NODES_O1, ELEMS_O1, c)
    assert idx == 0


def test_element_locator_centroid_elem1():
    c = element_centroid_positions(NODES_O1, ELEMS_O1)
    idx = locate_element(list(c[1]), NODES_O1, ELEMS_O1, c)
    assert idx == 1


def test_element_locator_interior_point_elem0():
    c = element_centroid_positions(NODES_O1, ELEMS_O1)
    idx = locate_element([0.2, 0.2], NODES_O1, ELEMS_O1, c)
    assert idx == 0


def test_element_locator_interior_point_elem1():
    c = element_centroid_positions(NODES_O1, ELEMS_O1)
    idx = locate_element([0.8, 0.8], NODES_O1, ELEMS_O1, c)
    assert idx == 1


def test_element_locator_exterior_fallback():
    c = element_centroid_positions(NODES_O1, ELEMS_O1)
    idx = locate_element([2.0, 2.0], NODES_O1, ELEMS_O1, c)
    assert idx == 1  # element 1 centroid (2/3, 2/3) is nearer


def test_element_locator_returns_int():
    c = element_centroid_positions(NODES_O1, ELEMS_O1)
    idx = locate_element(list(c[0]), NODES_O1, ELEMS_O1, c)
    assert isinstance(idx, int)


# ===========================================================================
# Tests: accumulated_strains
# Tolerance: Tier A (atol=1e-12) zero cases; Tier B (rtol=1e-8) otherwise
# ===========================================================================

def test_strain_def_all_zeros():
    warps = np.zeros((3, 6))
    strains, incs = accumulated_strains(warps)
    np.testing.assert_allclose(strains, 0.0, atol=1e-12)
    np.testing.assert_allclose(incs, 0.0, atol=1e-12)


def test_strain_def_eps_xx():
    warps = np.zeros((3, 6))
    warps[:, 2] = [0.0, 0.1, 0.2]
    strains, _ = accumulated_strains(warps, factor=0.0)
    np.testing.assert_allclose(strains[:, 0], [0.0, -0.1, -0.2], rtol=1e-8)


def test_strain_def_eps_yy():
    warps = np.zeros((3, 6))
    warps[:, 5] = [0.0, 0.05, 0.10]
    strains, _ = accumulated_strains(warps, factor=0.0)
    np.testing.assert_allclose(strains[:, 1], [0.0, -0.05, -0.10], rtol=1e-8)


def test_strain_def_shear():
    warps = np.zeros((3, 6))
    warps[:, 3] = [0.0, 0.02, 0.04]
    warps[:, 4] = [0.0, 0.04, 0.08]
    strains, _ = accumulated_strains(warps)
    expected = -(warps[:, 3] + warps[:, 4]) / 2
    np.testing.assert_allclose(strains[:, 5], expected, rtol=1e-8)


def test_strain_def_increment_shape():
    warps = np.zeros((4, 6))
    strains, incs = accumulated_strains(warps)
    assert strains.shape == (4, 6)
    assert incs.shape == (3, 6)


def test_strain_def_factor_zero_no_correction():
    warps = np.zeros((3, 6))
    warps[:, 2] = [0.0, 0.1, 0.2]
    warps[:, 5] = [0.0, 0.05, 0.1]
    _, incs = accumulated_strains(warps, factor=0.0)
    np.testing.assert_allclose(incs[:, 0], [-0.1, -0.1], rtol=1e-8)
    np.testing.assert_allclose(incs[:, 1], [-0.05, -0.05], rtol=1e-8)


def test_strain_def_factor_one_removes_mean():
    warps = np.zeros((3, 6))
    warps[:, 2] = [0.0, 0.1, 0.2]
    warps[:, 5] = [0.0, 0.05, 0.1]
    _, incs = accumulated_strains(warps, factor=1.0)
    np.testing.assert_allclose(incs[:, 0], [-0.025, -0.025], rtol=1e-8)
    np.testing.assert_allclose(incs[:, 1], [ 0.025,  0.025], rtol=1e-8)


def test_strain_def_cumsum_eps_xx_factor_zero():
    warps = np.zeros((4, 6))
    warps[:, 2] = [0.0, 0.05, 0.12, 0.20]
    strains, incs = accumulated_strains(warps, factor=0.0)
    np.testing.assert_allclose(strains[1:, 0], np.cumsum(incs[:, 0]), rtol=1e-8)


# ===========================================================================
# Tests: volumetric_strains
# ===========================================================================

def test_vol_strains_all_same():
    vols = np.array([1.0, 1.0, 1.0])
    vs = volumetric_strains(vols)
    np.testing.assert_allclose(vs, [0.0, 0.0, 0.0], atol=1e-12)


def test_vol_strains_doubles():
    vols = np.array([1.0, 2.0, 3.0])
    vs = volumetric_strains(vols)
    # (v - v0) / v0
    np.testing.assert_allclose(vs, [0.0, 1.0, 2.0], atol=1e-12)


# ===========================================================================
# Tests: Particle class
#
# NOTE: The class-level tests below use an older phantom API
# (Particle(coord, warp, vol, inc_no) with raw-array solve arguments)
# that was planned but never implemented in the Rust binding.
# Particle now requires a SequenceSolution or MeshSolution source and
# can only be fully exercised with DIC image files.
# These tests are skipped until they can be rewritten against the current API.
# ===========================================================================

@pytest.mark.skip(reason="Phantom API: Particle requires SequenceSolution/MeshSolution source")
def test_particle_new_defaults():
    p = Particle([10.0, 20.0], [0.0]*6, 1e9, 3)
    assert p.mesh_order == 1
    assert p.track is True
    assert not p.solved
    assert p.coordinates.shape == (3, 2)
    np.testing.assert_allclose(p.coordinates[0], [10.0, 20.0], atol=1e-12)


@pytest.mark.skip(reason="Phantom API")
def test_particle_new_invalid_volume():
    with pytest.raises(Exception):
        Particle([0.0, 0.0], [0.0]*6, -1.0, 3)


@pytest.mark.skip(reason="Phantom API")
def test_particle_repr():
    p = Particle([0.0, 0.0], [0.0]*6, 1.0, 2)
    r = repr(p)
    assert "Particle" in r


@pytest.mark.skip(reason="Phantom API")
def test_particle_solve_increment_pure_translation():
    nodes = NODES_O1
    elements = ELEMS_O1
    disps = np.tile([0.5, 0.1], (4, 1))
    p = Particle([1/3, 1/3], [0.0]*6, 1e9, 2)
    ok = p.solve_increment(0, nodes, elements, disps, 1)
    assert ok is True
    np.testing.assert_allclose(p.coordinates[1], [1/3 + 0.5, 1/3 + 0.1], atol=1e-10)
    np.testing.assert_allclose(p.incs[1, 2:], 0.0, atol=1e-10)


@pytest.mark.skip(reason="Phantom API")
def test_particle_solve_increment_eulerian():
    nodes = NODES_O1
    elements = ELEMS_O1
    disps = np.tile([0.5, 0.1], (4, 1))
    p = Particle([1/3, 1/3], [0.0]*6, 1e9, 2, track=False)
    p.solve_increment(0, nodes, elements, disps, 1)
    np.testing.assert_allclose(p.coordinates[1], [1/3, 1/3], atol=1e-10)


@pytest.mark.skip(reason="Phantom API")
def test_particle_warp_accumulation():
    nodes = NODES_O1
    elements = ELEMS_O1
    disps = np.tile([0.3, 0.0], (4, 1))
    p = Particle([1/3, 1/3], [0.0]*6, 1e9, 3)
    p.solve_increment(0, nodes, elements, disps, 1, ref_update=False)
    p.solve_increment(1, nodes, elements, disps, 1, ref_update=False)
    np.testing.assert_allclose(p.warps[2, 0], p.warps[1, 0], rtol=1e-8)
    p2 = Particle([1/3, 1/3], [0.0]*6, 1e9, 3)
    p2.solve_increment(0, nodes, elements, disps, 1, ref_update=False)
    p2.solve_increment(1, nodes, elements, disps, 1, ref_update=True)
    np.testing.assert_allclose(p2.warps[2, 0], p2.warps[1, 0] * 2.0, rtol=1e-8)


@pytest.mark.skip(reason="Phantom API: solve() no longer accepts raw mesh arrays")
def test_particle_solve_full_sequence():
    nodes = NODES_O1
    elements = ELEMS_O1
    disps = np.tile([0.1, 0.0], (4, 1))
    p = Particle([1/3, 1/3], [0.0]*6, 1e6, 3)
    p.solve()
    assert p.solved is True
    assert p.coordinates.shape == (3, 2)
    assert p.strains.shape == (3, 6)
    assert p.strain_incs.shape == (2, 6)


@pytest.mark.skip(reason="Phantom API")
def test_particle_solve_wrong_mesh_count():
    nodes = NODES_O1
    elements = ELEMS_O1
    disps = np.tile([0.1, 0.0], (4, 1))
    p = Particle([1/3, 1/3], [0.0]*6, 1e6, 3)
    with pytest.raises(Exception):
        p.solve([nodes], [elements], [disps], [1])


@pytest.mark.skip(reason="Phantom API")
def test_particle_solution_fields():
    nodes = NODES_O1
    elements = ELEMS_O1
    disps = np.tile([0.05, 0.02], (4, 1))
    p = Particle([1/3, 1/3], [0.0]*6, 1e6, 3)
    p.solve()
    assert p.coordinates.shape == (3, 2)
    assert p.warps.shape == (3, 6)
    assert p.incs.shape == (3, 6)
    assert p.volumes.shape == (3,)
    assert p.strains.shape == (3, 6)
    assert p.strain_incs.shape == (2, 6)
    assert p.vol_strains.shape == (3,)
    assert isinstance(p.reference_update_register, list)


@pytest.mark.skip(reason="Phantom API")
def test_particle_solution_repr():
    nodes = NODES_O1
    elements = ELEMS_O1
    disps = np.zeros((4, 2))
    p = Particle([1/3, 1/3], [0.0]*6, 1.0, 2)
    p.solve()
    assert "Particle" in repr(p)


# ===========================================================================
# Tests: strain_method="element_subsets"
# ===========================================================================

@pytest.fixture(scope="module")
def solved_mesh(tmp_path_factory):
    import glob, os
    import geopyv_dev as gp
    d = str(tmp_path_factory.mktemp("element_warps"))
    sp = gp.Speckle(d, "e", 2, material=gp.speckle.material.Synthetic(2.5, 1000),
                    deformation=gp.speckle.deformation.Uniform((1.2, -0.4), [[0.02, -0.015], [0.01, 0.03]],
                                                               origin=(150.0, 150.0)),
                    image_size=(301, 301))
    sp.solve(seed=5)
    f0, f1 = sorted(glob.glob(os.path.join(d, "*.png")))
    boundary = np.array([[60.0, 60.0], [240.0, 60.0], [240.0, 240.0], [60.0, 240.0]])
    mesh = gp.Mesh(boundary=gp.PathRegion(boundary, region_mask_subsets=False), target_number_subsets=60,
                   reference_image=gp.Image(path=f0), target_image=gp.Image(path=f1))
    mesh.solve(local_mask=gp.Mask(mask_type="local", shape="circle", size=20), seed_position=[200.0, 200.0])
    return mesh


def test_element_subsets_at_a_subset_centre_is_that_subset(solved_mesh):
    """At a subset centre the element weights are 1 on that subset, so
    element_subsets returns its own displacement and gradient."""
    import geopyv_dev as gp
    nodes = np.asarray(solved_mesh.positions)
    u, g = np.asarray(solved_mesh.displacements), np.asarray(solved_mesh.displacement_gradients)
    i = int(np.argmin(np.hypot(*(nodes - 150.0).T)))
    part = gp.Particle(solved_mesh, [float(nodes[i, 0]), float(nodes[i, 1])])
    part.solve(strain_method="element_subsets")
    np.testing.assert_allclose(np.asarray(part.displacements)[1], u[i], atol=1e-9)
    np.testing.assert_allclose(np.asarray(part.deformation_gradients)[1], np.eye(2) + g[i], atol=1e-9)


def test_strain_method_unknown_name_raises(solved_mesh):
    import geopyv_dev as gp
    nodes = np.asarray(solved_mesh.positions)
    part = gp.Particle(solved_mesh, [float(nodes[0, 0]), float(nodes[0, 1])])
    with pytest.raises(ValueError, match="element_subsets"):
        part.solve(strain_method="nope")
    for removed in ("element_warps", "meshless"):
        with pytest.raises(ValueError):
            part.solve(strain_method=removed)
