"""reference_update_subset_regeneration=False: the same subsets through every
reference update, each carrying its own history (MeshSolution._tracks)."""
import glob
import os

import numpy as np
import pytest

import geopyv_dev as gp

# u = 3 + 0.04 x' + 0.03 y' about the image centre, growing linearly over the images
BOUNDARY = np.array([[80.0, 80.0], [320.0, 80.0], [320.0, 320.0], [80.0, 320.0]])


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    d = tmp_path_factory.mktemp("tracked")
    sp = gp.Speckle(str(d), "s", 4, material=gp.speckle.material.Synthetic(2.5, 1800),
                    deformation=gp.speckle.deformation.Uniform((3.0, 0.0), [[0.04, 0.03], [0.0, 0.0]],
                                                               origin=(200.0, 200.0)),
                    image_size=(401, 401))
    sp.solve(seed=3)
    assert len(glob.glob(os.path.join(str(d), "*.png"))) == 4
    return str(d), sp


def solve(image_dir, regeneration):
    seq = gp.Sequence(image_dir, gp.PathRegion(BOUNDARY, region_mask_subsets=False), 120)
    seq.solve(local_mask=gp.Mask(mask_type="local", shape="circle", size=20), seed_position=[300.0, 300.0],
              reference_updating="every", reference_update_subset_regeneration=regeneration)
    return [seq.mesh_at(i) for i in range(seq.n_pairs)]


def test_tracked_subsets_keep_their_identity_and_history(images):
    image_dir, sp = images
    meshes = solve(image_dir, False)
    first = meshes[0]._tracks
    for k, m in enumerate(meshes):
        t = m._tracks
        assert t is not None
        # the same material points throughout (nothing leaves this region)
        np.testing.assert_array_equal(t["id"], first["id"])
        np.testing.assert_array_equal(t["origin"], first["origin"])
        # each subset sits where its own history put it
        np.testing.assert_allclose(t["position"], t["origin"] + t["reference_warp"][:, :2], atol=1e-9)
        # its history against the applied deformation of its material point
        o = np.ascontiguousarray(t["origin"])
        g = np.asarray(sp.displacement_gradient(k + 1, o))
        truth = np.column_stack([sp.displacement(k + 1, o), g[:, 0, 0], g[:, 1, 0], g[:, 0, 1], g[:, 1, 1]])
        assert np.abs(t["warp"][:, :2] - truth[:, :2]).max() < 0.15
        assert np.abs(t["warp"][:, 2:] - truth[:, 2:]).max() < 0.01
    # sequential updates move the subsets: the second reference is the first target
    np.testing.assert_allclose(meshes[1]._tracks["position"],
                               first["position"] + first["increment"][:, :2], atol=1e-9)


def test_uniform_topology_has_no_tracks(images):
    image_dir, _ = images
    assert all(m._tracks is None for m in solve(image_dir, True))


def test_tracked_topology_needs_mesh_order_1(images):
    image_dir, _ = images
    seq = gp.Sequence(image_dir, gp.PathRegion(BOUNDARY, region_mask_subsets=False), 120, mesh_order=2)
    with pytest.raises(Exception, match="mesh_order=1"):
        seq.solve(local_mask=gp.Mask(mask_type="local", shape="circle", size=20), seed_position=[300.0, 300.0],
                  reference_update_subset_regeneration=False)


def test_tracked_topology_is_for_sequences_only(images):
    image_dir, _ = images
    paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
    f, g = gp.Image(path=paths[0]), gp.Image(path=paths[1])
    mesh = gp.Mesh(boundary=gp.PathRegion(BOUNDARY, region_mask_subsets=False), target_number_subsets=120, reference_image=f, target_image=g)
    with pytest.raises(TypeError):
        mesh.solve(local_mask=gp.Mask(mask_type="local", shape="circle", size=20), seed_position=[300.0, 300.0],
                   reference_update_subset_regeneration=False)


def test_reused_mesh_keeps_the_hard_region_mask(images):
    """Within a reference period the sequence reuses the first pair's mesh for
    the next pair. With a hard boundary the reused mesh must still leave
    pixels outside the region out of its subsets: the second pair must solve
    as a freshly built Mesh over the same images does."""
    image_dir, _ = images
    region = lambda: gp.PathRegion(BOUNDARY, region_mask_subsets=True)
    mask = lambda: gp.Mask(mask_type="local", shape="circle", size=20)
    seq = gp.Sequence(image_dir, region(), 120)
    seq.solve(local_mask=mask(), seed_position=[300.0, 300.0], warm_start="spatial")
    reused = seq.mesh_at(1)
    paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
    fresh = gp.Mesh(region(), 120, gp.Image(path=paths[0]), gp.Image(path=paths[2]))
    fresh.solve(mask(), [300.0, 300.0], seed_displacement=reused.seed_displacement)
    np.testing.assert_allclose(np.asarray(reused.positions), np.asarray(fresh.positions), atol=1e-9)
    np.testing.assert_allclose(np.asarray(reused.displacements), np.asarray(fresh.displacements), atol=1e-6)
