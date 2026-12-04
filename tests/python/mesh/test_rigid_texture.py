"""Rigid speckle texture (rigid_grains=True) on
Subset, Mesh and Sequence.

Synthetic images through gp.Speckle (round speckles that move rigidly with the
material under their centres) under a uniform simple shear. These are pipeline
tests plus one "it helps" check; accuracy against the true field is measured in
the sandbox trial (geopyv_dev_pub/sandbox_break_test/rigid_texture_trial/).
"""

import os

import numpy as np
import pytest

import geopyv_dev as gp
from geopyv_dev.speckle import deformation, material

_BOUNDARY = np.array([[90.0, 90.0], [210.0, 90.0], [210.0, 210.0], [90.0, 210.0]])
_SEED = [150.0, 150.0]
_SHEAR = 0.05


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    d = tmp_path_factory.mktemp("rigid_texture")
    sp = gp.Speckle(str(d), "frame", 3, material=material.Synthetic(5.0, 3000),
                    deformation=deformation.Uniform(displacement_gradient=[[0.0, _SHEAR], [0.0, 0.0]]),
                    image_size=(301, 301))
    sp.solve(seed=3)
    paths = sorted(str(p) for p in d.glob("frame_*.png"))
    assert len(paths) == 3
    return d, paths


def warp(s):
    """A solved subset's displacement and gradient, flattened."""
    return np.concatenate([np.ravel(s.displacement), np.ravel(s.displacement_gradient)])


def _mask(size=15):
    return gp.Mask(mask_type="local", shape="circle", size=size)


def _subset(paths, texture, order=1):
    s = gp.Subset([150.3, 150.6], _mask(), gp.Image(path=paths[0]), gp.Image(path=paths[-1]),
                  subset_order=order)
    s.solve(max_update_norm=1e-6, max_iterations=100, rigid_grains=texture == "rigid")
    return s


def test_subset_rigid_fits_better_and_records(frames, tmp_path):
    _, p = frames
    d, r = _subset(p, "deformable"), _subset(p, "rigid")
    assert d.rigid_grains is False and r.rigid_grains is True
    assert r.converged
    assert r.c_znssd < d.c_znssd
    path = str(tmp_path / "s.pyv")
    r.save(path)
    assert gp.load(path).rigid_grains is True


def test_subset_order0_records_deformable(frames):
    _, p = frames
    s = gp.Subset([150.0, 150.0], _mask(), gp.Image(path=p[0]), gp.Image(path=p[0]),
                  subset_order=0)
    s.solve(rigid_grains=True)
    assert s.converged and s.rigid_grains is False


def test_subset_rejects_bad_texture_and_unknown_keys(frames):
    _, p = frames
    s = gp.Subset([150.0, 150.0], _mask(), gp.Image(path=p[0]), gp.Image(path=p[1]))
    with pytest.raises(TypeError):
        s.solve(texture="rigid")
    with pytest.raises(TypeError):
        s.solve(solver_options={})


def _mesh(paths):
    return gp.Mesh(_BOUNDARY, 40, gp.Image(path=paths[0]), gp.Image(path=paths[-1]), time=(0, 1))


def test_mesh_rigid_runs_and_round_trips(frames, tmp_path):
    _, p = frames
    m = _mesh(p)
    m.solve(_mask(), _SEED, min_c_zncc=0.5, rigid_grains=True)
    assert m.rigid_grains is True
    assert np.all(np.isfinite(np.asarray(m.displacements)))
    path = str(tmp_path / "m.pyv")
    m.save(path)
    assert gp.load(path).rigid_grains is True


def test_mesh_default_is_deformable(frames):
    _, p = frames
    m = _mesh(p)
    m.solve(_mask(), _SEED, min_c_zncc=0.5)
    assert m.rigid_grains is False


def test_mesh_rejects_bad_texture(frames):
    _, p = frames
    with pytest.raises(TypeError):
        _mesh(p).solve(_mask(), _SEED, texture="rigid")


def test_sequence_rigid_reaches_every_mesh(frames):
    d, _ = frames
    seq = gp.Sequence(image_dir=str(d), boundary=_BOUNDARY, target_number_subsets=30, element_size=(10.0, 100.0), mesh_order=1)
    seq.solve(local_mask=_mask(), seed_position=_SEED, subset_order=1, min_c_zncc=0.5,
              rigid_grains=True)
    assert seq.solved
    assert all(seq.mesh_at(i).rigid_grains for i in range(seq.n_pairs))


def test_sequence_rejects_bad_texture(frames):
    d, _ = frames
    seq = gp.Sequence(image_dir=str(d), boundary=_BOUNDARY, target_number_subsets=30, element_size=(10.0, 100.0), mesh_order=1)
    with pytest.raises(TypeError):
        seq.solve(local_mask=_mask(), seed_position=_SEED, texture="rigid")


# --- gp.Speckle soil images -------------------------------------------------------------

_PSD = np.array([[200.0, 10.0], [310.0, 50.0], [500.0, 90.0]])


def _soil(soil, **kw):
    cls = material.Clay if soil == "clay" else material.Sand
    return cls(180, kw.pop("artificial_seeding_brightness", 120), kw.pop("artificial_seeding_ratio", 0.2), **kw)


@pytest.mark.parametrize("soil", ["clay", "sand"])
def test_speckle_soil_images(soil, tmp_path):
    from PIL import Image
    sp = gp.Speckle(str(tmp_path), soil, 2,
                    material=_soil(soil, grain_sizes="distribution", particle_size_distribution=_PSD, d_p=6,
                                   aspect_ratio=0.74, aspect_ratio_std=0.11),
                    deformation=deformation.Uniform(displacement_gradient=[[0.0, 0.02], [0.0, 0.0]]),
                    image_size=(160, 140), intensity_noise=0.01)
    sp.solve(seed=2)
    a = np.asarray(Image.open(tmp_path / f"{soil}_0.png"), float)
    assert a.shape == (140, 160) and a.std() > 5
    path = str(tmp_path / "s.pyv")
    sp.save(path)
    back = gp.load(path)
    assert type(back.material).__name__ == soil.capitalize() and back.material.d_p == 6
    assert back.deformation.displacement_gradient == [[0.0, 0.02], [0.0, 0.0]]


@pytest.mark.parametrize("soil", ["clay", "sand"])
def test_speckle_soil_grains(soil, tmp_path):
    """grains_at(i): table and pixel map agree with the image, move with the material, and survive save/load."""
    from PIL import Image
    sp = gp.Speckle(str(tmp_path), soil, 2,
                    material=_soil(soil, matrix_spread=0.0, artificial_seeding_brightness=90,
                                   artificial_seeding_spread=0.0, aspect_ratio=0.5),
                    deformation=deformation.Uniform(displacement=(3.0, 0.0)), image_size=(160, 140))
    with pytest.raises(Exception, match="solve"):
        sp.grains_at(0)
    sp.solve(seed=2)
    table, owner = sp.grains_at(0)
    assert owner.shape == (140, 160) and owner.min() >= -1 and owner.max() <= len(table["x"])  # deep sand grains may be hidden
    assert np.allclose(table["aspect_ratio"], 0.5, atol=0.01) and np.allclose(table["size"], 6.0, atol=0.05)
    img = np.asarray(Image.open(tmp_path / f"{soil}_0.png"), float)
    dyed = owner > 0
    dyed[dyed] = table["dyed"][owner[dyed] - 1]
    assert img[dyed].mean() < 120 and img[owner == 0].mean() > 150 if soil == "clay" else img[dyed].mean() < 120
    t1, o1 = sp.grains_at(1)                                  # moved 3 px in x
    assert np.allclose(t1["x"] - table["x"], 3.0) and np.array_equal(o1[:, 3:], owner[:, :-3])
    path = str(tmp_path / "g.pyv")
    sp.save(path)
    t2, o2 = gp.load(path).grains_at(0)
    assert np.array_equal(o2, owner) and np.allclose(t2["size"], table["size"])


def test_speckle_synthetic_grains(tmp_path):
    """grains_at(i) for Synthetic: outlines at 10 % of the peak, a map that agrees with the opaque image, moves with the material."""
    from PIL import Image
    sp = gp.Speckle(str(tmp_path), "syn", 2,
                    material=material.Synthetic(8.0, 60, grain_shape="ellipse", aspect_ratio=0.5,
                                                grain_rotation="none", grain_overlap="opaque"),
                    deformation=deformation.Uniform(displacement=(3.0, 0.0)), image_size=(160, 140))
    sp.solve(seed=2)
    table, owner = sp.grains_at(0)
    assert owner.shape == (140, 160) and owner.min() == 0 and owner.max() <= 60
    assert np.allclose(table["size"], 8.0 * np.sqrt(np.log(10.0))) and np.allclose(table["aspect_ratio"], 0.5)
    assert table["dyed"].all() and sorted(table["layer"]) == list(range(60))
    img = np.asarray(Image.open(tmp_path / "syn_0.png"), float)
    assert img[owner > 0].min() >= 20 and img[owner == 0].max() < 20   # 10 % of the 200 grey-level peak
    t1, o1 = sp.grains_at(1)                                  # moved 3 px in x
    assert np.allclose(t1["x"] - table["x"], 3.0) and np.array_equal(o1[:, 3:], owner[:, :-3])


def test_speckle_soil_rejects_bad_input():
    with pytest.raises(ValueError, match="particle_size_distribution"):
        material.Sand(180, 120, 0.2, grain_sizes="distribution", particle_size_distribution=[[300.0, 50.0], [200.0, 90.0]])
    with pytest.raises(ValueError, match="distribution"):
        material.Sand(180, 120, 0.2, particle_size_distribution=[[200.0, 10.0], [300.0, 90.0]])
    with pytest.raises(ValueError, match="needs particle_size_distribution"):
        material.Sand(180, 120, 0.2, grain_sizes="distribution")
    with pytest.raises(ValueError, match="pixel"):
        material.Sand(180, 120, 0.2, d_p=0.5)
    with pytest.raises(ValueError, match="artificial_seeding_ratio"):
        material.Clay(180, 120, 0.9)
    with pytest.raises(ValueError, match="artificial_seeding_ratio"):
        material.Sand(180, 120, 1.5)
    with pytest.raises(TypeError):
        material.Clay(180, 120, 0.2, rigid_grains=False)        # the clay's grains always keep their shape
    with pytest.raises(TypeError):
        material.Sand(180, 120, 0.2, grain_shape="ellipse")     # a synthetic-only setting


def test_synthetic_rejects_bad_input():
    with pytest.raises(ValueError, match="n_grains or coverage"):
        material.Synthetic(5.0)
    with pytest.raises(ValueError, match="aspect_ratio"):
        material.Synthetic(5.0, 100, grain_shape="ellipse")
    with pytest.raises(ValueError, match="aspect_ratio"):
        material.Synthetic(5.0, 100, grain_shape="ellipse", aspect_ratio=2.0)
    with pytest.raises(ValueError, match="round"):
        material.Synthetic(5.0, 100, grain_shape="ellipse", aspect_ratio=0.5, rigid_grains=False)
    with pytest.raises(ValueError, match="grain_shape"):
        material.Synthetic(5.0, 100, grain_shape="cluster")


def test_deformations_check_their_arguments():
    with pytest.raises(ValueError, match="corner_length"):
        deformation.ShearBand(0.05, 60, profile="smooth")
    with pytest.raises(ValueError, match="corner_length"):
        deformation.ShearBand(0.05, 60, corner_length=10)
    with pytest.raises(ValueError, match="profile"):
        deformation.ShearBand(0.05, 60, profile="quadratic")
    with pytest.raises(ValueError, match="inner_radius"):
        deformation.CircularShear(0.1, 50, 40)
    with pytest.raises(ValueError, match="symmetric"):
        deformation.Uniform(displacement_second_gradient=[[[0, 1], [0, 0]], [[0, 0], [0, 0]]])


def test_speckle_truth_and_settings(tmp_path):
    """displacement / displacement_gradient give the applied field; the getters give the settings back."""
    band = deformation.ShearBand(0.05, 60, profile="smooth", corner_length=15, origin=(100.0, 100.0))
    sp = gp.Speckle(str(tmp_path), "b", 3, material=material.Synthetic(4.0, 500), deformation=band,
                    image_size=(200, 200), progression_spacing="log", log_spacing_min=0.1)
    pts = np.array([[100.0, 200.0], [100.0, 0.0], [100.0, 100.0]])
    u = np.asarray(sp.displacement(2, pts))
    assert np.allclose(u[:, 1], 0.0) and np.isclose(u[0, 0] - u[1, 0], 0.05 * 60)   # the offset is nominal x width
    g = np.asarray(sp.displacement_gradient(2, pts))
    assert g.shape == (3, 2, 2) and np.isclose(g[2, 0, 1], 0.05 * 30 / 22.5)
    assert np.allclose(sp.displacement(0, pts), 0.0)
    assert (sp.n_images, sp.prefix, sp.extension, sp.image_size) == (3, "b", ".png", (200, 200))
    assert (sp.progression, sp.progression_spacing, sp.log_spacing_min) == ("deformation", "log", 0.1)
    assert sp.rigid_grains and sp.material.n_grains == 500 and sp.deformation.corner_length == 15
    assert sp.deformation.origin == [100.0, 100.0]
    with pytest.raises(ValueError):
        sp.displacement(3, pts)


def test_speckle_jpeg_warns(tmp_path):
    with pytest.warns(UserWarning, match="lossy"):
        gp.Speckle(str(tmp_path), "j", 2, material=material.Synthetic(4.0, 10),
                   deformation=deformation.Rotation(0.01), extension=".jpg")
    with pytest.raises(ValueError, match="extension"):
        gp.Speckle(str(tmp_path), "j", 2, material=material.Synthetic(4.0, 10),
                   deformation=deformation.Rotation(0.01), extension=".gif")


# --- Subset soil_properties ----------------------------------------------------------

def test_subset_soil_properties(tmp_path):
    """soil_properties takes the Speckle's own material, round-trips, and changes the rigid correction
    through the grain size."""
    clay = dict(d_p=6, aspect_ratio=0.5, lens_blur=1.0)
    cfg = material.Clay(180, 100, 0.15, matrix_pattern_size=8, **clay)
    sp = gp.Speckle(str(tmp_path), "c", 2, material=cfg,
                    deformation=deformation.Uniform(displacement_gradient=[[0.0, 0.0], [0.0, -0.05]]),
                    image_size=(161, 161))
    sp.solve(seed=3)
    f, g = gp.Image(path=str(tmp_path / "c_0.png")), gp.Image(path=str(tmp_path / "c_1.png"))
    mask = gp.Mask(mask_type="local", shape="circle", size=30)
    truth = np.asarray(sp.displacement(1, np.array([[80.0, 80.0]])))[0]

    def solve(props):
        s = gp.Subset([80.0, 80.0], mask, f, g, soil_properties=props)
        s.solve(initial_displacement=(truth[0], truth[1]), rigid_grains=True)
        return s

    plain, known = solve(None), solve(cfg)
    assert plain.soil_properties is None
    sp_back = known.soil_properties
    assert type(sp_back).__name__ == "Clay" and sp_back.aspect_ratio == 0.5 and sp_back.d_p == 6
    big = solve(material.Clay(180, 100, 0.15, **{**clay, "d_p": 12}))
    assert not np.allclose(warp(known), warp(big))
    with pytest.raises(TypeError, match="Sand or Clay"):
        gp.Subset([80.0, 80.0], mask, f, g, soil_properties={"soil": "clay", "matrix_brightness": 1})
    with pytest.raises(TypeError, match="Sand or Clay"):
        gp.Subset([80.0, 80.0], mask, f, g, soil_properties=material.Synthetic(4.0, 10))


def test_mesh_sequence_soil_properties(tmp_path):
    """Mesh and Sequence take soil_properties as Subset does, hand them to every subset (the rigid correction
    then matches a Subset given the same properties)."""
    cfg = material.Clay(180, 100, 0.15, d_p=6, aspect_ratio=0.5, lens_blur=1.0)
    sp = gp.Speckle(str(tmp_path), "c", 2, material=cfg,
                    deformation=deformation.Uniform(displacement_gradient=[[0.0, 0.0], [0.0, -0.05]]),
                    image_size=(201, 201))
    sp.solve(seed=3)
    f, g = gp.Image(path=str(tmp_path / "c_0.png")), gp.Image(path=str(tmp_path / "c_1.png"))
    boundary = np.array([[50.0, 50.0], [150.0, 50.0], [150.0, 150.0], [50.0, 150.0]])
    mask = gp.Mask(mask_type="local", shape="circle", size=20)

    def mesh(props):
        m = gp.Mesh(gp.PathRegion(boundary, region_mask_subsets=False), 30, f, g, time=(0, 1), soil_properties=props)
        m.solve(local_mask=mask, seed_position=[100.0, 100.0], max_update_norm=1e-6, min_c_zncc=0.5, rigid_grains=True)
        return m

    plain, known = mesh(None), mesh(cfg)
    assert plain.soil_properties is None and known.soil_properties.d_p == 6
    assert not np.allclose(np.asarray(plain.displacements), np.asarray(known.displacements))
    # the seed node solved as a Subset with the same properties from the mesh's own result agrees
    nodes = np.asarray(known.positions)
    k = int(np.argmin(np.hypot(*(nodes - [100.0, 100.0]).T)))
    s = gp.Subset(list(nodes[k]), mask, f, g, time=(0, 1), soil_properties=cfg)
    s.solve(initial_displacement=np.asarray(known.displacements)[k],
            initial_displacement_gradient=np.asarray(known.displacement_gradients)[k],
            max_update_norm=1e-6, rigid_grains=True)
    assert np.allclose(np.asarray(s.displacement), np.asarray(known.displacements)[k], atol=1e-4)

    seq = gp.Sequence(str(tmp_path), gp.PathRegion(boundary, region_mask_subsets=False), 30, time=1.0, soil_properties=cfg)
    assert type(seq.soil_properties).__name__ == "Clay"
    seq.solve(local_mask=mask, seed_position=[100.0, 100.0], max_update_norm=1e-6, min_c_zncc=0.5, rigid_grains=True)
    assert np.allclose(np.asarray(seq.mesh_at(0).displacements), np.asarray(known.displacements), atol=1e-6)


def _soil_speckle(tmp_path, **cfg):
    return gp.Speckle(str(tmp_path), "s", 2, material=material.Sand(180, 90, 0.2, **cfg),
                      deformation=deformation.Uniform(), image_size=(120, 100))


def test_soil_grain_brightness_settings(tmp_path):
    """Brightness inside grains is on by default (the calibrated values given explicitly give the same
    image); it changes the image against flat grains but not which grain each pixel shows; negative
    values are refused."""
    from PIL import Image
    imgs, owners = {}, {}
    for tag, cfg in [("default", {}),
                     ("explicit", {"grain_tilt": 0.14, "grain_dome": 0.17, "grain_rim": 0.0, "grain_texture": 0.085,
                                   "grain_texture_size": 0.10}),
                     ("flat", {"grain_tilt": 0.0, "grain_dome": 0.0, "grain_rim": 0.0, "grain_texture": 0.0})]:
        folder = tmp_path / tag
        folder.mkdir()
        sp = _soil_speckle(folder, d_p=20, aspect_ratio=0.7, **cfg)
        sp.solve(seed=3)
        imgs[tag] = np.asarray(Image.open(folder / "s_0.png"), dtype=float)
        owners[tag] = sp.grains_at(0)[1]
    assert np.array_equal(imgs["default"], imgs["explicit"])
    assert np.array_equal(owners["default"], owners["flat"])
    inside = owners["flat"] > 0
    assert np.abs(imgs["flat"] - imgs["default"])[inside].mean() > 2
    with pytest.raises(ValueError, match="grain_texture"):
        _soil_speckle(tmp_path, grain_texture=-0.1)


def test_qicpic_statistics_of_ellipses():
    """Outline statistics from silhouettes: ellipses have almost no irregularity and no dent, and the
    reported aspect ratios are averaged; a figure of eight is left out."""
    from geopyv_dev import _qicpic
    y, x = np.mgrid[-120:121, -120:121]
    masks, aspect = [], []
    for k in range(12):
        q, t = 0.55 + 0.03 * k, 0.4 * k
        u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
        masks.append((u / 90) ** 2 + (v / (90 * q)) ** 2 <= 1)
        aspect.append(q)
    eight = ((x - 45) ** 2 + y ** 2 <= 50 ** 2) | ((x + 45) ** 2 + y ** 2 <= 50 ** 2)
    st = _qicpic.statistics(masks + [eight], np.array(aspect + [0.5]))
    assert st["grains"] == 12
    assert st["irregularity"] < 0.01 and st["dent"][-1] < 0.01
    assert abs(st["aspect_ratio"] - np.mean(aspect)) < 1e-12
    assert len(st["profile"]) == len(st["profile_sd"]) == 22 and len(st["dent"]) == 21


_REPORT = "/home/jdks2/Documents/claude_playground/docs/soil_characterisation/Leighton_Buzzard.docx"


@pytest.mark.skipif(not os.path.exists(_REPORT), reason="QicPic report not available")
def test_speckle_outlines_from_report(tmp_path):
    """outline_report=<report>: aspect ratio from the report unless given; the drawn grains have it."""
    sp = _soil_speckle(tmp_path, grain_sizes="distribution",
                       particle_size_distribution=np.array([[0.7, 10.0], [1.0, 50.0], [1.4, 90.0]]),
                       d_p=12, outline_report=_REPORT)
    sp.solve(seed=3)
    table, _ = sp.grains_at(0)
    top = table["layer"] == 0
    assert abs(np.mean(table["aspect_ratio"][top]) - 0.70) < 0.03
    sp2 = _soil_speckle(tmp_path / "b", outline_report=_REPORT, aspect_ratio=0.5)          # uniform: no spread
    sp2.solve(seed=3)
    assert np.allclose(sp2.grains_at(0)[0]["aspect_ratio"], 0.5, atol=0.02)
