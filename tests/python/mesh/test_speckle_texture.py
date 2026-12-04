"""gp.Speckle rigid_grains (rigid / deformable grains) and the Mesh
centroid-correction trial (private ``_centroid_correction``)."""
import numpy as np
import pytest
from PIL import Image

import geopyv_dev as gp
from geopyv_dev.speckle import deformation, material


def _speckle(d, rigid_grains=True, n=2, gamma=0.2):
    return gp.Speckle(str(d), "frame", n, material=material.Synthetic(6.0, 2500, rigid_grains=rigid_grains),
                      deformation=deformation.Uniform(displacement_gradient=[[0.0, -gamma], [-gamma, 0.0]],
                                                      origin=(100.0, 100.0)),
                      image_size=(201, 201))


def test_rigid_grains_default_and_checked(tmp_path):
    assert _speckle(tmp_path).rigid_grains is True
    assert _speckle(tmp_path, False).rigid_grains is False
    assert _speckle(tmp_path, False).material.rigid_grains is False
    with pytest.raises(TypeError):
        material.Synthetic(6.0, 10, rigid_grains="paint")


def test_deformable_differs_only_once_strained(tmp_path):
    imgs = {}
    for tex in ("rigid", "deformable"):
        d = tmp_path / tex
        d.mkdir()
        _speckle(d, tex == "rigid").solve(seed=3)
        imgs[tex] = [np.asarray(Image.open(d / f"frame_{i}.png"), float) for i in range(2)]
    assert np.array_equal(imgs["rigid"][0], imgs["deformable"][0])
    assert np.abs(imgs["rigid"][1] - imgs["deformable"][1]).mean() > 5.0


def test_deformable_saves_and_loads(tmp_path):
    sp = _speckle(tmp_path, False)
    sp.solve(seed=1)
    sp.save(str(tmp_path / "sp.pyv"))
    assert gp.load(str(tmp_path / "sp.pyv")).rigid_grains is False


def test_centroid_correction_runs_and_moves_little(tmp_path):
    _speckle(tmp_path, gamma=0.05).solve(seed=4)
    out = {}
    for corr in (False, True):
        m = gp.Mesh(boundary=gp.PathRegion(np.array([[50.0, 50.0], [150.0, 50.0], [150.0, 150.0], [50.0, 150.0]]),
                                           region_mask_subsets=False),
                    target_number_subsets=60, reference_image=gp.Image(path=str(tmp_path / "frame_0.png")),
                    target_image=gp.Image(path=str(tmp_path / "frame_1.png")), element_size=(5.0, 100.0))
        mask = gp.Mask(mask_type="local", shape="circle", size=15)
        m.solve(local_mask=mask, seed_position=[100.0, 100.0], subset_order=1)
        if corr:
            m._centroid_correction(mask)
        out[corr] = np.asarray(m.displacements)
    d = np.abs(out[True] - out[False])
    assert d.max() > 0 and d.max() < 0.2


def test_deformable_soil_grains(tmp_path):
    """Sand grains: deformable leaves the reference image as rigid draws it and stretches the
    grains once strained; the grain map follows."""
    imgs, owners = {}, {}
    for tex in ("rigid", "deformable"):
        d = tmp_path / tex
        d.mkdir()
        sp = gp.Speckle(str(d), "frame", 2, material=material.Sand(106.0, 62.0, 0.18, rigid_grains=tex == "rigid"),
                        deformation=deformation.Uniform(displacement_gradient=[[0.0, -0.2], [-0.2, 0.0]],
                                                        origin=(80.0, 80.0)),
                        image_size=(161, 161))
        assert sp.rigid_grains is (tex == "rigid")
        sp.solve(seed=5)
        imgs[tex] = [np.asarray(Image.open(d / f"frame_{i}.png"), float) for i in range(2)]
        owners[tex] = np.asarray(sp.grains_at(1)[1])
    assert np.array_equal(imgs["rigid"][0], imgs["deformable"][0])
    assert np.abs(imgs["rigid"][1] - imgs["deformable"][1]).mean() > 2.0
    assert (owners["rigid"] != owners["deformable"]).mean() > 0.05
