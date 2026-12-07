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


@pytest.mark.parametrize("soil", ["sand", "clay"])
def test_deformable_soil_grains(soil, tmp_path):
    """Sand and clay grains: deformable leaves the reference image as rigid draws it and stretches the
    grains once strained; the grain map follows."""
    cls = material.Sand if soil == "sand" else material.Clay
    imgs, owners = {}, {}
    for tex in ("rigid", "deformable"):
        d = tmp_path / tex
        d.mkdir()
        sp = gp.Speckle(str(d), "frame", 2, material=cls(106.0, 62.0, 0.18, rigid_grains=tex == "rigid"),
                        deformation=deformation.Uniform(displacement_gradient=[[0.0, -0.2], [-0.2, 0.0]],
                                                        origin=(80.0, 80.0)),
                        image_size=(161, 161))
        assert sp.rigid_grains is (tex == "rigid")
        assert sp.material.rigid_grains is (tex == "rigid")
        sp.solve(seed=5)
        imgs[tex] = [np.asarray(Image.open(d / f"frame_{i}.png"), float) for i in range(2)]
        owners[tex] = np.asarray(sp.grains_at(1)[1])
    assert np.array_equal(imgs["rigid"][0], imgs["deformable"][0])
    assert np.abs(imgs["rigid"][1] - imgs["deformable"][1]).mean() > 2.0
    # a tenth of the grain pixels change hands (clay grains cover only part of the image)
    assert (owners["rigid"] != owners["deformable"]).mean() > 0.1 * (owners["rigid"] > 0).mean()


def test_clay_grains_stretch_only_when_deformable(tmp_path):
    """A 20 % vertical stretch: rigid clay grains keep their area, deformable ones grow with the clay
    (median over the grains well inside the image of each grain's pixel count, image 1 / image 0)."""
    grown = {}
    for rigid in (True, False):
        d = tmp_path / str(rigid)
        d.mkdir()
        sp = gp.Speckle(str(d), "clay", 2, material=material.Clay(180.0, 90.0, 0.2, rigid_grains=rigid),
                        deformation=deformation.Uniform(displacement_gradient=[[0.0, 0.0], [0.0, 0.2]],
                                                        origin=(100.0, 100.0)),
                        image_size=(201, 201))
        sp.solve(seed=7)
        table, owner0 = sp.grains_at(0)
        owner1 = np.asarray(sp.grains_at(1)[1])
        inside = np.flatnonzero((np.abs(np.asarray(table["x"]) - 100) < 50) & (np.abs(np.asarray(table["y"]) - 100) < 50)) + 1
        ratios = [(owner1 == k).sum() / (np.asarray(owner0) == k).sum() for k in inside if (np.asarray(owner0) == k).sum() > 10]
        grown[rigid] = np.median(ratios)
    assert abs(grown[True] - 1.0) < 0.05
    assert abs(grown[False] - 1.2) < 0.05


def test_clay_rigid_grains_default_and_saved(tmp_path):
    assert material.Clay(180, 120, 0.2).rigid_grains is True
    sp = gp.Speckle(str(tmp_path), "clay", 2, material=material.Clay(180, 120, 0.2, rigid_grains=False),
                    deformation=deformation.Uniform(displacement=(1.0, 0.0)), image_size=(101, 101))
    sp.solve(seed=1)
    sp.save(str(tmp_path / "sp.pyv"))
    back = gp.load(str(tmp_path / "sp.pyv"))
    assert back.rigid_grains is False and type(back.material).__name__ == "Clay"
    assert back.material.rigid_grains is False
