import numpy as np
from PIL import Image

from fvdb_mesh.analytic_room import depth_error, render


def test_geometry_oracle_and_capture_order(tmp_path):
    a = render(tmp_path / "rgb", n=5, size=64)
    b = render(tmp_path / "repeat", n=5, size=64)
    np.testing.assert_array_equal(a,b)
    assert np.max(a[0]) > np.min(a[0]) and not np.array_equal(a[0],a[-1])
    assert all(Image.open(f).size==(64,64) for f in sorted((tmp_path / "rgb").glob("*.png")))
    valid = a>0
    out = depth_error({"depth":a/3.,"valid":valid},a)
    assert out["comparable"] and abs(out["unknown_global_scale_fit_first_view"]-3.) < 1e-5
    assert out["median_abs_rel_later_views"] < 1e-6
    wrong = a.copy()
    wrong[1:] *= 2
    drift = depth_error({"depth":wrong,"valid":valid},a)
    assert drift["median_abs_rel_later_views"] > .99  # cannot hide temporal drift by fitting every frame


def test_mismatched_raster_is_not_scored(tmp_path):
    z = np.ones((2,8,8),np.float32)
    assert not depth_error({"depth":z,"valid":z>0},z[:,::2,::2])["comparable"]
