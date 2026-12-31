import json

import numpy as np
import pytest

from fvdb_mesh.benchmark import checked_scene, grid_scale
from fvdb_mesh.prediction_frames import convert


def example(tmp_path, model="worldmirror3"):
    root = tmp_path / "prediction"
    (root / "frames").mkdir(parents=True)
    metadata = dict(model=model, mode="single" if model == "worldmirror3" else "kv",
                    schema_version=1, formats=["frames"], frame_count=2,
                    pose_convention="OpenCV c2w", depth="camera Z, monocular scale",
                    image_size_order="width,height")
    (root / "metadata.json").write_text(json.dumps(metadata))
    c2w = np.repeat(np.eye(4)[None], 2, axis=0)
    c2w[1, 0, 3] = 1.0  # second camera moves right; a static point shifts left in its image
    K = np.array([[3.,0,2],[0,3,1],[0,0,1]])
    np.savez(root/"cameras.npz", intrinsics=np.stack([K,K]), c2w=c2w,
             image_size=[[5,3],[5,3]], image_names=["a.png","b.png"], timestamps=[0.,1.])
    for i in range(2):
        depth = np.full((3,5), 3, dtype=np.float32)
        depth[0,0] = 0
        confidence = np.full((3,5), 8., dtype=np.float32)
        confidence[0,1] = 1.
        cols = np.zeros((3,5,3), np.uint8)
        cols[1,2-i] = [200,30,2]  # foreground marker on plane z=3
        np.savez(root/"frames"/f"{i:06d}.npz", depth=depth, image=cols, conf=confidence)
    return root


@pytest.mark.parametrize("model", ["worldmirror3", "delta3r"])
def test_consumer_reprojects_same_world_point_and_filters(tmp_path, model):
    src = example(tmp_path, model)
    masks = tmp_path/"masks"
    masks.mkdir()
    for i in range(2):
        keep = np.ones((3,5), bool)
        keep[0,2] = False
        np.save(masks/f"{i:06d}.npy", keep)
    dst = tmp_path/"ready"
    info = convert(src, dst, min_conf=3., masks=masks)
    assert info["valid_pixels"] == [12,12]
    s = checked_scene(dst/"scene.npz")
    assert grid_scale(s["depth"], s["valid"], s["K"]) == (1., 3.)
    for i in range(2):
        u, v = 2-i, 1
        xyz = (np.linalg.inv(s["K"][i]) @ [u,v,1]) * s["depth"][i,v,u]
        np.testing.assert_allclose(s["c2w"][i] @ [*xyz,1], [0,0,3,1], atol=1e-6)
        assert s["rgb"][i,v,u].tolist() == [200,30,2]
    assert info["metric_scale_known"] is False
    with pytest.raises(FileExistsError):
        convert(src, dst)


@pytest.mark.parametrize("wrong", ["clock", "pose", "width-height", "order", "missing-frame", "w2c", "empty", "no-mask", "nonfinite-confidence"])
def test_rejects_invalid_export_atomically(tmp_path, wrong):
    src = example(tmp_path, "delta3r")
    cp = src/"cameras.npz"
    with np.load(cp) as cams:
        data = dict(cams)
    opts = {}
    if wrong == "clock": data["timestamps"] = np.array([1.,0.])
    elif wrong == "pose": data["c2w"][1,0,0] = -1
    elif wrong == "width-height": data["image_size"] = data["image_size"][:,::-1]
    elif wrong == "order": data["image_names"] = np.array(["a.png","a.png"])
    elif wrong == "missing-frame": (src/"frames/000001.npz").unlink()
    elif wrong == "w2c":
        m = json.loads((src/"metadata.json").read_text())
        m["pose_convention"] = "OpenGL w2c"
        (src/"metadata.json").write_text(json.dumps(m))
    elif wrong == "empty": opts = {"min_conf":100.}
    elif wrong == "no-mask": opts = {"masks":tmp_path/"absent"}
    elif wrong == "nonfinite-confidence": opts = {"min_conf":np.nan}
    np.savez(cp, **data)
    dst = tmp_path/"ready"
    with pytest.raises((ValueError, FileNotFoundError)):
        convert(src, dst, **opts)
    assert not dst.exists()

