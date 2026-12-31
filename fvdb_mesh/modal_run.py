"""One CPU preflight or one bounded SM120 A/B; neither deploys a public endpoint."""
from pathlib import Path

import modal

APP = "fvdb-worldmirror-mesh-ab-v1"
VOLUME = "fvdb-worldmirror-mesh-ab-v1-store"
app = modal.App(APP)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)
uv = "0.14.0"
torch_url = "https://download.pytorch.org/whl/cu130/torch-2.14.1%2Bcu130-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=9023b6a538714e370fe9e027fc20c5c600bbe3759b79d9a1a6f07e73c40db8d0"
vision_url = "https://download.pytorch.org/whl/cu130/torchvision-0.29.1%2Bcu130-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=b4d79217f8ea6758a458e3eed666abaf256e277bbce1deabdd4ca7e69cf749f6"
core_url = "https://d36m13axqqhiit.cloudfront.net/simple/fvdb-core/fvdb_core-0.7.0%2Bpt214.cu130-cp311-cp311-manylinux_2_27_x86_64.whl#sha256=eada14a83dac0fb2155aba899fa78471111ed99febeff270cef4318ab205339c"
sam_url = "https://files.pythonhosted.org/packages/ce/11/d07fc96688f731a85de6d5260e98b709051eded2b7b5667ae292530bcf90/sam2-1.1.0.tar.gz#sha256=7e0ea252d43c10d853e3acfce0b5770ac683c30481bd6de311300e9d44f45b74"
rc_url = "https://files.pythonhosted.org/packages/35/99/b9d90d614e3409c2d820e7faaaac3933220f615a114c24cb1e6fd1e93e3e/fvdb_reality_capture-0.7.0-py3-none-any.whl#sha256=f942bfb2ea84882fc553c1a157499b8bd06c7040c964d89efb62961079f7faa6"

# Only SAM2's packaging needs a source distribution. Do NOT build its optional CUDA extension.
# The benchmark calls neither SAM2 nor DLNR. Separate layers keep image rebuilds incremental.
base = (modal.Image.debian_slim(python_version="3.11").apt_install("libgomp1", "libgl1", "libglib2.0-0", "libvulkan1")
        .uv_pip_install(torch_url, vision_url, core_url, "setuptools<81", "wheel", uv_version=uv)
        .env({"SAM2_BUILD_CUDA": "0"})
        .uv_pip_install(sam_url, extra_options="--no-build-isolation", uv_version=uv)
        .uv_pip_install(rc_url, uv_version=uv)
        .add_local_python_source("fvdb_mesh"))

@app.function(image=base, cpu=1, memory=4096, region="us", timeout=240, retries=0)
def preflight():
    import importlib.metadata as md
    import inspect
    import fvdb
    import fvdb_reality_capture as frc
    import torch
    from fvdb_reality_capture import tools
    assert all(hasattr(fvdb.Grid, name) for name in ("integrate_tsdf_with_features", "marching_cubes", "pruned_grid"))
    assert callable(frc.GaussianSplat3d.from_ply)
    assert "truncation_margin" in inspect.signature(tools.tsdf_from_splats).parameters
    from fvdb_mesh.benchmark import decode_opacity
    sample = torch.tensor([0., .01, .4, .99, 1.], device="cpu")
    assert torch.allclose(decode_opacity(sample, "worldmirror-linear", torch).sigmoid(), sample, atol=2e-6)
    return {"fvdb": md.version("fvdb-core"), "rc": md.version("fvdb-reality-capture"),
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu_requested": False}

@app.function(image=base, volumes={"/data": vol}, gpu="RTX-PRO-6000", region="us",
              cpu=4, memory=8192, max_containers=1, min_containers=0, single_use_containers=True,
              scaledown_window=2, timeout=540, retries=0)
def compare(input_key: str, opacity_encoding: str):
    import re
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", input_key):
        raise ValueError("invalid scoped volume key")
    from fvdb_mesh.benchmark import benchmark
    result = benchmark(Path("/data") / input_key, opacity_encoding)
    vol.commit()
    return result

@app.local_entrypoint()
def main(mode: str = "preflight", input_dir: str = "", key: str = "building32", output: str = "", opacity: str = "worldmirror-linear"):
    import hashlib
    import json
    import re
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", key):
        raise ValueError("invalid scoped volume key")
    if mode == "preflight":
        print(json.dumps(preflight.remote(), indent=2))
    elif mode == "stage":
        p = Path(input_dir)
        files = [p / "scene.npz", p / "gaussians.ply"]
        if not input_dir or not all(f.is_file() for f in files):
            raise ValueError("input_dir must contain scene.npz and gaussians.ply")
        with vol.batch_upload(force=False) as batch:
            for f in files:
                batch.put_file(f, "/" + key + "/" + f.name)
        print("STAGED", key, [(f.name, f.stat().st_size) for f in files])
    elif mode == "compare":
        if not output:
            raise ValueError("output directory required")
        out = Path(output)
        out.mkdir(parents=True, exist_ok=True)
        if opacity not in ("worldmirror-linear", "standard-logit"):
            raise ValueError("unknown opacity encoding")
        result = compare.remote(key, opacity)
        (out / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        for name, expected in result["artifacts"].items():
            if Path(name).name != name:
                raise ValueError("invalid artifact path")
            digest = hashlib.sha256()
            with (out / name).open("wb") as dest:
                for chunk in vol.read_file("/" + key + "/out/" + name):
                    dest.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("export hash mismatch: " + name)
        print(json.dumps(result, indent=2))
    else:
        raise ValueError("mode must be preflight, stage or compare")
