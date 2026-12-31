"""CPU only: cache two verified inference checkpoints in a private US-hosted acceptance volume."""
import concurrent.futures
import hashlib
from pathlib import Path
import modal

APP = "wm3-delta-fvdb-probe-1231"
STORE = "wm3-delta-fvdb-accept-1231"
app = modal.App(APP + "-stage")
vol = modal.Volume.from_name(STORE, create_if_missing=True, version=2)
WEIGHTS = {
    "worldmirror3": ("wangpengfeiatpolyu/WorldMirror-3", "b74bbf7a835b70f58b1a5287170463f69bd1c26b", "a3f169669270ba0c1cd02ee3639eb8fe510a15c07daf8fb8816ea7e9cfe49ff9", 4611430628),
    "delta3r": ("TeslaYang123/Delta3R", "aecfa713ec6a3b72de876486ab6862c2661fcf8e", "e0279b9938bd33db40596873541f1b549f6ea4d34a41484d170cb1eac5de5917", 4592941753),
}

@app.function(image=modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "huggingface-hub==1.33.0", uv_version="0.14.0"), region="us", cpu=2, memory=4096,
    volumes={"/data":vol}, timeout=900, retries=0, max_containers=1)
def stage():
    from huggingface_hub import hf_hub_download
    base = Path("/data/weights")
    def one(item):
        name, (repo, rev, expected, size) = item
        path = Path(hf_hub_download(repo, "model.safetensors", revision=rev, local_dir=base/name))
        with path.open("rb") as f:
            if path.stat().st_size != size or hashlib.file_digest(f,"sha256").hexdigest() != expected:
                raise ValueError("weight integrity failed: " + name)
        print("WEIGHTS_OK", name, size, flush=True)
        return name, size
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        sizes = dict(pool.map(one, WEIGHTS.items()))
    vol.commit()
    return sizes

@app.local_entrypoint()
def main():
    print(stage.remote())
