"""CPU-only private, verified checkpoint staging, isolated from the GPU build."""
import json
from pathlib import Path
import modal
from .native_specs import MODELS
from .modal_run import uv

PAIR=("vggt","da3-giant")
STORE="native-depth-fvdb-private-v2"
app=modal.App("native-depth-fvdb-stage")
vol=modal.Volume.from_name(STORE,version=2,create_if_missing=True)
cpu=(modal.Image.debian_slim(python_version="3.11").uv_pip_install("huggingface-hub==1.33.0","numpy==1.26.4","pillow==11.3.0",uv_version=uv).add_local_python_source("fvdb_mesh"))

@app.function(image=cpu,cpu=2,memory=3072,timeout=900,retries=0,volumes={"/data":vol})
def stage():
    import concurrent.futures
    from huggingface_hub import hf_hub_download
    from .prepare import digest
    def one(name):
        repo,revision,size,expected=MODELS[name]
        folder=Path("/data/weights")/name
        for file in ("config.json","model.safetensors"):
            hf_hub_download(repo,file,revision=revision,local_dir=folder)
        weight=folder/"model.safetensors"
        if weight.stat().st_size!=size or digest(weight)!=expected:
            raise ValueError(f"unverified weights for {name}")
        meta={"revision":revision,"weights_sha256":expected,"config_sha256":digest(folder/"config.json")}
        (folder/"verified.json").write_text(json.dumps(meta))
        return [name,size]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        answer=dict(pool.map(one,PAIR))
    vol.commit()
    return answer

@app.local_entrypoint()
def main():
    print(stage.remote())
