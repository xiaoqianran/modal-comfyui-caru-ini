"""Runs inside a strictly JP-pinned scratch Sandbox; no persisted cloud model/output storage."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

COMFY = Path("/opt/ComfyUI")
ROOT = Path("/tmp/world-orbit")
PORT = 8188


def require_location():
    # This worker is called exclusively from a Sandbox created with region="jp".
    # AWS Tokyo is reported as ap-northeast by the Modal runtime.
    if os.environ.get("MODAL_REGION") not in ("jp", "ap-northeast"):
        raise RuntimeError("refusing work without the JP placement gate")


def api(path, data=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as f:
        return json.load(f)


def verify_schema(graph, schema):
    for name, item in graph.items():
        kind = item["class_type"]
        if kind not in schema:
            raise ValueError(f"missing native node {kind}")
        config = schema[kind]["input"]
        required = set(config.get("required", {}))
        optional = set(config.get("optional", {}))
        inputs = set(item["inputs"])
        if required - inputs or inputs - required - optional:
            raise ValueError(f"node schema mismatch: {name} {kind}")


def serve(cpu):
    args = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(PORT),
            "--disable-auto-launch", "--disable-all-custom-nodes",
            "--input-directory", str(ROOT/"input"), "--output-directory", str(ROOT/"frames")]
    if cpu:
        args += ["--cpu"]
    else:
        args += ["--highvram"]
    log = (ROOT / "comfy-local.log").open("wb")
    proc = subprocess.Popen(args, cwd=COMFY, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"))
    log.close()
    try:
        end = time.monotonic() + 120
        while time.monotonic() < end:
            if proc.poll() is not None:
                raise RuntimeError("ComfyUI exited during startup (local logs only)")
            try:
                schema = api("/object_info")
                return proc, schema
            except (OSError, ValueError):
                time.sleep(1)
        raise TimeoutError("ComfyUI did not become ready")
    except BaseException:
        close(proc)
        raise


def close(proc):
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def weights(rows):
    from huggingface_hub import hf_hub_download

    def one(row):
        path = Path(hf_hub_download(row["repo_id"], row["filename"],
                                   revision=row["revision"], cache_dir=ROOT/"hf-cache"))
        with path.open("rb") as f:
            if path.stat().st_size != row["size"] or hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
                raise ValueError("pinned checkpoint failed integrity validation")
        dst = COMFY / "models" / row["model_dir"] / Path(row["filename"]).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(path)
        print("checkpoint verified", row["model_dir"], row["size"], flush=True)
        return row["size"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        return sum(pool.map(one, rows))


def main(mode):
    require_location()
    ROOT.mkdir(exist_ok=True)
    (ROOT/"input").mkdir(exist_ok=True)
    graph = json.loads((ROOT/"graph.json").read_text())
    start = time.monotonic()
    if mode == "preflight":
        import torch
        caps = str(torch._C._cuda_getArchFlags())
        if "sm_120" not in caps:
            raise RuntimeError("prebuilt torch lacks SM120")
        proc, schema = serve(cpu=True)
        try:
            verify_schema(graph, schema)
            print(json.dumps({"schema_ok": True, "nodes": len(graph), "cuda": torch.version.cuda,
                              "torch": str(torch.__version__), "arch": caps,
                              "preflight_s": time.monotonic()-start}), flush=True)
        finally:
            close(proc)
        return

    import torch
    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0)
            or "PRO 6000" not in torch.cuda.get_device_name()):
        raise RuntimeError("expected one RTX PRO 6000 (SM120)")
    print("GPU_OK", torch.cuda.get_device_name(), flush=True)
    del torch
    rows = json.loads((ROOT/"models.json").read_text())["models"]
    downloaded = weights(rows)
    downloaded_at = time.monotonic()
    proc, schema = serve(cpu=False)
    try:
        verify_schema(graph, schema)
        ready = time.monotonic()
        response = api("/prompt", json.dumps({"prompt": graph}).encode())
        prompt_id = response["prompt_id"]
        while True:
            if proc.poll() is not None:
                raise RuntimeError("native engine stopped")
            history = api("/history/"+prompt_id).get(prompt_id)
            if history:
                if history.get("status", {}).get("status_str") != "success":
                    raise RuntimeError("native Comfy request failed")
                if history.get("status", {}).get("completed"):
                    break
            time.sleep(1)
        completed = time.monotonic()
        from world_orbit import select_views
        receipt = select_views(ROOT/"frames"/"h3_orbit", ROOT/"views", closed="last_frame" in graph["condition"]["inputs"])
        # Keep the 16 lossless input views and a silent video in regional scratch.
        paths = sorted((ROOT/"frames"/"h3_orbit").glob("frames_*_.png"))
        first = int(paths[0].stem.split("_")[1])
        subprocess.run(["ffmpeg","-v","error","-y","-framerate","24","-start_number",
                        str(first),"-i",str(paths[0].parent/"frames_%05d_.png"),"-an",
                        "-c:v","libx264","-pix_fmt","yuv420p",str(ROOT/"orbit.mp4")], check=True)
        artifacts = [ROOT/"orbit.mp4", *(ROOT/"views").glob("*.png")]
        receipt["files"] = {}
        for path in artifacts:
            with path.open("rb") as f:
                receipt["files"][path.relative_to(ROOT).as_posix()] = {
                    "size":path.stat().st_size, "sha256":hashlib.file_digest(f,"sha256").hexdigest()}
        receipt.update(downloaded_bytes=downloaded, download_s=downloaded_at-start,
                       startup_s=ready-downloaded_at, inference_s=completed-ready,
                       total_s=time.monotonic()-start)
        (ROOT/"receipt.json").write_text(json.dumps(receipt, indent=2))
        print("ORBIT_COMPLETE", flush=True)
    finally:
        close(proc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "generate"))
    main(parser.parse_args().mode)
