"""Private, revision-pinned Volume snapshots. Only CPU preparation holds an HF token."""
import hashlib
import json
import os
from pathlib import Path
from .contracts import LOCK, MODES, verify_file

ROOT = Path("/data/kandinsky3d")
STORE = "kandinsky3d-store-v2"


def directory(name):
    model=LOCK[name]
    return ROOT/"weights"/name/model["revision"]


def receipt(name):
    return hashlib.sha256(json.dumps(LOCK[name],sort_keys=True).encode()).hexdigest()


def require_ready(mode):
    for name in MODES[mode]:
        dest=directory(name)
        if (dest/".verified").read_text() != receipt(name):
            raise ValueError(f"not CPU-verified: {name}")
        for f in LOCK[name]["files"]:
            verify_file(dest/f["path"],f,full=False)


def prepare(mode, commit):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url, snapshot_download
    token=os.environ.get("HF_TOKEN")
    # Check the gated encoder first, BEFORE public weights are transferred.
    if "dino" in MODES[mode]:
        d=LOCK["dino"]
        get_hf_file_metadata(hf_hub_url(d["id"],"model.safetensors",revision=d["revision"]),token=token)
    for name in MODES[mode]:
        spec=LOCK[name]
        dest=directory(name)
        snapshot_download(spec["id"],revision=spec["revision"],local_dir=str(dest),
                          allow_patterns=[f["path"] for f in spec["files"]],max_workers=4,token=token)
        for f in spec["files"]:
            verify_file(dest/f["path"],f)
        marker=dest/".verified"
        import uuid
        tmp=marker.with_name(".verified-"+uuid.uuid4().hex)
        tmp.write_text(receipt(name))
        tmp.replace(marker)
        commit()
    require_ready(mode)
