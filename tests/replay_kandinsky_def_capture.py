"""Replay one immutable capture with pinned upstream CPU modules (no Modal/GPU)."""
import argparse
import json
import os
from pathlib import Path
import tempfile

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--capture",type=Path,required=True)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    import torch
    from probe_kandinsky_cpu_overlap import setup_source
    from kandinsky3d_lane.def_replay import replay
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix="def-replay-") as tmp:
        _,projection=setup_source(a.upstream,Path(tmp))
        report=replay(a.capture,projection)
    a.out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    if not report["pass"]:raise SystemExit(1)

if __name__=="__main__":main()
