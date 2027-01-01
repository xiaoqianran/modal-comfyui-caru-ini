"""Small SM89 overlay; keep validated SM120 layers byte-for-byte."""
from pathlib import Path
import sys

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"pinned source contract changed: {old}")
    return source.replace(old,new,1)

def sm89_build(source):
    source=replace_once(source,"TORCH_CUDA_ARCH_LIST=12.0","TORCH_CUDA_ARCH_LIST=8.9")
    return replace_once(source,'assert "sm120" in md.version','assert "sm89" in md.version')

def sm89_renderer(source):
    source=replace_once(source,'"RTX PRO 6000" in d.name','"L40S" in d.name')
    return replace_once(source,"Expected exactly one RTX PRO 6000 CUDA device","Expected exactly one L40S CUDA device")

if __name__=="__main__":
    mode,source,dest=sys.argv[1:]
    path=Path(source)
    result={"build":sm89_build,"renderer":sm89_renderer}[mode](path.read_text("utf-8"))
    Path(dest).write_text(result,encoding="utf-8")
