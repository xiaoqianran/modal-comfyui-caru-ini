#!/usr/bin/env bash
# CPU image layer: build the two absent native wheels for SM120, not the build host.
set -euo pipefail
src=/opt/Kandinsky3D
comfy=/opt/ComfyUI
pin() { git init -q "$2"; git -C "$2" fetch --quiet --depth 1 "$1" "$3"; git -C "$2" checkout --quiet --detach FETCH_HEAD; test "$(git -C "$2" rev-parse HEAD)" = "$3"; }
case "$1" in
sources)
 pin https://github.com/ai-forever/Kandinsky3D "$src" 9e93523d15308afc4dfe6a247b8640a82958b531
 pin https://github.com/Comfy-Org/ComfyUI "$comfy" 7eab59be245c66aeed421b7999020c748e44399a
 pin https://github.com/JeffreyXiang/FlexGEMM /opt/FlexGEMM b1965ad0ae4bc8488d13b5280afb54439ce27359
 ;;
deps)
 python -m pip install --disable-pip-version-check --only-binary=:all: --no-deps --require-hashes -r /opt/kandi-linux.lock
 ;;
flex|ops|package)
 # Modal's Python is built with clang++, missing from the CUDA base. The nvcc
 # object compile succeeded on SM120, but setuptools inherited clang++ at link.
 # Explicitly select the GCC toolchain (including the C++ shared linker).
 export CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++
 export LDSHARED="/usr/bin/gcc -shared" LDCXXSHARED="/usr/bin/g++ -shared"
 export PIP_DISABLE_PIP_VERSION_CHECK=1 TORCH_CUDA_ARCH_LIST=12.0 BUILD_TARGET=cuda CUDA_HOME=/usr/local/cuda MAX_JOBS=4
 test -x "$CC"; test -x "$CXX"
 mkdir -p /opt/kandi-wheels
 case "$1" in
  flex) component=/opt/FlexGEMM ;;
  ops) component="$src/kandinsky3d/ops" ;;
  package) component="$src/kandinsky3d" ;;
 esac
 # A failed build must not continue compiling the other independent package.
 python -m pip wheel -v --no-build-isolation --no-deps -w /opt/kandi-wheels "$component"
 ;;
install)
 python -m pip install --no-deps /opt/kandi-wheels/*.whl
 (cd /opt/kandi-wheels && sha256sum *.whl > SHA256SUMS)
 python -m pip check
 python -c 'import glob, importlib.metadata as md, torch; assert torch.version.cuda == "12.8"; assert "sm120" in md.version("kandinsky3d-ops"); assert all(glob.glob(str(md.distribution("kandinsky3d-ops").locate_file(n)) + "*.so") for n in ("libmesh","libsparse","librope","librepair_ops"))'
 # Keep pinned official geometry nodes available to the normal ComfyUI graph.
 mkdir -p "$comfy/custom_nodes/ComfyUI-Kandinsky3D"
 cp -r "$src/comfyui/." "$comfy/custom_nodes/ComfyUI-Kandinsky3D/"
 ;;
blender)
 asset=blender-4.1.1-linux-x64.tar.xz
 curl -fLsS --retry 2 --max-time 180 "https://download.blender.org/release/Blender4.1/$asset" -o "/tmp/$asset"
 echo "ab2ea3fe991601a5e6bd2cda786ecaa919c0b39e0550e59978b5d40270c260d3  /tmp/$asset" | sha256sum -c -
 tar -xJf "/tmp/$asset" -C /opt; rm "/tmp/$asset"
 python - <<'PY'
import importlib.util
from pathlib import Path
# Upstream 9e93523 writes a non-existent Cycles RNA property (Blender 4.1.1).
p=Path(importlib.util.find_spec("kandinsky3d").origin).parent/"rendering/blender_six_view.py"
s=p.read_text()
old="scene.cycles.use_persistent_data = True"
assert s.count(old)==1, "upstream changed: review the Blender 4.1.1 compatibility patch"
p.write_text(s.replace(old, "scene.render.use_persistent_data = True"))
# The compositor writes OPEN_EXR RGBA. Older files may instead contain vector X/Y/Z.
q=p.with_name("blender.py")
s=q.read_text()
old='    missing = [channel for channel in channels if channel not in available]'
assert s.count(old)==1, "review the six-view EXR channel mapping"
q.write_text(s.replace(old, '    if channels == ("X", "Y", "Z") and not set(channels) <= set(available) and {"R","G","B"} <= set(available):\n        channels = ("R","G","B")\n'+old))
PY
 /opt/blender-4.1.1-linux-x64/blender -b --python-exit-code 1 --python-expr 'import bpy; assert bpy.app.version == (4,1,1); bpy.context.scene.render.use_persistent_data=True'
 ;;
*) exit 2 ;;
esac
