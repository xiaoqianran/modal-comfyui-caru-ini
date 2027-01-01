"""Pinned native image build fragments; extracted from SGLang acceptance.py.
No deployment/network side effects until caller creates a Modal image.
"""
import shlex
from wangp_runner import SOURCE

WHEELS=(
 "https://github.com/deepbeepmeep/kernels/releases/download/Flash2/flash_attn-2.8.3%2Bcu130torch2.10-cp311-cp311-linux_x86_64.whl#sha256=a90060d3a96a3f85852940af13522433867529ed66f047c25d1391aace3bb998",
 "https://github.com/deepbeepmeep/WGPKernels/releases/download/v1.9.0/wgpkernels-1.9.0%2Bcu130-py3-none-linux_x86_64.whl#sha256=c6e19fddb1db1f4e884acf07fd7a21cec55489655e2aa80f8d250f98e9b5e41f",
 "https://github.com/deepbeepmeep/SageGP/releases/download/v1.0.6/sagegp-1.0.6%2Bcu130torch2.10.0andhigher-cp310-abi3-linux_x86_64.whl#sha256=9ed4573a56e2a6d512b8c50db5e46022b9c14494e8c6e54c48291ce98618772c",
)
def image_commands(uv_backend="xatlas",shape_backend="pixal3d"):
    commands = [
      "git init /opt/wangp-src && cd /opt/wangp-src && git remote add origin https://github.com/deepbeepmeep/WanGP.git && "
      f"git fetch --depth 1 origin {SOURCE} && git checkout --detach FETCH_HEAD && test $(git rev-parse HEAD) = {SOURCE}",
      "uv pip install --system --only-binary=:all: --index-url https://download.pytorch.org/whl/cu130 torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0",
      "printf '%s\\n' 'torch==2.10.0' 'torchvision==0.25.0' 'torchaudio==2.10.0' 'triton==3.6.0' >/tmp/wangp-constraints.txt && "
      "uv pip install --system --constraint /tmp/wangp-constraints.txt -r /opt/wangp-src/requirements.txt",
      "uv pip install --system --no-deps --require-hashes " + " ".join(shlex.quote(wheel) for wheel in WHEELS),
      "uv pip check --system",
    ]
    if uv_backend=="sprint3d":
        from uv_atlas import install_command
        commands.append(install_command())
    if shape_backend=="vecshape":
        from vecshape_runner import install_commands
        commands.extend(install_commands())
    return commands
