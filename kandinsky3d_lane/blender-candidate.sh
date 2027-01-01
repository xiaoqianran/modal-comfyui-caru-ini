#!/usr/bin/env bash
# Only this final renderer layer changes; keep all validated wheel layers.
set -euo pipefail
asset=blender-4.5.18-linux-x64.tar.xz
curl -fLsS --retry 2 --max-time 180 "https://download.blender.org/release/Blender4.5/$asset" -o "/tmp/$asset"
echo "1109ac2261edee8d1074283ddefc6f150a7590e1d6c73ac00144ce64cc81ffad  /tmp/$asset" | sha256sum -c -
tar -xJf "/tmp/$asset" -C /opt
rm "/tmp/$asset"
package_dir="$(python -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("kandinsky3d").origin).parent/"rendering")')"
python /opt/kandi-patch-blender.py "$package_dir"
# Confirm the real official Linux binary starts and exposes the needed
# render-settings API on CPU, without running a GPU compiler.
"/opt/blender-4.5.18-linux-x64/blender" -b --python-exit-code 1 --python-expr 'import bpy; assert bpy.app.version == (4,5,18); bpy.context.scene.render.use_persistent_data=True; assert hasattr(bpy.context.preferences.addons["cycles"].preferences,"refresh_devices"); assert "aov_name" in bpy.types.ShaderNodeOutputAOV.bl_rna.properties'
# The release must contain the supported architecture, not require a full
# source build on the paid GPU. Validate the actual bundled cubin file.
find /opt/blender-4.5.18-linux-x64 -type f -name '*sm_120*' | grep .
