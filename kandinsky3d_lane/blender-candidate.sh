#!/usr/bin/env bash
# Only this final renderer layer changes; keep all validated wheel layers.
set -euo pipefail
asset=blender-5.3.1-linux-x64.tar.xz
curl -fLsS --retry 2 --max-time 180 "https://download.blender.org/release/Blender5.3/$asset" -o "/tmp/$asset"
echo "32949925325bb85ee4273ea4c05841aa7abad81c5549c1543409f6824bc182fe  /tmp/$asset" | sha256sum -c -
tar -xJf "/tmp/$asset" -C /opt
rm "/tmp/$asset"
package_dir="$(python -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("kandinsky3d").origin).parent/"rendering")')"
python /opt/kandi-patch-blender.py "$package_dir"
# Confirm the real official Linux binary starts and exposes the needed
# render-settings API on CPU, without running a GPU compiler.
"/opt/blender-5.3.1-linux-x64/blender" -b --python-exit-code 1 --python-expr 'import bpy; assert bpy.app.version == (5,3,1); bpy.context.scene.render.use_persistent_data=True; assert hasattr(bpy.context.preferences.addons["cycles"].preferences,"refresh_devices"); assert "aov_name" in bpy.types.ShaderNodeOutputAOV.bl_rna.properties; assert hasattr(bpy.context.scene,"compositing_node_group"); assert "file_output_items" in bpy.types.CompositorNodeOutputFile.bl_rna.properties'
# The release must contain the supported architecture, not require a full
# source build on the paid GPU. Validate the actual bundled cubin file.
find /opt/blender-5.3.1-linux-x64 -type f -name 'kernel_sm_120.cubin*' | grep .
