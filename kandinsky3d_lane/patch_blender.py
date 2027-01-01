"""Adapt the pinned Kandinsky renderer without changing its six-view math."""
from pathlib import Path
import sys


def _replace(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise RuntimeError(f"Upstream renderer changed: {old[:80]}")
    return text.replace(old, new, 1)


def patch_renderer(directory: Path) -> None:
    script = directory / "blender_six_view.py"
    bridge = directory / "blender.py"
    source = script.read_text(encoding="utf-8")
    source = _replace(source, "import sys", "import sys\nfrom time import perf_counter")
    # Blender 4.2 renamed the AOV output property. Writing the generic node
    # name on 4.5 silently produces all-zero normal and cosine render passes.
    source = _replace(source, "        output.name = name",
        '''        if hasattr(output, "aov_name"):
            output.aov_name = name
        else:
            output.name = name''')
    source = _replace(source, "    os.makedirs(output_dir, exist_ok=True)",
        '''    start = perf_counter()
    def event(stage, **fields):
        print(f"KANDI_RENDER stage={stage} elapsed_s={perf_counter()-start:.3f} " +
              " ".join(f"{key}={value}" for key,value in fields.items()), flush=True)
    event("start", blender=bpy.app.version_string, resolution=resolution)
    os.makedirs(output_dir, exist_ok=True)''')
    source = _replace(source, '    bpy.ops.wm.read_factory_settings(use_empty=True)',
        '    bpy.ops.wm.read_factory_settings(use_empty=True)\n    event("factory_ready")')
    source = _replace(source, '    bpy.ops.import_scene.gltf(filepath=mesh_path, merge_vertices=True)',
        '    bpy.ops.import_scene.gltf(filepath=mesh_path, merge_vertices=True)\n    event("mesh_imported")')
    source = _replace(source, '    scene.cycles.use_persistent_data = True', '    scene.render.use_persistent_data = True')
    source = _replace(source,
        '''    scene.cycles.device = "GPU"
    bpy.context.preferences.addons["cycles"].preferences.get_devices()
    bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "CUDA"''',
        '''    # Explicit CPU is for local pass-contract testing only. The paid
    # worker always supplies CUDA and never falls back to CPU or another GPU.
    backend = os.environ.get("KANDI_RENDER_DEVICE", "CUDA")
    event("device_discovery", backend=backend)
    if backend == "CPU":
        scene.cycles.device = "CPU"
        scene.render.threads_mode = "FIXED"
        scene.render.threads = 4
        event("device_ready", backend=backend)
    elif backend == "CUDA":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.refresh_devices()
        devices = list(prefs.devices)
        selected = [d for d in devices if d.type == "CUDA" and "RTX PRO 6000" in d.name]
        details = [(d.name,d.type,d.id) for d in devices]
        event("devices", devices=details)
        if len(selected) != 1:
            raise RuntimeError(f"Expected exactly one RTX PRO 6000 CUDA device, found {details}")
        chosen = selected[0].id
        for device in devices:
            device.use = device.type == "CUDA" and device.id == chosen
        if not selected[0].use or any(d.use for d in devices if d.id != chosen or d.type != "CUDA"):
            raise RuntimeError("Could not isolate the required CUDA device")
        scene.cycles.device = "GPU"
        event("device_ready", backend=backend, name=selected[0].name)
    else:
        raise ValueError(f"Unsupported Cycles backend: {backend}")''')
    # Blender 5.0 changed the compositor from Scene.node_tree to a
    # standalone node group and replaced File Output's base_path/file_slots.
    # Keep the same data flow, raw EXR format, and pass-name prefix.
    source = _replace(source,
        '''    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    render_layers = tree.nodes.new("CompositorNodeRLayers")''',
        '''    # Blender 5.3 defaults to GPU compositing. Keep this small four-pass
    # EXR compositing step on CPU (legacy behavior) so headless CUDA Cycles
    # does not also require a separate graphics rendering context.
    if hasattr(scene.render, "compositor_device"):
        scene.render.compositor_device = "CPU"
    event("compositor_ready", backend="CPU")
    scene.use_nodes = True
    if hasattr(scene, "node_tree"):
        tree = scene.node_tree
        tree.nodes.clear()
        render_layers = tree.nodes.new("CompositorNodeRLayers")
    else:
        tree = bpy.data.node_groups.new("KandinskyConditioningCompositor", "CompositorNodeTree")
        scene.compositing_node_group = tree
        render_layers = tree.nodes.new("CompositorNodeRLayers")
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        output = tree.nodes.new("NodeGroupOutput")
        tree.links.new(render_layers.outputs["Image"],output.inputs["Image"])''')
    source = _replace(source,
        '''        node.base_path = output_dir
        node.label = pass_name
        node.file_slots[0].path = f"view_{pass_name}_"''',
        '''        node.label = pass_name
        if hasattr(node, "file_slots"):
            node.base_path = output_dir
            node.file_slots[0].path = f"view_{pass_name}_"
        else:
            node.directory = output_dir
            node.file_name = f"view_{pass_name}_"
            node.file_output_items.new("RGBA", "Image")
            if hasattr(node.format, "media_type"):
                node.format.media_type = "IMAGE"''')
    source = _replace(source,
        '            node.file_slots[0].path = f"view_{index:03d}_{pass_name}_"',
        '''            if hasattr(node, "file_slots"):
                node.file_slots[0].path = f"view_{index:03d}_{pass_name}_"
            else:
                node.file_name = f"view_{index:03d}_{pass_name}_"''')
    source = _replace(source, '        bpy.ops.render.render(write_still=True)',
        '        event("render_start", view=index)\n        bpy.ops.render.render(write_still=True)\n        event("render_done", view=index)')
    source = _replace(source, '                 world_to_camera=matrix)',
        '                 world_to_camera=matrix)\n        event("passes_done", view=index)\n    event("complete", views=6)')
    # Do not change upstream pass precision or view order during migration.
    script.write_text(source, encoding="utf-8")
    source = bridge.read_text(encoding="utf-8")
    old = '    missing = [channel for channel in channels if channel not in available]'
    source = _replace(source, old,
        '''    if channels == ("X", "Y", "Z") and not set(channels) <= set(available) and {"R","G","B"} <= set(available):
        channels = ("R","G","B")
''' + old)
    source = _replace(source,
        '''    command = [executable, "--background", "--python", str(script), "--",''',
        '''    command = [executable, "--background", "--python-exit-code", "1", "--python", str(script), "--",''')
    # Match the indented upstream line exactly while enabling explicit Python
    # failure exit status from Blender.
    bridge.write_text(source, encoding="utf-8")


if __name__ == "__main__":
    patch_renderer(Path(sys.argv[1]))
