import sys
from pathlib import Path

import bpy


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for data_collection in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.cameras, bpy.data.lights):
        for item in list(data_collection):
            if item.users == 0:
                data_collection.remove(item)


def _import_model(source: Path) -> None:
    suffix = source.suffix.lower()
    if suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(source))
    elif suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(source))
    elif suffix == ".obj":
        bpy.ops.wm.obj_import(filepath=str(source))
    elif suffix == ".ply":
        bpy.ops.wm.ply_import(filepath=str(source))
    elif suffix == ".stl":
        bpy.ops.wm.stl_import(filepath=str(source))
    else:
        raise ValueError(f"Unsupported import format for Blender bridge: {suffix}")


def _export_model(destination: Path) -> None:
    suffix = destination.suffix.lower()
    if suffix == ".fbx":
        bpy.ops.export_scene.fbx(filepath=str(destination), path_mode="COPY", embed_textures=False)
    elif suffix == ".glb":
        bpy.ops.export_scene.gltf(filepath=str(destination), export_format="GLB")
    elif suffix == ".gltf":
        bpy.ops.export_scene.gltf(filepath=str(destination), export_format="GLTF_SEPARATE")
    elif suffix == ".obj":
        bpy.ops.wm.obj_export(filepath=str(destination), export_materials=True)
    else:
        raise ValueError(f"Unsupported export format for Blender bridge: {suffix}")


def main() -> None:
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Expected Blender arguments after '--'")

    args = argv[argv.index("--") + 1 :]
    if len(args) != 2:
        raise SystemExit("Usage: blender --background --python blender_convert_script.py -- <source> <destination>")

    source = Path(args[0]).expanduser().resolve()
    destination = Path(args[1]).expanduser().resolve()

    _clear_scene()
    _import_model(source)
    _export_model(destination)


if __name__ == "__main__":
    main()
