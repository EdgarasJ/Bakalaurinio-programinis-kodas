from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import trimesh

from .blender_bridge import convert_with_blender_bridge, needs_blender_bridge
from .color_sampling import bake_texture_visuals_to_face_colors, has_texture_visuals


@dataclass(slots=True)
class LoadedMesh:
    mesh: trimesh.Trimesh
    source_path: Path


def load_combined_mesh(path: str | Path, blender_executable: str = "blender") -> LoadedMesh:
    source_path = Path(path).expanduser().resolve()
    if needs_blender_bridge(source_path):
        with tempfile.TemporaryDirectory(prefix="bakalaurinis-import-") as temp_dir:
            converted_path = Path(temp_dir) / f"{source_path.stem}.glb"
            convert_with_blender_bridge(source_path, converted_path, blender_executable=blender_executable)
            loaded = trimesh.load(converted_path, force="scene")
    else:
        loaded = trimesh.load(source_path, force="scene")

    if isinstance(loaded, trimesh.Trimesh):
        mesh = _preserve_texture_or_bake(loaded)
    else:
        geometries = tuple(loaded.geometry.values())
        if not geometries:
            raise ValueError(f"No geometry found in input file: {source_path}")
        baked = tuple(_preserve_texture_or_bake(_as_mesh(geometry)) for geometry in geometries)
        mesh = trimesh.util.concatenate(baked)

    mesh.remove_unreferenced_vertices()
    mesh.process(validate=True)
    return LoadedMesh(mesh=mesh, source_path=source_path)


def export_segments_scene(
    segments: list[trimesh.Trimesh],
    output_path: str | Path,
    blender_executable: str = "blender",
) -> Path:
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    scene = trimesh.Scene()
    for index, segment in enumerate(segments):
        scene.add_geometry(segment, geom_name=f"segment_{index:03d}", node_name=f"segment_{index:03d}")

    if needs_blender_bridge(destination):
        with tempfile.TemporaryDirectory(prefix="bakalaurinis-export-") as temp_dir:
            intermediate = Path(temp_dir) / f"{destination.stem}.glb"
            scene.export(intermediate)
            convert_with_blender_bridge(intermediate, destination, blender_executable=blender_executable)
    else:
        scene.export(destination)
    return destination


def _as_mesh(geometry: trimesh.Geometry) -> trimesh.Trimesh:
    if isinstance(geometry, trimesh.Trimesh):
        return geometry
    raise TypeError(f"Unsupported geometry type: {type(geometry)!r}")


def _preserve_texture_or_bake(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    prepared = mesh.copy()
    if has_texture_visuals(prepared):
        return prepared
    return bake_texture_visuals_to_face_colors(prepared)
