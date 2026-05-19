import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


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
        raise ValueError(f"Unsupported render import format: {suffix}")


def _scene_meshes():
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def _apply_sidecar_texture(source: Path) -> None:
    texture_path = _find_sidecar_texture(source)
    sidecar_image = bpy.data.images.load(str(texture_path), check_existing=True) if texture_path is not None else None
    materials_by_image: dict[str, bpy.types.Material] = {}

    for obj in [mesh for mesh in _scene_meshes() if mesh.data.uv_layers]:
        image = _first_material_image(obj) or sidecar_image
        if image is None:
            continue
        material = materials_by_image.get(image.name)
        if material is None:
            material = _create_emission_texture_material(image)
            materials_by_image[image.name] = material
        obj.data.materials.clear()
        obj.data.materials.append(material)


def _first_material_image(obj) -> bpy.types.Image | None:
    for material in obj.data.materials:
        if material is None or not material.use_nodes:
            continue
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                return node.image
    return None


def _create_emission_texture_material(image) -> bpy.types.Material:
    material = bpy.data.materials.new(name=f"{image.name}_ai_flat")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    for node in list(nodes):
        nodes.remove(node)
    texture = nodes.new(type="ShaderNodeTexImage")
    texture.image = image
    emission = nodes.new(type="ShaderNodeEmission")
    output = nodes.new(type="ShaderNodeOutputMaterial")
    emission.inputs["Strength"].default_value = 1.0
    links.new(texture.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def _find_sidecar_texture(source: Path) -> Path | None:
    candidates = [
        source.with_suffix(".jpg"),
        source.with_suffix(".jpeg"),
        source.with_suffix(".png"),
        source.with_suffix(".JPG"),
        source.with_suffix(".JPEG"),
        source.with_suffix(".PNG"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _world_bounds() -> tuple[Vector, Vector]:
    meshes = _scene_meshes()
    corners: list[Vector] = []
    for obj in meshes:
        corners.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
    if not corners:
        raise RuntimeError("No mesh objects found for rendering.")
    min_corner = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    max_corner = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    return min_corner, max_corner


def _configure_renderer(mode: str) -> dict[str, list[int]]:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.film_transparent = False
    scene.render.dither_intensity = 0.0
    scene.eevee.taa_render_samples = 1 if mode in {"segment_ids", "face_ids"} else 8
    scene.world.color = (0.78, 0.78, 0.78)
    if hasattr(scene.eevee, "use_gtao"):
        scene.eevee.use_gtao = True
    if hasattr(scene.eevee, "gtao_distance"):
        scene.eevee.gtao_distance = 3.0
    if hasattr(scene.eevee, "gtao_factor"):
        scene.eevee.gtao_factor = 0.8
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    color_map: dict[str, list[int]] = {}
    if mode == "face_ids":
        _apply_face_id_materials()
        return color_map

    if mode != "segment_ids":
        return color_map

    for obj in _scene_meshes():
        material = bpy.data.materials.new(name=f"{obj.name}_id")
        material.use_nodes = True
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        for node in list(nodes):
            nodes.remove(node)
        emission = nodes.new(type="ShaderNodeEmission")
        output = nodes.new(type="ShaderNodeOutputMaterial")
        links.new(emission.outputs["Emission"], output.inputs["Surface"])

        try:
            index = int(obj.name.split("_")[-1])
        except ValueError:
            index = len(color_map)
        rgb = [(index >> 16) & 255, (index >> 8) & 255, index & 255]
        emission.inputs["Color"].default_value = (
            _srgb_byte_to_scene_linear(rgb[0]),
            _srgb_byte_to_scene_linear(rgb[1]),
            _srgb_byte_to_scene_linear(rgb[2]),
            1.0,
        )
        emission.inputs["Strength"].default_value = 1.0
        obj.data.materials.clear()
        obj.data.materials.append(material)
        color_map[obj.name] = rgb
    return color_map


def _apply_face_id_materials() -> None:
    face_index = 0
    for obj in _scene_meshes():
        mesh = obj.data
        mesh.materials.clear()
        color_attribute_name = "FaceID"
        if color_attribute_name in mesh.color_attributes:
            color_attribute = mesh.color_attributes[color_attribute_name]
        else:
            color_attribute = mesh.color_attributes.new(name=color_attribute_name, type="BYTE_COLOR", domain="CORNER")

        for polygon in mesh.polygons:
            encoded = face_index + 1
            rgb = ((encoded >> 16) & 255, (encoded >> 8) & 255, encoded & 255)
            color = (
                _srgb_byte_to_scene_linear(rgb[0]),
                _srgb_byte_to_scene_linear(rgb[1]),
                _srgb_byte_to_scene_linear(rgb[2]),
                1.0,
            )
            for loop_index in polygon.loop_indices:
                color_attribute.data[loop_index].color = color
            face_index += 1

        material = bpy.data.materials.new(name=f"{obj.name}_face_ids")
        material.use_nodes = True
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        for node in list(nodes):
            nodes.remove(node)
        attribute = nodes.new(type="ShaderNodeAttribute")
        attribute.attribute_name = color_attribute_name
        emission = nodes.new(type="ShaderNodeEmission")
        output = nodes.new(type="ShaderNodeOutputMaterial")
        emission.inputs["Strength"].default_value = 1.0
        links.new(attribute.outputs["Color"], emission.inputs["Color"])
        links.new(emission.outputs["Emission"], output.inputs["Surface"])
        mesh.materials.append(material)


def _srgb_byte_to_scene_linear(value: int) -> float:
    srgb = max(0.0, min(1.0, float(value) / 255.0))
    if srgb <= 0.04045:
        return srgb / 12.92
    return ((srgb + 0.055) / 1.055) ** 2.4


def _ensure_light(center: Vector, radius: float) -> None:
    light_data = bpy.data.lights.new(name="PortableSun", type="SUN")
    light_obj = bpy.data.objects.new(name="PortableSun", object_data=light_data)
    bpy.context.scene.collection.objects.link(light_obj)
    light_obj.location = center + Vector((radius, radius, radius))
    light_obj.rotation_euler = (math.radians(45.0), 0.0, math.radians(45.0))
    light_data.energy = 3.5

    area_data = bpy.data.lights.new(name="PortableSoftbox", type="AREA")
    area_obj = bpy.data.objects.new(name="PortableSoftbox", object_data=area_data)
    bpy.context.scene.collection.objects.link(area_obj)
    area_obj.location = center + Vector((0.0, -radius * 0.7, radius * 0.8))
    _look_at(area_obj, center)
    area_data.energy = 450.0
    area_data.size = max(radius * 0.7, 1.0)


def _look_at(camera_obj, target: Vector) -> None:
    direction = target - camera_obj.location
    rotation = direction.to_track_quat("-Z", "Y")
    camera_obj.rotation_euler = rotation.to_euler()


def _render_views(output_dir: Path, mode: str, view_count: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    min_corner, max_corner = _world_bounds()
    center = (min_corner + max_corner) * 0.5
    extent = max_corner - min_corner
    radius = max(extent.length * 0.85, 2.0)

    camera_data = bpy.data.cameras.new(name="PortableCamera")
    camera = bpy.data.objects.new("PortableCamera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    camera_data.lens = 45

    if mode not in {"segment_ids", "face_ids"}:
        _ensure_light(center, radius)

    metadata: list[dict[str, object]] = []
    elevations = [-0.08, 0.18, 0.45, 0.75]
    distance_scales = [0.72, 1.0, 1.28]
    ring_count = len(elevations) * len(distance_scales)
    horizontal_steps = max(4, math.ceil(view_count / ring_count))
    rendered = 0
    for elevation in elevations:
        for distance_scale in distance_scales:
            for step in range(horizontal_steps):
                if rendered >= view_count:
                    break
                angle = (2.0 * math.pi * step) / horizontal_steps
                view_radius = radius * distance_scale
                camera.location = center + Vector(
                    (
                        math.cos(angle) * view_radius,
                        math.sin(angle) * view_radius,
                        radius * elevation,
                    )
                )
                _look_at(camera, center)
                filename = f"view_{rendered:03d}.png"
                bpy.context.scene.render.filepath = str(output_dir / filename)
                bpy.ops.render.render(write_still=True)
                metadata.append(
                    {
                        "file": filename,
                        "location": [float(v) for v in camera.location],
                        "rotation_euler": [float(v) for v in camera.rotation_euler],
                        "distance_scale": float(distance_scale),
                        "elevation": float(elevation),
                    }
                )
                rendered += 1
            if rendered >= view_count:
                break
        if rendered >= view_count:
            break

    (output_dir / "views.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _export_render_mesh(output_dir: Path) -> None:
    destination = output_dir / "render_mesh.glb"
    bpy.ops.export_scene.gltf(filepath=str(destination), export_format="GLB")


def main() -> None:
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Expected Blender arguments after '--'")
    args = argv[argv.index("--") + 1 :]
    if len(args) != 4:
        raise SystemExit("Usage: blender --background --python blender_render_views.py -- <source> <output_dir> <mode> <view_count>")

    source = Path(args[0]).expanduser().resolve()
    output_dir = Path(args[1]).expanduser().resolve()
    mode = str(args[2]).strip().lower()
    view_count = int(args[3])

    _clear_scene()
    _import_model(source)
    if mode == "textured":
        _apply_sidecar_texture(source)
    color_map = _configure_renderer(mode)
    _render_views(output_dir, mode, view_count)

    if mode == "segment_ids":
        (output_dir / "segment_colors.json").write_text(json.dumps(color_map, indent=2), encoding="utf-8")
    if mode in {"textured", "face_ids"}:
        _export_render_mesh(output_dir)


if __name__ == "__main__":
    main()
