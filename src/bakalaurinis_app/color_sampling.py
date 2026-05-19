from __future__ import annotations

import numpy as np
import trimesh


def bake_texture_visuals_to_face_colors(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    baked = mesh.copy()
    face_colors = extract_face_colors(baked)
    if face_colors is None:
        return baked

    rgba = np.concatenate(
        (np.clip(face_colors * 255.0, 0, 255).astype(np.uint8), np.full((len(face_colors), 1), 255, dtype=np.uint8)),
        axis=1,
    )
    baked.visual = trimesh.visual.ColorVisuals(mesh=baked, face_colors=rgba)
    return baked


def has_texture_visuals(mesh: trimesh.Trimesh) -> bool:
    visual = getattr(mesh, "visual", None)
    uv = getattr(visual, "uv", None)
    material = getattr(visual, "material", None)
    return bool(
        visual is not None
        and getattr(visual, "kind", None) == "texture"
        and uv is not None
        and len(np.asarray(uv)) == len(mesh.vertices)
        and material is not None
    )


def extract_face_colors(mesh: trimesh.Trimesh) -> np.ndarray | None:
    textured = _sample_face_colors_from_texture(mesh)
    if textured is not None:
        return textured

    visual = mesh.visual
    face_colors = getattr(visual, "face_colors", None)
    if face_colors is not None and len(face_colors) == len(mesh.faces):
        return np.asarray(face_colors[:, :3], dtype=np.float64) / 255.0

    vertex_colors = getattr(visual, "vertex_colors", None)
    if vertex_colors is not None and len(vertex_colors) == len(mesh.vertices):
        rgb = np.asarray(vertex_colors[:, :3], dtype=np.float64) / 255.0
        return rgb[np.asarray(mesh.faces)].mean(axis=1)

    return None


def extract_texture_edge_differences(mesh: trimesh.Trimesh, adjacency: np.ndarray) -> np.ndarray | None:
    visual = getattr(mesh, "visual", None)
    if not has_texture_visuals(mesh) or len(adjacency) == 0:
        return None

    uv = np.asarray(visual.uv, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    material = visual.material
    edge_samples: list[np.ndarray] = []

    sample_positions = np.asarray([0.2, 0.5, 0.8], dtype=np.float64)
    inward = 0.08

    for left_face_index, right_face_index in adjacency:
        left_vertices = faces[left_face_index]
        right_vertices = faces[right_face_index]
        shared = np.intersect1d(left_vertices, right_vertices, assume_unique=False)
        if len(shared) != 2:
            edge_samples.append(np.zeros(3, dtype=np.float64))
            edge_samples.append(np.zeros(3, dtype=np.float64))
            continue

        left_apex = int(left_vertices[np.isin(left_vertices, shared, invert=True)][0])
        right_apex = int(right_vertices[np.isin(right_vertices, shared, invert=True)][0])
        shared_uv = uv[shared]
        left_apex_uv = uv[left_apex]
        right_apex_uv = uv[right_apex]

        for position in sample_positions:
            edge_uv = ((1.0 - position) * shared_uv[0]) + (position * shared_uv[1])
            left_sample = (edge_uv * (1.0 - inward)) + (left_apex_uv * inward)
            right_sample = (edge_uv * (1.0 - inward)) + (right_apex_uv * inward)
            edge_samples.append(left_sample)
            edge_samples.append(right_sample)

    if not edge_samples:
        return None

    sample_uv = np.asarray(edge_samples, dtype=np.float64)
    try:
        sampled = material.to_color(sample_uv)
    except BaseException:
        return None
    if sampled is None:
        return None

    sampled = np.asarray(sampled, dtype=np.float64)
    if sampled.ndim != 2 or sampled.shape[1] < 3:
        return None
    sampled_rgb = sampled[:, :3].reshape(len(adjacency), len(sample_positions), 2, 3) / 255.0
    deltas = np.linalg.norm(sampled_rgb[:, :, 0, :] - sampled_rgb[:, :, 1, :], axis=2)
    return np.clip(deltas.mean(axis=1), 0.0, np.sqrt(3.0))


def _sample_face_colors_from_texture(mesh: trimesh.Trimesh) -> np.ndarray | None:
    visual = getattr(mesh, "visual", None)
    if visual is None or getattr(visual, "kind", None) != "texture":
        return None

    uv = np.asarray(getattr(visual, "uv", None))
    material = getattr(visual, "material", None)
    if uv.size == 0 or material is None or len(uv) != len(mesh.vertices):
        return None

    face_uv = uv[np.asarray(mesh.faces)]
    barycentric_samples = np.asarray(
        [
            [1 / 3, 1 / 3, 1 / 3],
            [0.6, 0.2, 0.2],
            [0.2, 0.6, 0.2],
            [0.2, 0.2, 0.6],
        ],
        dtype=np.float64,
    )
    sample_uv = np.einsum("sv,fvd->fsd", barycentric_samples, face_uv).reshape(-1, 2)

    try:
        sampled = material.to_color(sample_uv)
    except BaseException:
        return None

    if sampled is None:
        return None

    sampled = np.asarray(sampled, dtype=np.float64)
    if sampled.ndim != 2 or sampled.shape[1] < 3:
        return None

    sampled = sampled[:, :3].reshape(len(mesh.faces), len(barycentric_samples), 3)
    return np.clip(sampled.mean(axis=1) / 255.0, 0.0, 1.0)
