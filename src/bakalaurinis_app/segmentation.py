from __future__ import annotations

from dataclasses import dataclass
import heapq
from itertools import count

import networkx as nx
import numpy as np
from scipy import ndimage
import trimesh

from .color_sampling import extract_face_colors, extract_texture_edge_differences


@dataclass(slots=True)
class SegmentationConfig:
    angle_threshold_degrees: float = 15.0
    color_threshold: float = 0.25
    geometry_weight: float = 0.65
    color_weight: float = 0.35
    combined_threshold: float = 0.55
    min_segment_faces: int = 300
    coarse_target_segments: int = 6
    coarse_cluster_count: int = 8
    coarse_min_region_faces: int = 300
    coarse_trigger_ratio: float = 0.82
    proxy_smoothing_iterations: int = 10
    proxy_smoothing_lambda: float = 0.18
    plane_normal_threshold: float = 0.94
    plane_min_area_ratio: float = 0.001
    plane_height_ratio: float = 0.02
    plane_interior_ratio: float = 0.12
    object_contact_ratio_max: float = 0.18
    object_min_faces: int = 250
    max_object_segments_per_plane: int = 4
    projection_cell_ratio: float = 0.035
    candidate_keep_threshold: float = 0.42
    conservative_threshold_scale: float = 0.08
    conservative_max_segments: int = 18


@dataclass(slots=True)
class SegmentationResult:
    segments: list[trimesh.Trimesh]
    face_labels: np.ndarray
    boundary_scores: np.ndarray


def segment_mesh(mesh: trimesh.Trimesh, config: SegmentationConfig | None = None) -> SegmentationResult:
    config = config or SegmentationConfig()
    original = _prepare_mesh(mesh)
    analysis = _build_analysis_mesh(original, config)

    topology_graph = nx.Graph()
    topology_graph.add_nodes_from(range(len(original.faces)))
    topology_graph.add_edges_from((int(a), int(b)) for a, b in np.asarray(original.face_adjacency, dtype=np.int64))
    face_components = [np.fromiter(component, dtype=np.int64) for component in nx.connected_components(topology_graph)]

    if len(face_components) > 1:
        all_labels = np.full(len(original.faces), -1, dtype=np.int32)
        all_boundary_scores: list[np.ndarray] = []
        label_offset = 0

        for face_component in face_components:
            original_submesh = original.submesh([face_component], append=True, repair=True)
            analysis_submesh = analysis.submesh([face_component], append=True, repair=True)
            component_result = _segment_connected_component_with_fallback(original_submesh, analysis_submesh, config)
            all_labels[face_component] = component_result.face_labels + label_offset
            all_boundary_scores.append(component_result.boundary_scores)
            label_offset += len(component_result.segments)

        all_labels = _merge_small_labels_by_centroid(original, all_labels, config.min_segment_faces)
        return SegmentationResult(
            segments=_meshes_from_labels(original, all_labels),
            face_labels=all_labels,
            boundary_scores=np.concatenate(all_boundary_scores) if all_boundary_scores else np.zeros(0, dtype=np.float64),
        )

    return _segment_connected_component_with_fallback(original, analysis, config)


def _prepare_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    prepared = mesh.copy()
    prepared.remove_unreferenced_vertices()
    prepared.process(validate=True)
    return prepared


def _build_analysis_mesh(mesh: trimesh.Trimesh, config: SegmentationConfig) -> trimesh.Trimesh:
    analysis = mesh.copy()
    analysis.remove_unreferenced_vertices()
    analysis.process(validate=True)

    if config.proxy_smoothing_iterations <= 0:
        return analysis

    try:
        trimesh.smoothing.filter_taubin(
            analysis,
            lamb=float(config.proxy_smoothing_lambda),
            nu=-0.53,
            iterations=int(config.proxy_smoothing_iterations),
        )
        analysis.remove_unreferenced_vertices()
        analysis.process(validate=True)
    except BaseException:
        return mesh.copy()
    return analysis


def _segment_connected_component_with_fallback(
    original_mesh: trimesh.Trimesh,
    analysis_mesh: trimesh.Trimesh,
    config: SegmentationConfig,
) -> SegmentationResult:
    primary_result = _segment_connected_component(original_mesh, analysis_mesh, config)
    if len(np.unique(primary_result.face_labels)) >= max(config.coarse_target_segments * 3, 18):
        regrouped_result = _regroup_oversegmented_labels(original_mesh, analysis_mesh, primary_result, config)
        if regrouped_result is not None:
            return regrouped_result
    if _should_use_coarse_fallback(primary_result.face_labels, config.coarse_target_segments, config.coarse_trigger_ratio):
        plane_result = _plane_aware_segment_connected_component(original_mesh, analysis_mesh, config, primary_result.face_labels)
        if plane_result is not None:
            return plane_result
        return _coarse_segment_connected_component(original_mesh, analysis_mesh, config)
    return primary_result


def _segment_connected_component(
    original_mesh: trimesh.Trimesh,
    analysis_mesh: trimesh.Trimesh,
    config: SegmentationConfig,
) -> SegmentationResult:
    adjacency = np.asarray(analysis_mesh.face_adjacency, dtype=np.int64)
    if adjacency.size == 0:
        return SegmentationResult(
            segments=[original_mesh],
            face_labels=np.zeros(len(original_mesh.faces), dtype=np.int32),
            boundary_scores=np.zeros(0, dtype=np.float64),
        )

    geometry_scores = _geometry_scores(analysis_mesh, adjacency, config.angle_threshold_degrees)
    color_scores = _color_scores(analysis_mesh, adjacency, config.color_threshold)
    boundary_scores = (geometry_scores * config.geometry_weight) + (color_scores * config.color_weight)

    keep_mask = boundary_scores < config.combined_threshold
    graph = nx.Graph()
    graph.add_nodes_from(range(len(analysis_mesh.faces)))
    graph.add_edges_from((int(a), int(b)) for a, b in adjacency[keep_mask])

    labels = np.full(len(analysis_mesh.faces), -1, dtype=np.int32)
    for label, faces in enumerate(nx.connected_components(graph)):
        labels[np.fromiter(faces, dtype=np.int64)] = label

    labels = _merge_small_segments(original_mesh, labels, adjacency, boundary_scores, config.min_segment_faces)
    labels = _merge_similar_adjacent_segments(analysis_mesh, labels, adjacency, boundary_scores, config)
    return SegmentationResult(
        segments=_meshes_from_labels(original_mesh, labels),
        face_labels=labels,
        boundary_scores=boundary_scores,
    )


def _plane_aware_segment_connected_component(
    original_mesh: trimesh.Trimesh,
    analysis_mesh: trimesh.Trimesh,
    config: SegmentationConfig,
    primary_labels: np.ndarray,
) -> SegmentationResult | None:
    if len(analysis_mesh.faces) < max(5000, config.object_min_faces * 4):
        return None

    adjacency = np.asarray(analysis_mesh.face_adjacency, dtype=np.int64)
    if adjacency.size == 0:
        return None

    centers = analysis_mesh.triangles_center
    normals = np.asarray(analysis_mesh.face_normals, dtype=np.float64)
    areas = np.asarray(analysis_mesh.area_faces, dtype=np.float64)
    face_colors = extract_face_colors(analysis_mesh)
    if face_colors is None:
        face_colors = np.zeros((len(analysis_mesh.faces), 3), dtype=np.float64)

    boundary_scores = (
        _geometry_scores(analysis_mesh, adjacency, config.angle_threshold_degrees) * config.geometry_weight
        + _color_scores(analysis_mesh, adjacency, config.color_threshold) * config.color_weight
    )
    scene_scale = float(np.max(analysis_mesh.extents))
    if scene_scale <= 1e-6:
        return None

    plane_candidates = _detect_support_planes(
        centers=centers,
        normals=normals,
        areas=areas,
        adjacency=adjacency,
        config=config,
        scene_scale=scene_scale,
    )
    if not plane_candidates:
        return None

    selected_regions: list[np.ndarray] = []
    occupied = np.zeros(len(analysis_mesh.faces), dtype=bool)
    max_object_segments = max(config.coarse_target_segments - 1, 1)

    for plane_faces, plane_normal in plane_candidates:
        plane_regions = _extract_regions_above_plane(
            centers=centers,
            normals=normals,
            face_colors=face_colors,
            areas=areas,
            adjacency=adjacency,
            boundary_scores=boundary_scores,
            plane_faces=plane_faces,
            plane_normal=plane_normal,
            scene_scale=scene_scale,
            config=config,
        )
        for region in plane_regions:
            if np.mean(occupied[region]) > 0.25:
                continue
            selected_regions.append(region)
            occupied[region] = True
            if len(selected_regions) >= max_object_segments:
                break
        if len(selected_regions) >= max_object_segments:
            break

    if not selected_regions:
        return None

    labels = np.full(len(analysis_mesh.faces), -1, dtype=np.int32)
    next_label = 0

    for region in selected_regions:
        labels[region] = next_label
        next_label += 1

    residual_faces = np.flatnonzero(labels < 0)
    remaining_target_segments = max(config.coarse_target_segments - len(selected_regions), 1)
    support_regions = _support_regions_from_plane_seeds(
        residual_faces=residual_faces,
        adjacency=adjacency,
        boundary_scores=boundary_scores,
        centers=centers,
        plane_candidates=plane_candidates,
        scene_scale=scene_scale,
        min_segment_faces=config.min_segment_faces,
    )
    if not support_regions:
        support_regions = _support_regions_from_primary_labels(primary_labels, residual_faces, config.min_segment_faces)
    if len(support_regions) < remaining_target_segments and len(residual_faces) > config.min_segment_faces * 2:
        support_regions = _coarse_regions_for_faces(
            analysis_mesh=analysis_mesh,
            face_indices=residual_faces,
            target_segments=remaining_target_segments,
            cluster_count=max(remaining_target_segments + 2, min(config.coarse_cluster_count, remaining_target_segments + 4)),
            min_region_faces=max(config.coarse_min_region_faces, config.min_segment_faces),
            face_colors=face_colors,
        )

    for region in support_regions:
        labels[region] = next_label
        next_label += 1

    if np.any(labels < 0):
        labels[labels < 0] = next_label

    labels = _merge_small_labels_by_centroid(original_mesh, labels, config.min_segment_faces)
    labels = _reindex_labels(labels)
    segments = _meshes_from_labels(original_mesh, labels)
    if len(segments) <= 1:
        return None

    sizes = sorted((len(segment.faces) for segment in segments), reverse=True)
    if len(sizes) < 3:
        return None

    return SegmentationResult(segments=segments, face_labels=labels, boundary_scores=boundary_scores)


def _regroup_oversegmented_labels(
    original_mesh: trimesh.Trimesh,
    analysis_mesh: trimesh.Trimesh,
    primary_result: SegmentationResult,
    config: SegmentationConfig,
) -> SegmentationResult | None:
    labels = primary_result.face_labels
    adjacency = np.asarray(analysis_mesh.face_adjacency, dtype=np.int64)
    centers = analysis_mesh.triangles_center
    normals = np.asarray(analysis_mesh.face_normals, dtype=np.float64)
    areas = np.asarray(analysis_mesh.area_faces, dtype=np.float64)
    face_colors = extract_face_colors(analysis_mesh)
    if face_colors is None:
        face_colors = np.zeros((len(analysis_mesh.faces), 3), dtype=np.float64)

    scene_scale = float(np.max(analysis_mesh.extents))
    if scene_scale <= 1e-6:
        return None

    plane_candidates = _detect_support_planes(
        centers=centers,
        normals=normals,
        areas=areas,
        adjacency=adjacency,
        config=config,
        scene_scale=scene_scale,
    )
    if not plane_candidates:
        return None

    unique_labels = np.unique(labels)
    label_faces = {int(label): np.flatnonzero(labels == label) for label in unique_labels}
    label_centers = {label: centers[faces].mean(axis=0) for label, faces in label_faces.items()}
    label_colors = {label: face_colors[faces].mean(axis=0) for label, faces in label_faces.items()}
    label_sizes = {label: len(faces) for label, faces in label_faces.items()}

    occupied = set()
    grouped_regions: list[np.ndarray] = []

    for plane_faces, plane_normal in plane_candidates:
        plane_center = centers[plane_faces].mean(axis=0)
        tangent_a, tangent_b = _plane_basis(plane_normal)
        plane_color = face_colors[plane_faces].mean(axis=0)
        height_threshold = max(scene_scale * config.plane_height_ratio, 0.03)
        plane_mask = np.zeros(len(labels), dtype=bool)
        plane_mask[plane_faces] = True

        candidate_labels: list[int] = []
        contact_ratios: dict[int, float] = {}
        projected_centers: dict[int, np.ndarray] = {}
        for label in unique_labels:
            if label in occupied:
                continue
            faces = label_faces[int(label)]
            if len(faces) < max(config.min_segment_faces // 3, 80):
                continue
            if len(faces) > len(labels) * 0.14:
                continue

            heights = (centers[faces] - plane_center) @ plane_normal
            if float(np.max(heights)) < height_threshold:
                continue
            if float(np.mean(heights)) < height_threshold * 0.18:
                continue

            contact_edges = 0
            for left_face, right_face in adjacency:
                if labels[left_face] != label and labels[right_face] != label:
                    continue
                other_face = right_face if labels[left_face] == label else left_face
                if plane_mask[other_face]:
                    contact_edges += 1
            contact_ratio = contact_edges / max(len(faces), 1)
            if contact_ratio > 0.35:
                continue

            candidate_labels.append(int(label))
            contact_ratios[int(label)] = float(contact_ratio)
            projected_centers[int(label)] = np.array(
                [
                    float(label_centers[int(label)] @ tangent_a),
                    float(label_centers[int(label)] @ tangent_b),
                    float(np.mean(heights)),
                ],
                dtype=np.float64,
            )

        if not candidate_labels:
            continue

        grouping = nx.Graph()
        grouping.add_nodes_from(candidate_labels)
        for index, left_label in enumerate(candidate_labels):
            for right_label in candidate_labels[index + 1 :]:
                left_proj = projected_centers[left_label]
                right_proj = projected_centers[right_label]
                plane_distance = float(np.linalg.norm(left_proj[:2] - right_proj[:2]))
                height_distance = abs(float(left_proj[2] - right_proj[2]))
                color_distance = float(np.linalg.norm(label_colors[left_label] - label_colors[right_label]))
                plane_color_distance = min(
                    float(np.linalg.norm(label_colors[left_label] - plane_color)),
                    float(np.linalg.norm(label_colors[right_label] - plane_color)),
                )
                if plane_distance > scene_scale * 0.12:
                    continue
                if height_distance > scene_scale * 0.08:
                    continue
                if color_distance > 0.32 and plane_color_distance > 0.12:
                    continue
                grouping.add_edge(left_label, right_label)

        for component in nx.connected_components(grouping):
            component_labels = [int(label) for label in component]
            region_faces = np.concatenate([label_faces[label] for label in component_labels])
            if len(region_faces) < max(config.min_segment_faces, 220):
                continue
            occupied.update(component_labels)
            grouped_regions.append(region_faces)
            if len(grouped_regions) >= max(config.coarse_target_segments - 1, 1):
                break
        if len(grouped_regions) >= max(config.coarse_target_segments - 1, 1):
            break

    if not grouped_regions:
        return None

    new_labels = np.full(len(labels), -1, dtype=np.int32)
    next_label = 0
    for region in grouped_regions:
        new_labels[region] = next_label
        next_label += 1

    residual_faces = np.flatnonzero(new_labels < 0)
    support_regions = _support_regions_from_plane_seeds(
        residual_faces=residual_faces,
        adjacency=adjacency,
        boundary_scores=primary_result.boundary_scores,
        centers=centers,
        plane_candidates=plane_candidates,
        scene_scale=scene_scale,
        min_segment_faces=config.min_segment_faces,
    )
    if not support_regions:
        support_regions = _support_regions_from_primary_labels(labels, residual_faces, config.min_segment_faces)

    for region in support_regions:
        new_labels[region] = next_label
        next_label += 1

    if np.any(new_labels < 0):
        new_labels[new_labels < 0] = next_label

    new_labels = _merge_small_labels_by_centroid(original_mesh, new_labels, config.min_segment_faces)
    new_labels = _reindex_labels(new_labels)
    segments = _meshes_from_labels(original_mesh, new_labels)
    if len(segments) < 4:
        return None
    return SegmentationResult(segments=segments, face_labels=new_labels, boundary_scores=primary_result.boundary_scores)


def _coarse_segment_connected_component(
    original_mesh: trimesh.Trimesh,
    analysis_mesh: trimesh.Trimesh,
    config: SegmentationConfig,
) -> SegmentationResult:
    target_segments = max(int(config.coarse_target_segments), 1)
    if target_segments <= 1 or len(analysis_mesh.faces) == 0:
        return SegmentationResult(
            segments=[original_mesh],
            face_labels=np.zeros(len(original_mesh.faces), dtype=np.int32),
            boundary_scores=np.zeros(0, dtype=np.float64),
        )

    face_colors = extract_face_colors(analysis_mesh)
    if face_colors is None:
        face_colors = np.zeros((len(analysis_mesh.faces), 3), dtype=np.float64)
    adjacency = np.asarray(analysis_mesh.face_adjacency, dtype=np.int64)
    merged_regions = _coarse_regions_for_faces(
        analysis_mesh=analysis_mesh,
        face_indices=np.arange(len(analysis_mesh.faces), dtype=np.int64),
        target_segments=target_segments,
        cluster_count=max(config.coarse_cluster_count, target_segments + 2),
        min_region_faces=config.coarse_min_region_faces,
        face_colors=face_colors,
    )
    labels = np.full(len(analysis_mesh.faces), -1, dtype=np.int32)
    for label, region in enumerate(merged_regions):
        labels[region] = label

    labels = _merge_small_labels_by_centroid(original_mesh, labels, config.min_segment_faces)
    labels = _reindex_labels(labels)
    return SegmentationResult(
        segments=_meshes_from_labels(original_mesh, labels),
        face_labels=labels,
        boundary_scores=np.zeros(len(adjacency), dtype=np.float64),
    )


def _conservative_oversegment_connected_component(
    original_mesh: trimesh.Trimesh,
    analysis_mesh: trimesh.Trimesh,
    config: SegmentationConfig,
) -> SegmentationResult | None:
    adjacency = np.asarray(analysis_mesh.face_adjacency, dtype=np.int64)
    if adjacency.size == 0 or len(analysis_mesh.faces) < max(config.min_segment_faces * 4, 1500):
        return None

    centers = analysis_mesh.triangles_center
    normals = np.asarray(analysis_mesh.face_normals, dtype=np.float64)
    face_colors = extract_face_colors(analysis_mesh)
    if face_colors is None:
        face_colors = np.zeros((len(analysis_mesh.faces), 3), dtype=np.float64)
    geometry_scores = _geometry_scores(analysis_mesh, adjacency, config.angle_threshold_degrees)
    color_scores = _color_scores(analysis_mesh, adjacency, config.color_threshold)
    boundary_scores = (geometry_scores * config.geometry_weight) + (color_scores * config.color_weight)
    cluster_count = int(np.clip(len(analysis_mesh.faces) // max(config.min_segment_faces * 6, 1), 8, 14))
    features = np.concatenate(
        (
            _normalize_rows(centers) * 0.75,
            normals * 0.9,
            face_colors * 2.6,
        ),
        axis=1,
    )
    initial_labels = _sampled_kmeans_labels(features, cluster_count, seed=0, sample_size=12000)

    graph = nx.Graph()
    graph.add_nodes_from(range(len(analysis_mesh.faces)))
    for edge_index, (left_face, right_face) in enumerate(adjacency):
        if initial_labels[left_face] != initial_labels[right_face]:
            continue
        if boundary_scores[edge_index] > max(float(np.quantile(boundary_scores, 0.8)), 0.045):
            continue
        graph.add_edge(int(left_face), int(right_face))

    raw_regions = [np.fromiter(component, dtype=np.int64) for component in nx.connected_components(graph)]
    kept_regions = [region for region in raw_regions if len(region) >= max(20, config.min_segment_faces // 3)]
    if len(kept_regions) < 4:
        return None

    kept_regions.sort(key=len, reverse=True)
    kept_regions = kept_regions[: max(config.conservative_max_segments, 8)]
    labels = np.full(len(analysis_mesh.faces), -1, dtype=np.int32)
    for label, region in enumerate(kept_regions):
        labels[region] = label

    orphan_faces = np.flatnonzero(labels < 0)
    if len(orphan_faces) > 0:
        label_centers = np.asarray([centers[region].mean(axis=0) for region in kept_regions], dtype=np.float64)
        for face_index in orphan_faces:
            target_label = min(
                range(len(kept_regions)),
                key=lambda label: float(np.linalg.norm(centers[int(face_index)] - label_centers[label])),
            )
            labels[int(face_index)] = int(target_label)

    labels = _reindex_labels(labels)

    segments = _meshes_from_labels(original_mesh, labels)
    if len(segments) < 4:
        return None

    return SegmentationResult(
        segments=segments,
        face_labels=labels,
        boundary_scores=boundary_scores,
    )


def _support_regions_from_primary_labels(
    primary_labels: np.ndarray,
    residual_faces: np.ndarray,
    min_segment_faces: int,
) -> list[np.ndarray]:
    if len(residual_faces) == 0:
        return []

    regions: list[np.ndarray] = []
    for label in np.unique(primary_labels[residual_faces]):
        region = residual_faces[primary_labels[residual_faces] == label]
        if len(region) >= max(4, min_segment_faces):
            regions.append(np.asarray(region, dtype=np.int64))

    if not regions:
        return [np.asarray(residual_faces, dtype=np.int64)]
    return regions


def _support_regions_from_plane_seeds(
    residual_faces: np.ndarray,
    adjacency: np.ndarray,
    boundary_scores: np.ndarray,
    centers: np.ndarray,
    plane_candidates: list[tuple[np.ndarray, np.ndarray]],
    scene_scale: float,
    min_segment_faces: int,
) -> list[np.ndarray]:
    if len(residual_faces) == 0 or len(plane_candidates) < 2:
        return []

    residual_mask = np.zeros(len(centers), dtype=bool)
    residual_mask[residual_faces] = True
    plane_infos: list[tuple[float, float, np.ndarray]] = []
    for plane_faces, _ in plane_candidates:
        faces = plane_faces[residual_mask[plane_faces]]
        if len(faces) < max(20, min_segment_faces // 4):
            continue
        z_mean = float(centers[faces][:, 2].mean())
        plane_infos.append((z_mean, float(len(faces)), faces))

    if len(plane_infos) < 2:
        return []

    plane_infos.sort(key=lambda item: item[0])
    floor_faces = plane_infos[0][2]
    floor_z = plane_infos[0][0]
    elevated_candidates = [item for item in plane_infos[1:] if item[0] >= floor_z + max(scene_scale * 0.18, 0.25)]
    if not elevated_candidates:
        return []
    support_faces = max(elevated_candidates, key=lambda item: item[1])[2]

    adjacency_pairs: dict[int, list[tuple[int, float]]] = {}
    for edge_index, (left_face, right_face) in enumerate(adjacency):
        if not (residual_mask[left_face] and residual_mask[right_face]):
            continue
        edge_cost = 1.0 + float(boundary_scores[edge_index]) * 4.0 + abs(float(centers[left_face, 2] - centers[right_face, 2])) * 0.3
        adjacency_pairs.setdefault(int(left_face), []).append((int(right_face), edge_cost))
        adjacency_pairs.setdefault(int(right_face), []).append((int(left_face), edge_cost))

    owner = np.full(len(centers), -1, dtype=np.int32)
    distance = np.full(len(centers), np.inf, dtype=np.float64)
    queue: list[tuple[float, int, int, int]] = []
    tiebreak = count()
    for owner_label, seed_faces in enumerate((floor_faces, support_faces)):
        for face_index in seed_faces:
            owner[int(face_index)] = owner_label
            distance[int(face_index)] = 0.0
            heapq.heappush(queue, (0.0, owner_label, next(tiebreak), int(face_index)))

    while queue:
        current_distance, owner_label, _, face_index = heapq.heappop(queue)
        if current_distance != distance[face_index] or owner[face_index] != owner_label:
            continue
        for neighbor_index, edge_cost in adjacency_pairs.get(face_index, []):
            candidate_distance = current_distance + edge_cost
            if candidate_distance < distance[neighbor_index]:
                distance[neighbor_index] = candidate_distance
                owner[neighbor_index] = owner_label
                heapq.heappush(queue, (candidate_distance, owner_label, next(tiebreak), neighbor_index))

    support_regions: list[np.ndarray] = []
    for owner_label in (0, 1):
        region = residual_faces[owner[residual_faces] == owner_label]
        if len(region) >= max(4, min_segment_faces):
            support_regions.append(np.asarray(region, dtype=np.int64))
    return support_regions


def _assign_orphan_faces_conservatively(
    labels: np.ndarray,
    orphan_faces: np.ndarray,
    adjacency: np.ndarray,
    boundary_scores: np.ndarray,
    centers: np.ndarray,
    normals: np.ndarray,
    face_colors: np.ndarray,
) -> np.ndarray:
    updated = labels.copy()
    for face_index in orphan_faces:
        candidates: dict[int, float] = {}
        for edge_index, (left_face, right_face) in enumerate(adjacency):
            if left_face == face_index and updated[right_face] >= 0:
                target = int(updated[right_face])
                cost = _label_assignment_cost(face_index, right_face, edge_index, boundary_scores, centers, normals, face_colors)
                candidates[target] = min(candidates.get(target, np.inf), cost)
            elif right_face == face_index and updated[left_face] >= 0:
                target = int(updated[left_face])
                cost = _label_assignment_cost(face_index, left_face, edge_index, boundary_scores, centers, normals, face_colors)
                candidates[target] = min(candidates.get(target, np.inf), cost)
        if candidates:
            updated[int(face_index)] = min(candidates, key=candidates.get)

    remaining = np.flatnonzero(updated < 0)
    if len(remaining) > 0 and np.any(updated >= 0):
        valid_faces = np.flatnonzero(updated >= 0)
        for face_index in remaining:
            nearest_face = min(
                valid_faces,
                key=lambda candidate: float(np.linalg.norm(centers[int(face_index)] - centers[int(candidate)])),
            )
            updated[int(face_index)] = int(updated[int(nearest_face)])
    return _reindex_labels(updated)


def _merge_tiny_labels_conservatively(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    adjacency: np.ndarray,
    boundary_scores: np.ndarray,
    centers: np.ndarray,
    normals: np.ndarray,
    face_colors: np.ndarray,
    min_segment_faces: int,
) -> np.ndarray:
    updated = labels.copy()
    if min_segment_faces <= 0:
        return _reindex_labels(updated)

    edge_neighbors: dict[int, dict[int, float]] = {}
    for edge_index, (left_face, right_face) in enumerate(adjacency):
        left_label = int(updated[left_face])
        right_label = int(updated[right_face])
        if left_label < 0 or right_label < 0 or left_label == right_label:
            continue
        cost_lr = _label_assignment_cost(left_face, right_face, edge_index, boundary_scores, centers, normals, face_colors)
        edge_neighbors.setdefault(left_label, {})[right_label] = min(edge_neighbors.setdefault(left_label, {}).get(right_label, np.inf), cost_lr)
        edge_neighbors.setdefault(right_label, {})[left_label] = min(edge_neighbors.setdefault(right_label, {}).get(left_label, np.inf), cost_lr)

    sizes = np.bincount(updated[updated >= 0])
    for label, size in enumerate(sizes):
        if size == 0 or size >= min_segment_faces:
            continue
        region_faces = np.flatnonzero(updated == label)
        if len(region_faces) == 0:
            continue
        neighbor_costs = edge_neighbors.get(label, {})
        if neighbor_costs:
            best_label = min(neighbor_costs, key=neighbor_costs.get)
            if neighbor_costs[best_label] <= 0.55:
                updated[region_faces] = int(best_label)
                continue
        target_label = _closest_label_by_centroid(mesh, updated, region_faces, exclude_label=label)
        if target_label is not None:
            updated[region_faces] = target_label

    return _reindex_labels(updated)


def _merge_excess_segments_by_similarity(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    adjacency: np.ndarray,
    boundary_scores: np.ndarray,
    centers: np.ndarray,
    normals: np.ndarray,
    face_colors: np.ndarray,
    target_segments: int,
) -> np.ndarray:
    updated = labels.copy()
    merge_budget = 64
    while len(np.unique(updated)) > max(int(target_segments), 1) and merge_budget > 0:
        best_pair: tuple[int, int] | None = None
        best_cost = np.inf
        for edge_index, (left_face, right_face) in enumerate(adjacency):
            left_label = int(updated[left_face])
            right_label = int(updated[right_face])
            if left_label < 0 or right_label < 0 or left_label == right_label:
                continue
            cost = _label_assignment_cost(left_face, right_face, edge_index, boundary_scores, centers, normals, face_colors)
            if cost < best_cost:
                best_cost = cost
                best_pair = (left_label, right_label)
        if best_pair is None or best_cost > 0.25:
            break
        source, target = best_pair
        updated[updated == source] = target
        updated = _reindex_labels(updated)
        merge_budget -= 1
    return updated


def _label_assignment_cost(
    source_face: int,
    target_face: int,
    edge_index: int,
    boundary_scores: np.ndarray,
    centers: np.ndarray,
    normals: np.ndarray,
    face_colors: np.ndarray,
) -> float:
    color_distance = float(np.linalg.norm(face_colors[source_face] - face_colors[target_face]))
    center_distance = float(np.linalg.norm(centers[source_face] - centers[target_face]))
    normal_distance = float(1.0 - np.clip(np.dot(normals[source_face], normals[target_face]), -1.0, 1.0))
    return (
        float(boundary_scores[edge_index]) * 1.8
        + color_distance * 1.4
        + center_distance * 0.35
        + normal_distance * 0.75
    )


def _coarse_regions_for_faces(
    analysis_mesh: trimesh.Trimesh,
    face_indices: np.ndarray,
    target_segments: int,
    cluster_count: int,
    min_region_faces: int,
    face_colors: np.ndarray | None = None,
) -> list[np.ndarray]:
    if len(face_indices) == 0:
        return []

    target_segments = max(1, min(int(target_segments), len(face_indices)))
    face_indices = np.asarray(face_indices, dtype=np.int64)
    if face_colors is None:
        face_colors = extract_face_colors(analysis_mesh)
        if face_colors is None:
            face_colors = np.zeros((len(analysis_mesh.faces), 3), dtype=np.float64)

    centers = analysis_mesh.triangles_center
    normals = np.asarray(analysis_mesh.face_normals, dtype=np.float64)
    adjacency = np.asarray(analysis_mesh.face_adjacency, dtype=np.int64)
    face_mask = np.zeros(len(analysis_mesh.faces), dtype=bool)
    face_mask[face_indices] = True
    subset_adjacency = adjacency[face_mask[adjacency[:, 0]] & face_mask[adjacency[:, 1]]]

    subset_features = np.concatenate(
        (
            face_colors[face_indices] * 2.0,
            _normalize_rows(centers[face_indices]) * 0.55,
            normals[face_indices] * 0.75,
        ),
        axis=1,
    )
    subset_labels = _kmeans_labels(subset_features, max(target_segments, int(cluster_count)), seed=0)
    initial_labels = np.full(len(analysis_mesh.faces), -1, dtype=np.int32)
    initial_labels[face_indices] = subset_labels

    graph = nx.Graph()
    graph.add_nodes_from(face_indices.tolist())
    for left_face, right_face in subset_adjacency:
        if initial_labels[left_face] == initial_labels[right_face]:
            graph.add_edge(int(left_face), int(right_face))

    regions = [np.fromiter(component, dtype=np.int64) for component in nx.connected_components(graph)]
    merged_regions = _merge_small_regions(analysis_mesh, regions, subset_adjacency, face_colors, min_region_faces)
    if len(merged_regions) <= target_segments:
        return merged_regions

    region_labels = np.full(len(analysis_mesh.faces), -1, dtype=np.int32)
    for label, region in enumerate(merged_regions):
        region_labels[region] = label

    region_centers = np.asarray([centers[region].mean(axis=0) for region in merged_regions], dtype=np.float64)
    region_colors = np.asarray([face_colors[region].mean(axis=0) for region in merged_regions], dtype=np.float64)
    region_normals = np.asarray([normals[region].mean(axis=0) for region in merged_regions], dtype=np.float64)
    region_areas = np.asarray([analysis_mesh.area_faces[region].sum() for region in merged_regions], dtype=np.float64)
    region_features = np.concatenate(
        (
            region_colors * 2.2,
            _normalize_rows(region_centers) * 0.85,
            region_normals * 0.55,
        ),
        axis=1,
    )
    region_neighbors = _build_region_neighbor_costs(subset_adjacency, region_labels, region_centers, region_colors)
    seeds = _choose_farthest_point_seeds(region_features, region_areas, target_segments)
    owner_labels = _assign_regions_to_seeds(region_neighbors, seeds, region_features)

    final_regions: list[np.ndarray] = []
    for owner_label in range(target_segments):
        owner_region_faces = [merged_regions[index] for index, owner in enumerate(owner_labels) if int(owner) == owner_label]
        if owner_region_faces:
            final_regions.append(np.concatenate(owner_region_faces))
    return final_regions


def _geometry_scores(mesh: trimesh.Trimesh, adjacency: np.ndarray, angle_threshold_degrees: float) -> np.ndarray:
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    dots = np.einsum("ij,ij->i", normals[adjacency[:, 0]], normals[adjacency[:, 1]])
    dots = np.clip(dots, -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))
    return _normalize_excess_signal(angles, angle_threshold_degrees, 180.0)


def _color_scores(mesh: trimesh.Trimesh, adjacency: np.ndarray, color_threshold: float) -> np.ndarray:
    face_colors = extract_face_colors(mesh)
    face_scores = np.zeros(len(adjacency), dtype=np.float64)
    if face_colors is not None:
        diffs = np.linalg.norm(face_colors[adjacency[:, 0]] - face_colors[adjacency[:, 1]], axis=1)
        face_scores = _normalize_excess_signal(diffs, color_threshold, np.sqrt(3.0))

    texture_edge_diffs = extract_texture_edge_differences(mesh, adjacency)
    if texture_edge_diffs is None:
        return face_scores

    edge_scores = _normalize_excess_signal(texture_edge_diffs, max(color_threshold * 0.7, 0.06), np.sqrt(3.0))
    return np.maximum(face_scores, edge_scores)


def _detect_support_planes(
    centers: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    adjacency: np.ndarray,
    config: SegmentationConfig,
    scene_scale: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    scene_area = float(np.sum(areas))
    min_plane_area = max(scene_area * config.plane_min_area_ratio, scene_scale * scene_scale * 0.002)

    up_mask = normals[:, 2] >= config.plane_normal_threshold
    if not np.any(up_mask):
        return []

    graph = nx.Graph()
    up_faces = np.flatnonzero(up_mask)
    graph.add_nodes_from(up_faces.tolist())
    for left_face, right_face in adjacency:
        if up_mask[left_face] and up_mask[right_face]:
            graph.add_edge(int(left_face), int(right_face))

    candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
    for component in nx.connected_components(graph):
        plane_faces = np.fromiter(component, dtype=np.int64)
        plane_area = float(areas[plane_faces].sum())
        if plane_area < min_plane_area:
            continue
        plane_normal = normals[plane_faces].mean(axis=0)
        norm = np.linalg.norm(plane_normal)
        if norm <= 1e-8:
            continue
        plane_normal = plane_normal / norm
        candidates.append((plane_area, plane_faces, plane_normal))

    up_faces = np.flatnonzero(up_mask)
    if len(up_faces) > 0:
        height_bin = max(scene_scale * 0.04, 0.04)
        heights = centers[up_faces, 2]
        min_height = float(heights.min())
        band_indices = np.floor((heights - min_height) / height_bin).astype(np.int32)
        for band_index in np.unique(band_indices):
            band_faces = up_faces[band_indices == band_index]
            if len(band_faces) == 0:
                continue
            band_area = float(areas[band_faces].sum())
            if band_area < min_plane_area * 0.6:
                continue
            plane_normal = normals[band_faces].mean(axis=0)
            norm = np.linalg.norm(plane_normal)
            if norm <= 1e-8:
                continue
            plane_normal = plane_normal / norm
            candidates.append((band_area, np.asarray(band_faces, dtype=np.int64), plane_normal))

    candidates.sort(key=lambda item: item[0], reverse=True)
    unique_candidates: list[tuple[np.ndarray, np.ndarray]] = []
    used = np.zeros(len(normals), dtype=bool)
    for _, plane_faces, plane_normal in candidates:
        if np.mean(used[plane_faces]) > 0.55:
            continue
        unique_candidates.append((plane_faces, plane_normal))
        used[plane_faces] = True
        if len(unique_candidates) >= 8:
            break
    return unique_candidates


def _extract_regions_above_plane(
    centers: np.ndarray,
    normals: np.ndarray,
    face_colors: np.ndarray,
    areas: np.ndarray,
    adjacency: np.ndarray,
    boundary_scores: np.ndarray,
    plane_faces: np.ndarray,
    plane_normal: np.ndarray,
    scene_scale: float,
    config: SegmentationConfig,
) -> list[np.ndarray]:
    plane_center = centers[plane_faces].mean(axis=0)
    tangent_a, tangent_b = _plane_basis(plane_normal)
    plane_proj_a = centers[plane_faces] @ tangent_a
    plane_proj_b = centers[plane_faces] @ tangent_b
    min_a, max_a = float(plane_proj_a.min()), float(plane_proj_a.max())
    min_b, max_b = float(plane_proj_b.min()), float(plane_proj_b.max())
    span_a = max(max_a - min_a, 1e-6)
    span_b = max(max_b - min_b, 1e-6)
    plane_footprint = span_a * span_b

    signed_height = (centers - plane_center) @ plane_normal
    height_threshold = max(scene_scale * config.plane_height_ratio, 0.03)
    candidate_height_threshold = max(height_threshold * 0.12, 0.005)
    proj_a = centers @ tangent_a
    proj_b = centers @ tangent_b
    candidate_mask = (
        (signed_height > candidate_height_threshold)
        & (proj_a >= min_a - span_a * 0.35)
        & (proj_a <= max_a + span_a * 0.35)
        & (proj_b >= min_b - span_b * 0.35)
        & (proj_b <= max_b + span_b * 0.35)
    )
    candidate_mask[plane_faces] = False
    if not np.any(candidate_mask):
        return []

    candidate_edge_keep_threshold = float(np.clip(config.candidate_keep_threshold, 0.05, 0.95))
    graph = nx.Graph()
    candidate_faces = np.flatnonzero(candidate_mask)
    graph.add_nodes_from(candidate_faces.tolist())
    for edge_index, (left_face, right_face) in enumerate(adjacency):
        if not (candidate_mask[left_face] and candidate_mask[right_face]):
            continue
        if boundary_scores[edge_index] > candidate_edge_keep_threshold:
            continue
        graph.add_edge(int(left_face), int(right_face))

    regions: list[np.ndarray] = []
    for component in nx.connected_components(graph):
        component_faces = np.fromiter(component, dtype=np.int64)
        regions.extend(
            _split_region_by_projection_blobs(
                region_faces=component_faces,
                adjacency=adjacency,
                face_colors=face_colors,
                proj_a=proj_a,
                proj_b=proj_b,
                signed_height=signed_height,
                scene_scale=scene_scale,
                config=config,
            )
        )
    plane_mask = np.zeros(len(centers), dtype=bool)
    plane_mask[plane_faces] = True
    plane_color = face_colors[plane_faces].mean(axis=0)

    refined_regions: list[np.ndarray] = []
    for region in regions:
        refined = _refine_large_object_region(
            region=region,
            adjacency=adjacency,
            face_colors=face_colors,
            proj_a=proj_a,
            proj_b=proj_b,
            signed_height=signed_height,
            config=config,
        )
        refined_regions.extend(refined)

    scored_regions: list[tuple[float, np.ndarray]] = []
    for region in refined_regions:
        if len(region) < config.object_min_faces:
            continue
        if len(region) > len(centers) * 0.55:
            continue

        region_mask = np.zeros(len(centers), dtype=bool)
        region_mask[region] = True
        contact_pairs: list[tuple[int, int, int]] = []
        for edge_index, (left_face, right_face) in enumerate(adjacency):
            if plane_mask[left_face] and region_mask[right_face]:
                contact_pairs.append((edge_index, int(left_face), int(right_face)))
            elif plane_mask[right_face] and region_mask[left_face]:
                contact_pairs.append((edge_index, int(right_face), int(left_face)))
        if not contact_pairs:
            continue

        contact_ratio = len(contact_pairs) / max(len(region), 1)
        if contact_ratio > config.object_contact_ratio_max:
            continue

        region_heights = signed_height[region]
        max_height = float(region_heights.max())
        mean_height = float(region_heights.mean())
        if max_height < height_threshold:
            continue

        region_proj_a = proj_a[region]
        region_proj_b = proj_b[region]
        region_span_a = float(region_proj_a.max() - region_proj_a.min())
        region_span_b = float(region_proj_b.max() - region_proj_b.min())
        region_footprint = max(region_span_a, 1e-6) * max(region_span_b, 1e-6)
        footprint_ratio = region_footprint / max(plane_footprint, 1e-6)
        face_ratio = len(region) / max(len(centers), 1)
        if footprint_ratio > 1.55 and len(region) > config.object_min_faces * 2:
            continue
        if face_ratio > 0.18 and region_footprint > plane_footprint * 0.9:
            continue

        edge_distance = min(
            float(region_proj_a.mean() - min_a),
            float(max_a - region_proj_a.mean()),
            float(region_proj_b.mean() - min_b),
            float(max_b - region_proj_b.mean()),
        )
        if edge_distance < -min(span_a, span_b) * 0.2:
            continue

        region_color = face_colors[region].mean(axis=0)
        color_contrast = float(np.linalg.norm(region_color - plane_color))
        contact_boundary = float(np.mean([boundary_scores[edge_index] for edge_index, _, _ in contact_pairs]))
        normal_contrast = float(1.0 - np.clip(np.mean(normals[region] @ plane_normal), -1.0, 1.0))
        protrusion_score = max_height / max(scene_scale * 0.12, 1e-6)
        mean_height_score = mean_height / max(scene_scale * 0.06, 1e-6)
        contact_score = max(0.0, 1.0 - (contact_ratio / max(config.object_contact_ratio_max, 1e-6)))
        interior_score = max(0.0, edge_distance) / max(min(span_a, span_b) * 0.5, 1e-6)
        compactness_score = 1.0 / max(footprint_ratio, 1e-6)

        score = (
            protrusion_score * 1.0
            + mean_height_score * 0.65
            + contact_score * 1.15
            + interior_score * 0.7
            + color_contrast / max(config.color_threshold, 1e-6) * 0.8
            + contact_boundary * 0.9
            + normal_contrast * 0.45
            + compactness_score * 0.7
            - max(0.0, footprint_ratio - 1.0) * 1.4
        )
        if score < 2.0:
            continue
        scored_regions.append((score, region))

    scored_regions.sort(key=lambda item: item[0], reverse=True)
    return [region for _, region in scored_regions[: max(config.max_object_segments_per_plane, 1)]]


def _refine_large_object_region(
    region: np.ndarray,
    adjacency: np.ndarray,
    face_colors: np.ndarray,
    proj_a: np.ndarray,
    proj_b: np.ndarray,
    signed_height: np.ndarray,
    config: SegmentationConfig,
) -> list[np.ndarray]:
    if len(region) < config.object_min_faces * 3:
        return [region]

    cluster_count = min(max(2, len(region) // max(config.object_min_faces * 2, 1)), 4)
    if cluster_count <= 1:
        return [region]

    features = np.concatenate(
        (
            _normalize_rows(
                np.column_stack((proj_a[region], proj_b[region], signed_height[region]))
            ),
            face_colors[region] * 2.4,
        ),
        axis=1,
    )
    cluster_labels = _kmeans_labels(features, cluster_count, seed=0)
    split_regions: list[np.ndarray] = []
    for cluster_label in range(cluster_count):
        cluster_faces = region[cluster_labels == cluster_label]
        if len(cluster_faces) < config.object_min_faces:
            continue

        cluster_graph = nx.Graph()
        cluster_graph.add_nodes_from(cluster_faces.tolist())
        cluster_lookup = set(int(face_index) for face_index in cluster_faces)
        for left_face, right_face in adjacency:
            if int(left_face) not in cluster_lookup or int(right_face) not in cluster_lookup:
                continue
            cluster_graph.add_edge(int(left_face), int(right_face))

        for component in nx.connected_components(cluster_graph):
            component_faces = np.fromiter(component, dtype=np.int64)
            if len(component_faces) >= config.object_min_faces:
                split_regions.append(component_faces)

    if len(split_regions) <= 1:
        return [region]
    largest_ratio = max(len(candidate) for candidate in split_regions) / max(len(region), 1)
    if largest_ratio > 0.82:
        return [region]
    return split_regions


def _split_region_by_projection_blobs(
    region_faces: np.ndarray,
    adjacency: np.ndarray,
    face_colors: np.ndarray,
    proj_a: np.ndarray,
    proj_b: np.ndarray,
    signed_height: np.ndarray,
    scene_scale: float,
    config: SegmentationConfig,
) -> list[np.ndarray]:
    if len(region_faces) == 0:
        return []

    cell_size = max(scene_scale * float(np.clip(config.projection_cell_ratio, 0.005, 0.2)), 0.01)
    region_proj_a = proj_a[region_faces]
    region_proj_b = proj_b[region_faces]
    region_height = signed_height[region_faces]
    min_a = float(region_proj_a.min())
    min_b = float(region_proj_b.min())
    min_h = float(region_height.min())
    cells_a = np.floor((region_proj_a - min_a) / cell_size).astype(np.int32)
    cells_b = np.floor((region_proj_b - min_b) / cell_size).astype(np.int32)
    cells_h = np.floor((region_height - min_h) / max(cell_size * 0.75, 0.01)).astype(np.int32)

    cell_to_faces: dict[tuple[int, int, int], list[int]] = {}
    for local_index, face_index in enumerate(region_faces):
        cell = (int(cells_a[local_index]), int(cells_b[local_index]), int(cells_h[local_index]))
        cell_to_faces.setdefault(cell, []).append(int(face_index))

    if len(cell_to_faces) <= 1:
        return [region_faces]

    max_a = int(cells_a.max()) + 1
    max_b = int(cells_b.max()) + 1
    max_h = int(cells_h.max()) + 1
    occupancy = np.zeros((max_a, max_b, max_h), dtype=bool)
    for cell in cell_to_faces:
        occupancy[cell] = True

    opened = ndimage.binary_opening(occupancy, structure=np.ones((3, 3, 2), dtype=bool), iterations=1)
    labeled, label_count = ndimage.label(opened, structure=np.ones((3, 3, 3), dtype=bool))
    if label_count <= 1:
        two_d_regions = _split_region_by_2d_projection(region_faces, adjacency, proj_a, proj_b, scene_scale, config)
        if len(two_d_regions) > 1:
            return two_d_regions
        peak_regions = _split_region_by_height_peaks(region_faces, adjacency, proj_a, proj_b, signed_height, scene_scale, config)
        if peak_regions:
            return peak_regions
        kmeans_regions = _split_region_by_feature_kmeans(
            region_faces=region_faces,
            adjacency=adjacency,
            face_colors=face_colors,
            proj_a=proj_a,
            proj_b=proj_b,
            signed_height=signed_height,
            scene_scale=scene_scale,
            config=config,
        )
        return kmeans_regions or [region_faces]

    component_centroids: dict[int, np.ndarray] = {}
    for component_label in range(1, label_count + 1):
        coords = np.argwhere(labeled == component_label)
        if len(coords) == 0:
            continue
        component_centroids[component_label] = coords.mean(axis=0)

    face_to_blob: dict[int, int] = {}
    for local_index, face_index in enumerate(region_faces):
        cell = (int(cells_a[local_index]), int(cells_b[local_index]), int(cells_h[local_index]))
        direct_label = int(labeled[cell])
        if direct_label > 0:
            face_to_blob[int(face_index)] = direct_label - 1
            continue

        cell_vector = np.asarray(cell, dtype=np.float64)
        nearest_component = min(
            component_centroids,
            key=lambda component_label: float(np.linalg.norm(cell_vector - component_centroids[component_label])),
        )
        face_to_blob[int(face_index)] = int(nearest_component) - 1

    split_regions: list[np.ndarray] = []
    for blob_index in sorted(set(face_to_blob.values())):
        blob_faces = np.asarray(
            [face_index for face_index, owner in face_to_blob.items() if owner == blob_index],
            dtype=np.int64,
        )
        if len(blob_faces) == 0:
            continue

        blob_graph = nx.Graph()
        blob_graph.add_nodes_from(blob_faces.tolist())
        blob_lookup = set(int(face_index) for face_index in blob_faces)
        for left_face, right_face in adjacency:
            if int(left_face) not in blob_lookup or int(right_face) not in blob_lookup:
                continue
            blob_graph.add_edge(int(left_face), int(right_face))

        for component in nx.connected_components(blob_graph):
            component_faces = np.fromiter(component, dtype=np.int64)
            if len(component_faces) > 0:
                split_regions.append(component_faces)

    if len(split_regions) <= 1:
        peak_regions = _split_region_by_height_peaks(region_faces, adjacency, proj_a, proj_b, signed_height, scene_scale, config)
        if peak_regions:
            return peak_regions
        kmeans_regions = _split_region_by_feature_kmeans(
            region_faces=region_faces,
            adjacency=adjacency,
            face_colors=face_colors,
            proj_a=proj_a,
            proj_b=proj_b,
            signed_height=signed_height,
            scene_scale=scene_scale,
            config=config,
        )
        return kmeans_regions or split_regions or [region_faces]
    return split_regions


def _split_region_by_2d_projection(
    region_faces: np.ndarray,
    adjacency: np.ndarray,
    proj_a: np.ndarray,
    proj_b: np.ndarray,
    scene_scale: float,
    config: SegmentationConfig,
) -> list[np.ndarray]:
    cell_size = max(scene_scale * float(np.clip(config.projection_cell_ratio, 0.005, 0.2)), 0.01)
    region_proj_a = proj_a[region_faces]
    region_proj_b = proj_b[region_faces]
    min_a = float(region_proj_a.min())
    min_b = float(region_proj_b.min())
    cells_a = np.floor((region_proj_a - min_a) / cell_size).astype(np.int32)
    cells_b = np.floor((region_proj_b - min_b) / cell_size).astype(np.int32)

    cell_to_faces: dict[tuple[int, int], list[int]] = {}
    for local_index, face_index in enumerate(region_faces):
        cell = (int(cells_a[local_index]), int(cells_b[local_index]))
        cell_to_faces.setdefault(cell, []).append(int(face_index))

    cell_graph = nx.Graph()
    cell_graph.add_nodes_from(cell_to_faces.keys())
    for cell in cell_to_faces:
        cell_a, cell_b = cell
        for offset_a in (-1, 0, 1):
            for offset_b in (-1, 0, 1):
                if offset_a == 0 and offset_b == 0:
                    continue
                neighbor = (cell_a + offset_a, cell_b + offset_b)
                if neighbor in cell_to_faces:
                    cell_graph.add_edge(cell, neighbor)

    face_to_blob: dict[int, int] = {}
    for blob_index, component in enumerate(nx.connected_components(cell_graph)):
        for cell in component:
            for face_index in cell_to_faces[cell]:
                face_to_blob[int(face_index)] = int(blob_index)

    if len(set(face_to_blob.values())) <= 1:
        return [region_faces]

    split_regions: list[np.ndarray] = []
    for blob_index in sorted(set(face_to_blob.values())):
        blob_faces = np.asarray(
            [face_index for face_index, owner in face_to_blob.items() if owner == blob_index],
            dtype=np.int64,
        )
        if len(blob_faces) == 0:
            continue

        blob_graph = nx.Graph()
        blob_graph.add_nodes_from(blob_faces.tolist())
        blob_lookup = set(int(face_index) for face_index in blob_faces)
        for left_face, right_face in adjacency:
            if int(left_face) not in blob_lookup or int(right_face) not in blob_lookup:
                continue
            blob_graph.add_edge(int(left_face), int(right_face))

        for component in nx.connected_components(blob_graph):
            component_faces = np.fromiter(component, dtype=np.int64)
            if len(component_faces) > 0:
                split_regions.append(component_faces)
    return split_regions or [region_faces]


def _split_region_by_height_peaks(
    region_faces: np.ndarray,
    adjacency: np.ndarray,
    proj_a: np.ndarray,
    proj_b: np.ndarray,
    signed_height: np.ndarray,
    scene_scale: float,
    config: SegmentationConfig,
) -> list[np.ndarray]:
    if len(region_faces) < max(2 * config.object_min_faces, 300):
        return []

    cell_size = max(scene_scale * float(np.clip(config.projection_cell_ratio, 0.005, 0.2)), 0.01)
    region_proj_a = proj_a[region_faces]
    region_proj_b = proj_b[region_faces]
    region_height = signed_height[region_faces]
    min_a = float(region_proj_a.min())
    min_b = float(region_proj_b.min())
    cells_a = np.floor((region_proj_a - min_a) / cell_size).astype(np.int32)
    cells_b = np.floor((region_proj_b - min_b) / cell_size).astype(np.int32)

    height_map = np.full((int(cells_a.max()) + 1, int(cells_b.max()) + 1), -np.inf, dtype=np.float64)
    cell_to_faces: dict[tuple[int, int], list[int]] = {}
    for local_index, face_index in enumerate(region_faces):
        cell = (int(cells_a[local_index]), int(cells_b[local_index]))
        cell_to_faces.setdefault(cell, []).append(int(face_index))
        height_map[cell] = max(height_map[cell], float(region_height[local_index]))

    valid_mask = np.isfinite(height_map)
    if int(valid_mask.sum()) <= 1:
        return []

    max_filtered = ndimage.maximum_filter(height_map, size=3, mode="nearest")
    local_maxima = valid_mask & (height_map >= max_filtered - 1e-6)
    peak_cells = np.argwhere(local_maxima)
    if len(peak_cells) <= 1:
        return []

    peak_heights = np.asarray([height_map[tuple(cell)] for cell in peak_cells], dtype=np.float64)
    minimum_peak_height = max(float(np.percentile(region_height, 60)), float(region_height.min()) + scene_scale * 0.02)
    valid_peak_mask = peak_heights >= minimum_peak_height
    peak_cells = peak_cells[valid_peak_mask]
    peak_heights = peak_heights[valid_peak_mask]
    if len(peak_cells) <= 1:
        return []

    peak_order = np.argsort(-peak_heights)
    peak_cells = peak_cells[peak_order][: min(5, len(peak_order))]
    peak_heights = peak_heights[peak_order][: min(5, len(peak_order))]
    if len(peak_cells) <= 1:
        return []

    face_to_blob: dict[int, int] = {}
    for local_index, face_index in enumerate(region_faces):
        face_cell = np.asarray((cells_a[local_index], cells_b[local_index]), dtype=np.float64)
        face_height = float(region_height[local_index])
        best_peak = min(
            range(len(peak_cells)),
            key=lambda peak_index: float(
                np.linalg.norm(face_cell - peak_cells[peak_index])
                + abs(face_height - float(peak_heights[peak_index])) / max(scene_scale * 0.08, 1e-6)
            ),
        )
        face_to_blob[int(face_index)] = int(best_peak)

    split_regions: list[np.ndarray] = []
    for blob_index in sorted(set(face_to_blob.values())):
        blob_faces = np.asarray(
            [face_index for face_index, owner in face_to_blob.items() if owner == blob_index],
            dtype=np.int64,
        )
        if len(blob_faces) < config.object_min_faces:
            continue

        blob_graph = nx.Graph()
        blob_graph.add_nodes_from(blob_faces.tolist())
        blob_lookup = set(int(face_index) for face_index in blob_faces)
        for left_face, right_face in adjacency:
            if int(left_face) not in blob_lookup or int(right_face) not in blob_lookup:
                continue
            blob_graph.add_edge(int(left_face), int(right_face))

        for component in nx.connected_components(blob_graph):
            component_faces = np.fromiter(component, dtype=np.int64)
            if len(component_faces) >= config.object_min_faces:
                split_regions.append(component_faces)

    return split_regions


def _split_region_by_feature_kmeans(
    region_faces: np.ndarray,
    adjacency: np.ndarray,
    face_colors: np.ndarray,
    proj_a: np.ndarray,
    proj_b: np.ndarray,
    signed_height: np.ndarray,
    scene_scale: float,
    config: SegmentationConfig,
) -> list[np.ndarray]:
    if len(region_faces) < max(config.object_min_faces * 2, 400):
        return []

    cluster_count = min(
        max(2, len(region_faces) // max(config.object_min_faces * 2, 1)),
        max(config.max_object_segments_per_plane, 2),
    )
    if cluster_count <= 1:
        return []

    coords = np.column_stack(
        (
            proj_a[region_faces],
            proj_b[region_faces],
            signed_height[region_faces] / max(scene_scale * 0.12, 1e-6),
        )
    )
    features = np.concatenate((_normalize_rows(coords), face_colors[region_faces] * 2.4), axis=1)
    labels = _kmeans_labels(features, cluster_count, seed=0)

    split_regions: list[np.ndarray] = []
    for label in range(cluster_count):
        cluster_faces = region_faces[labels == label]
        if len(cluster_faces) < config.object_min_faces:
            continue

        cluster_graph = nx.Graph()
        cluster_graph.add_nodes_from(cluster_faces.tolist())
        cluster_lookup = set(int(face_index) for face_index in cluster_faces)
        for left_face, right_face in adjacency:
            if int(left_face) not in cluster_lookup or int(right_face) not in cluster_lookup:
                continue
            cluster_graph.add_edge(int(left_face), int(right_face))

        for component in nx.connected_components(cluster_graph):
            component_faces = np.fromiter(component, dtype=np.int64)
            if len(component_faces) >= config.object_min_faces:
                split_regions.append(component_faces)

    return split_regions


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reference = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(reference, normal))) > 0.85:
        reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    tangent_a = np.cross(normal, reference)
    tangent_a = tangent_a / max(np.linalg.norm(tangent_a), 1e-8)
    tangent_b = np.cross(normal, tangent_a)
    tangent_b = tangent_b / max(np.linalg.norm(tangent_b), 1e-8)
    return tangent_a, tangent_b


def _merge_small_segments(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    adjacency: np.ndarray,
    boundary_scores: np.ndarray,
    min_segment_faces: int,
) -> np.ndarray:
    if min_segment_faces <= 0:
        return labels
    sizes = np.bincount(labels[labels >= 0])
    if len(sizes) == 0:
        return labels

    label_map = labels.copy()
    for label, size in enumerate(sizes):
        if size >= min_segment_faces:
            continue
        face_indices = np.flatnonzero(label_map == label)
        if len(face_indices) == 0:
            continue
        neighboring_labels = _neighbor_label_scores(label_map, adjacency, boundary_scores, label)
        if neighboring_labels:
            target_label = min(neighboring_labels, key=neighboring_labels.get)
        else:
            target_label = _closest_label_by_centroid(mesh, label_map, face_indices, exclude_label=label)
        if target_label is not None:
            label_map[face_indices] = target_label
    return _reindex_labels(label_map)


def _merge_similar_adjacent_segments(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    adjacency: np.ndarray,
    boundary_scores: np.ndarray,
    config: SegmentationConfig,
) -> np.ndarray:
    updated = _reindex_labels(labels.copy())
    if len(np.unique(updated)) <= max(config.coarse_target_segments * 2, 12):
        return updated

    face_colors = extract_face_colors(mesh)
    if face_colors is None:
        face_colors = np.zeros((len(mesh.faces), 3), dtype=np.float64)
    centers = mesh.triangles_center
    normals = np.asarray(mesh.face_normals, dtype=np.float64)

    merge_budget = 256
    while merge_budget > 0:
        unique_labels = np.unique(updated)
        if len(unique_labels) <= max(config.coarse_target_segments * 2, 14):
            break

        label_centers = {int(label): centers[updated == label].mean(axis=0) for label in unique_labels}
        label_colors = {int(label): face_colors[updated == label].mean(axis=0) for label in unique_labels}
        label_normals = {int(label): normals[updated == label].mean(axis=0) for label in unique_labels}
        label_sizes = {int(label): int(np.sum(updated == label)) for label in unique_labels}

        pair_stats: dict[tuple[int, int], list[float]] = {}
        for edge_index, (left_face, right_face) in enumerate(adjacency):
            left_label = int(updated[left_face])
            right_label = int(updated[right_face])
            if left_label == right_label:
                continue
            pair = (min(left_label, right_label), max(left_label, right_label))
            pair_stats.setdefault(pair, []).append(float(boundary_scores[edge_index]))

        if not pair_stats:
            break

        best_pair: tuple[int, int] | None = None
        best_cost = np.inf
        for pair, pair_boundaries in pair_stats.items():
            left_label, right_label = pair
            mean_boundary = float(np.mean(pair_boundaries))
            color_distance = float(np.linalg.norm(label_colors[left_label] - label_colors[right_label]))
            normal_distance = float(
                1.0 - np.clip(np.dot(label_normals[left_label], label_normals[right_label]), -1.0, 1.0)
            )
            center_distance = float(np.linalg.norm(label_centers[left_label] - label_centers[right_label]))
            size_ratio = min(label_sizes[left_label], label_sizes[right_label]) / max(label_sizes[left_label], label_sizes[right_label], 1)

            if mean_boundary > 0.09:
                continue
            if color_distance > max(config.color_threshold * 0.55, 0.07):
                continue
            if normal_distance > 0.2:
                continue

            cost = mean_boundary * 2.2 + color_distance * 1.8 + normal_distance * 0.7 + center_distance * 0.12 - size_ratio * 0.08
            if cost < best_cost:
                best_cost = cost
                best_pair = pair

        if best_pair is None:
            break

        source_label, target_label = best_pair
        updated[updated == target_label] = source_label
        updated = _reindex_labels(updated)
        merge_budget -= 1

    return updated


def _merge_small_labels_by_centroid(mesh: trimesh.Trimesh, labels: np.ndarray, min_segment_faces: int) -> np.ndarray:
    if min_segment_faces <= 0:
        return labels
    label_map = labels.copy()
    sizes = np.bincount(label_map[label_map >= 0])
    if len(sizes) == 0:
        return labels
    large_labels = {label for label, size in enumerate(sizes) if size >= min_segment_faces}
    if not large_labels:
        return labels

    for label, size in enumerate(sizes):
        if size >= min_segment_faces:
            continue
        face_indices = np.flatnonzero(label_map == label)
        if len(face_indices) == 0:
            continue
        target_label = _closest_large_label_by_centroid(mesh, label_map, face_indices, large_labels, exclude_label=label)
        if target_label is not None:
            label_map[face_indices] = target_label
    return _reindex_labels(label_map)


def _neighbor_label_scores(
    labels: np.ndarray,
    adjacency: np.ndarray,
    boundary_scores: np.ndarray,
    label: int,
) -> dict[int, float]:
    neighbor_scores: dict[int, float] = {}
    for edge_index, (left_face, right_face) in enumerate(adjacency):
        left_label = int(labels[left_face])
        right_label = int(labels[right_face])
        if left_label == right_label:
            continue
        if left_label == label:
            neighbor_scores[right_label] = min(neighbor_scores.get(right_label, np.inf), float(boundary_scores[edge_index]))
        if right_label == label:
            neighbor_scores[left_label] = min(neighbor_scores.get(left_label, np.inf), float(boundary_scores[edge_index]))
    return neighbor_scores


def _closest_label_by_centroid(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    face_indices: np.ndarray,
    exclude_label: int,
) -> int | None:
    centers = mesh.triangles_center
    source_center = centers[face_indices].mean(axis=0)
    best_label = None
    best_distance = np.inf
    for label in np.unique(labels):
        if label == exclude_label:
            continue
        candidate_faces = np.flatnonzero(labels == label)
        if len(candidate_faces) == 0:
            continue
        distance = float(np.linalg.norm(source_center - centers[candidate_faces].mean(axis=0)))
        if distance < best_distance:
            best_distance = distance
            best_label = int(label)
    return best_label


def _closest_large_label_by_centroid(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    face_indices: np.ndarray,
    large_labels: set[int],
    exclude_label: int,
) -> int | None:
    centers = mesh.triangles_center
    source_center = centers[face_indices].mean(axis=0)
    best_label = None
    best_distance = np.inf
    for label in np.unique(labels):
        if label == exclude_label or int(label) not in large_labels:
            continue
        candidate_faces = np.flatnonzero(labels == label)
        if len(candidate_faces) == 0:
            continue
        distance = float(np.linalg.norm(source_center - centers[candidate_faces].mean(axis=0)))
        if distance < best_distance:
            best_distance = distance
            best_label = int(label)
    return best_label


def _reindex_labels(labels: np.ndarray) -> np.ndarray:
    unique = np.unique(labels)
    remap = {int(old): index for index, old in enumerate(unique)}
    return np.asarray([remap[int(label)] for label in labels], dtype=np.int32)


def _meshes_from_labels(mesh: trimesh.Trimesh, labels: np.ndarray) -> list[trimesh.Trimesh]:
    segments: list[trimesh.Trimesh] = []
    for label in np.unique(labels):
        face_indices = np.flatnonzero(labels == label)
        if len(face_indices) < 4:
            continue
        segment = mesh.submesh([face_indices], append=True, repair=True)
        if segment is None or len(segment.faces) == 0:
            continue
        if float(segment.area) <= 1e-8:
            continue
        segments.append(segment)
    return segments


def _normalize_excess_signal(values: np.ndarray, threshold: float, max_value: float) -> np.ndarray:
    threshold = float(np.clip(threshold, 0.0, max_value - 1e-6))
    clipped = np.clip(values, threshold, max_value)
    return (clipped - threshold) / max(max_value - threshold, 1e-6)


def _should_use_coarse_fallback(labels: np.ndarray, coarse_target_segments: int, coarse_trigger_ratio: float) -> bool:
    if coarse_target_segments <= 1 or len(labels) == 0:
        return False
    if len(labels) < 5000:
        return False
    sizes = np.bincount(labels[labels >= 0])
    if len(sizes) <= 1:
        return True
    dominant_ratio = float(sizes.max()) / float(len(labels))
    substantial_segments = int(np.sum(sizes >= max(200, len(labels) * 0.03)))
    return dominant_ratio >= coarse_trigger_ratio or substantial_segments <= 1


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=0)
    std = np.maximum(values.std(axis=0), 1e-6)
    return (values - mean) / std


def _kmeans_labels(features: np.ndarray, cluster_count: int, seed: int = 0, iterations: int = 12) -> np.ndarray:
    cluster_count = max(1, min(int(cluster_count), len(features)))
    rng = np.random.default_rng(seed)
    centroids = features[rng.choice(len(features), size=cluster_count, replace=False)]
    labels = np.zeros(len(features), dtype=np.int32)
    for _ in range(iterations):
        distances = ((features[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1).astype(np.int32)
        new_centroids = np.array(
            [features[labels == index].mean(axis=0) if np.any(labels == index) else centroids[index] for index in range(cluster_count)]
        )
        if np.allclose(new_centroids, centroids):
            break
        centroids = new_centroids
    return labels


def _sampled_kmeans_labels(
    features: np.ndarray,
    cluster_count: int,
    seed: int = 0,
    iterations: int = 8,
    sample_size: int = 12000,
) -> np.ndarray:
    if len(features) <= sample_size:
        return _kmeans_labels(features, cluster_count, seed=seed, iterations=iterations)

    rng = np.random.default_rng(seed)
    sample_indices = np.sort(rng.choice(len(features), size=sample_size, replace=False))
    sample = features[sample_indices]
    sample_labels = _kmeans_labels(sample, cluster_count, seed=seed, iterations=iterations)
    centroids = np.array(
        [sample[sample_labels == index].mean(axis=0) if np.any(sample_labels == index) else sample[rng.integers(len(sample))] for index in range(cluster_count)]
    )
    distances = ((features[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1).astype(np.int32)


def _merge_small_regions(
    mesh: trimesh.Trimesh,
    regions: list[np.ndarray],
    adjacency: np.ndarray,
    face_colors: np.ndarray,
    min_region_faces: int,
) -> list[np.ndarray]:
    if not regions:
        return []

    region_labels = np.full(len(mesh.faces), -1, dtype=np.int32)
    for label, region in enumerate(regions):
        region_labels[region] = label

    active = np.asarray([len(region) >= max(1, min_region_faces) for region in regions], dtype=bool)
    if not np.any(active):
        active[int(np.argmax([len(region) for region in regions]))] = True

    edge_strengths: dict[tuple[int, int], float] = {}
    for left_face, right_face in adjacency:
        left_label = int(region_labels[left_face])
        right_label = int(region_labels[right_face])
        if left_label == right_label:
            continue
        edge_strengths[(left_label, right_label)] = edge_strengths.get((left_label, right_label), 0.0) + 1.0
        edge_strengths[(right_label, left_label)] = edge_strengths.get((right_label, left_label), 0.0) + 1.0

    centers = mesh.triangles_center
    center_std = np.maximum(centers.std(axis=0), 1e-6)
    region_center_cache = [centers[region].mean(axis=0) for region in regions]
    region_color_cache = [face_colors[region].mean(axis=0) for region in regions]

    for region_index, region in enumerate(regions):
        if active[region_index]:
            continue

        candidates = {
            target: strength
            for (source, target), strength in edge_strengths.items()
            if source == region_index and active[target]
        }
        if candidates:
            target_index = max(candidates, key=candidates.get)
        else:
            source_center = region_center_cache[region_index]
            source_color = region_color_cache[region_index]
            distances = []
            for target_index in np.flatnonzero(active):
                target_center = region_center_cache[int(target_index)]
                target_color = region_color_cache[int(target_index)]
                position_distance = np.linalg.norm((source_center - target_center) / center_std)
                color_distance = np.linalg.norm(source_color - target_color) * 2.0
                distances.append((position_distance + color_distance, int(target_index)))
            target_index = min(distances, key=lambda item: item[0])[1]

        regions[target_index] = np.concatenate((regions[target_index], region))
        active[region_index] = False

    return [regions[index] for index in np.flatnonzero(active)]


def _build_region_neighbor_costs(
    adjacency: np.ndarray,
    region_labels: np.ndarray,
    region_centers: np.ndarray,
    region_colors: np.ndarray,
) -> list[dict[int, float]]:
    center_std = np.maximum(region_centers.std(axis=0), 1e-6)
    neighbor_costs: list[dict[int, float]] = [dict() for _ in range(len(region_centers))]
    for left_face, right_face in adjacency:
        left_region = int(region_labels[left_face])
        right_region = int(region_labels[right_face])
        if left_region < 0 or right_region < 0 or left_region == right_region:
            continue

        color_distance = np.linalg.norm(region_colors[left_region] - region_colors[right_region]) * 2.0
        position_distance = np.linalg.norm((region_centers[left_region] - region_centers[right_region]) / center_std) * 0.6
        cost = color_distance + position_distance + 0.02
        previous = neighbor_costs[left_region].get(right_region)
        if previous is None or cost < previous:
            neighbor_costs[left_region][right_region] = cost
            neighbor_costs[right_region][left_region] = cost
    return neighbor_costs


def _choose_farthest_point_seeds(features: np.ndarray, weights: np.ndarray, target_count: int) -> list[int]:
    target_count = max(1, min(int(target_count), len(features)))
    seeds = [int(np.argmax(weights))]
    while len(seeds) < target_count:
        distances = np.min(np.stack([np.linalg.norm(features - features[seed], axis=1) for seed in seeds]), axis=0)
        distances[seeds] = -1.0
        seeds.append(int(np.argmax(distances)))
    return seeds


def _assign_regions_to_seeds(neighbor_costs: list[dict[int, float]], seeds: list[int], region_features: np.ndarray) -> np.ndarray:
    owner = np.full(len(neighbor_costs), -1, dtype=np.int32)
    distances = np.full(len(neighbor_costs), np.inf, dtype=np.float64)
    queue: list[tuple[float, int, int]] = []

    for owner_label, seed in enumerate(seeds):
        owner[seed] = owner_label
        distances[seed] = 0.0
        heapq.heappush(queue, (0.0, int(seed), int(owner_label)))

    while queue:
        current_distance, region_index, owner_label = heapq.heappop(queue)
        if current_distance != distances[region_index] or owner[region_index] != owner_label:
            continue
        for neighbor_index, cost in neighbor_costs[region_index].items():
            candidate_distance = current_distance + cost
            if candidate_distance < distances[neighbor_index]:
                distances[neighbor_index] = candidate_distance
                owner[neighbor_index] = owner_label
                heapq.heappush(queue, (candidate_distance, int(neighbor_index), int(owner_label)))

    for region_index, region_owner in enumerate(owner):
        if region_owner >= 0:
            continue
        fallback_seed = min(
            range(len(seeds)),
            key=lambda seed_index: np.linalg.norm(region_features[region_index] - region_features[seeds[seed_index]]),
        )
        owner[region_index] = int(fallback_seed)
    return owner
