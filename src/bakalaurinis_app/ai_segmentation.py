from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import networkx as nx
import numpy as np
from PIL import Image
from PIL import ImageDraw
import trimesh

from .segmentation import SegmentationResult, _prepare_mesh, _reindex_labels
from .settings import AppSettings


@dataclass(slots=True)
class FaceDetectionCandidate:
    label: str
    normalized_label: str
    score: float
    face_counts: dict[int, int]
    view_name: str


def download_ai_models(settings: AppSettings, target_dir: Path | None = None) -> Path:
    from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor, SamModel, SamProcessor

    cache_dir = Path(target_dir or settings.ai_cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    GroundingDinoProcessor.from_pretrained(settings.ai_grounding_model_id, cache_dir=str(cache_dir))
    GroundingDinoForObjectDetection.from_pretrained(settings.ai_grounding_model_id, cache_dir=str(cache_dir))
    SamProcessor.from_pretrained(settings.ai_sam_model_id, cache_dir=str(cache_dir))
    SamModel.from_pretrained(settings.ai_sam_model_id, cache_dir=str(cache_dir))
    return cache_dir


def segment_mesh_with_grounded_sam(
    mesh: trimesh.Trimesh,
    settings: AppSettings,
    blender_executable: str,
    source_path: Path | None = None,
) -> SegmentationResult:
    import torch
    from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor, SamModel, SamProcessor

    original_mesh = _prepare_mesh(mesh)
    cache_dir = _resolve_ai_cache_dir(settings, source_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = _resolve_ai_debug_dir(source_path)
    if debug_dir.exists():
        shutil.rmtree(debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="bak-ai-") as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        original_glb = temp_dir / "original.glb"
        textured_scene = trimesh.Scene()
        textured_scene.add_geometry(original_mesh, geom_name="original_mesh", node_name="original_mesh")
        textured_scene.export(original_glb)
        render_source = Path(source_path).expanduser().resolve() if source_path is not None else original_glb

        textured_dir = temp_dir / "textured_views"
        _render_with_blender(render_source, textured_dir, "textured", settings.ai_render_views, blender_executable)
        _copy_debug_views(textured_dir, debug_dir / "views")
        face_id_dir = temp_dir / "face_id_views"
        _render_with_blender(render_source, face_id_dir, "face_ids", settings.ai_render_views, blender_executable)
        _copy_debug_views(face_id_dir, debug_dir / "face_ids")
        projection_mesh = _load_projection_mesh(face_id_dir / "render_mesh.glb", original_mesh)
        export_mesh = _load_projection_mesh(textured_dir / "render_mesh.glb", projection_mesh)
        if len(export_mesh.faces) != len(projection_mesh.faces):
            export_mesh = projection_mesh

        candidates = _detect_candidates(
            image_dir=textured_dir,
            face_id_dir=face_id_dir,
            mesh=projection_mesh,
            settings=settings,
            cache_dir=cache_dir,
            torch_device=_choose_torch_device(settings.ai_device),
            grounding_processor_cls=GroundingDinoProcessor,
            grounding_model_cls=GroundingDinoForObjectDetection,
            sam_processor_cls=SamProcessor,
            sam_model_cls=SamModel,
            debug_dir=debug_dir,
        )

    regrouped_labels = _merge_face_detection_candidates_into_labels(len(projection_mesh.faces), candidates)
    regrouped_labels = _cleanup_ai_labels(regrouped_labels, projection_mesh.face_adjacency)
    _write_ai_debug_report(debug_dir, settings, candidates, regrouped_labels, len(projection_mesh.faces))
    segments = _meshes_from_labels_for_export(export_mesh, regrouped_labels, include_residual=settings.ai_export_residual)
    return SegmentationResult(
        segments=segments,
        face_labels=regrouped_labels,
        boundary_scores=np.zeros(len(projection_mesh.face_adjacency), dtype=np.float32),
    )


def _resolve_ai_cache_dir(settings: AppSettings, source_path: Path | None) -> Path:
    configured = Path(settings.ai_cache_dir).expanduser()
    if configured.is_absolute():
        return configured
    base = Path.cwd()
    return (base / configured).resolve()


def _resolve_ai_debug_dir(source_path: Path | None) -> Path:
    stem = Path(source_path).stem if source_path is not None else "latest"
    safe_stem = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in stem).strip("_") or "latest"
    base_dir = Path(source_path).expanduser().resolve().parent if source_path is not None else Path.cwd()
    return (base_dir / ".ai-debug" / safe_stem).resolve()


def _copy_debug_views(source_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for path in source_dir.glob("*"):
        if path.is_file():
            shutil.copy2(path, target_dir / path.name)


def _load_projection_mesh(path: Path, fallback: trimesh.Trimesh) -> trimesh.Trimesh:
    if not path.exists():
        return fallback
    loaded = trimesh.load(path, force="scene")
    if isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        geometries = [geometry for geometry in loaded.geometry.values() if isinstance(geometry, trimesh.Trimesh)]
        if not geometries:
            return fallback
        mesh = trimesh.util.concatenate(geometries)
    mesh.remove_unreferenced_vertices()
    return mesh


def _meshes_from_labels_for_export(
    mesh: trimesh.Trimesh,
    labels: np.ndarray,
    include_residual: bool,
) -> list[trimesh.Trimesh]:
    segments: list[trimesh.Trimesh] = []
    for label in np.unique(labels):
        if int(label) < 0:
            continue
        if int(label) == 0 and not include_residual:
            continue
        face_indices = np.flatnonzero(labels == label)
        if len(face_indices) < 4:
            continue
        segment = mesh.submesh([face_indices], append=True, repair=True)
        if segment is None or len(segment.faces) == 0:
            continue
        if float(segment.area) <= 1e-8:
            continue
        try:
            trimesh.repair.fill_holes(segment)
        except BaseException:
            pass
        segments.append(segment)
    return segments


def _render_with_blender(source: Path, output_dir: Path, mode: str, view_count: int, blender_executable: str) -> None:
    script_path = Path(__file__).with_name("blender_render_views.py")
    command = [
        blender_executable,
        "--background",
        "--python",
        str(script_path),
        "--",
        str(source),
        str(output_dir),
        mode,
        str(view_count),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Blender render step failed for mode '{mode}'.\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
    expected_metadata = output_dir / "views.json"
    if not expected_metadata.exists():
        raise RuntimeError(
            f"Blender render step did not create {expected_metadata} for mode '{mode}'.\n"
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
    if mode in {"textured", "face_ids"} and not (output_dir / "render_mesh.glb").exists():
        raise RuntimeError(
            f"Blender render step did not create {output_dir / 'render_mesh.glb'} for mode '{mode}'.\n"
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )


def _choose_torch_device(preferred: str):
    import torch

    normalized = (preferred or "cuda").strip().lower()
    if normalized == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _detect_candidates(
    image_dir: Path,
    face_id_dir: Path,
    mesh: trimesh.Trimesh,
    settings: AppSettings,
    cache_dir: Path,
    torch_device,
    grounding_processor_cls,
    grounding_model_cls,
    sam_processor_cls,
    sam_model_cls,
    debug_dir: Path | None = None,
) -> list[FaceDetectionCandidate]:
    import torch

    labels = list(settings.ai_labels) if settings.ai_labels else []
    if not labels:
        raise RuntimeError("AI segmentation requires at least one configured object label.")
    prompt = ". ".join(labels) + "."
    view_metadata = _load_view_metadata(image_dir / "views.json")

    grounding_processor = grounding_processor_cls.from_pretrained(settings.ai_grounding_model_id, cache_dir=str(cache_dir))
    grounding_model = grounding_model_cls.from_pretrained(settings.ai_grounding_model_id, cache_dir=str(cache_dir)).to(torch_device)
    grounding_model.eval()

    sam_processor = sam_processor_cls.from_pretrained(settings.ai_sam_model_id, cache_dir=str(cache_dir))
    sam_model = sam_model_cls.from_pretrained(settings.ai_sam_model_id, cache_dir=str(cache_dir)).to(torch_device)
    sam_model.eval()

    candidates: list[FaceDetectionCandidate] = []
    detection_debug: list[dict[str, object]] = []
    overlays_dir = debug_dir / "overlays" if debug_dir is not None else None
    masks_dir = debug_dir / "masks" if debug_dir is not None else None
    if overlays_dir is not None:
        overlays_dir.mkdir(parents=True, exist_ok=True)
    if masks_dir is not None:
        masks_dir.mkdir(parents=True, exist_ok=True)
    for image_path in sorted(image_dir.glob("view_*.png")):
        camera = view_metadata.get(image_path.name)
        if camera is None:
            continue

        image = Image.open(image_path).convert("RGB")
        face_id_path = face_id_dir / image_path.name
        id_image = np.asarray(Image.open(face_id_path).convert("RGB")) if face_id_path.exists() else None
        target_sizes = [image.size[::-1]]

        grounding_inputs = grounding_processor(images=image, text=prompt, return_tensors="pt")
        grounding_inputs = {key: value.to(torch_device) for key, value in grounding_inputs.items()}
        with torch.no_grad():
            outputs = grounding_model(**grounding_inputs)
        detections = grounding_processor.post_process_grounded_object_detection(
            outputs,
            grounding_inputs["input_ids"],
            threshold=settings.ai_detection_threshold,
            text_threshold=settings.ai_text_threshold,
            target_sizes=target_sizes,
        )[0]

        boxes = detections.get("boxes")
        scores = detections.get("scores")
        text_labels = detections.get("text_labels") or detections.get("labels") or []
        if boxes is None or len(boxes) == 0:
            detection_debug.append({"view": image_path.name, "detections": []})
            continue

        input_boxes = [[[float(v) for v in box.tolist()] for box in boxes]]
        sam_inputs = sam_processor(images=image, input_boxes=input_boxes, return_tensors="pt")
        sam_inputs = {key: value.to(torch_device) for key, value in sam_inputs.items()}
        with torch.no_grad():
            sam_outputs = sam_model(**sam_inputs, multimask_output=False)
        post_masks = sam_processor.image_processor.post_process_masks(
            sam_outputs.pred_masks.cpu(),
            sam_inputs["original_sizes"].cpu(),
            sam_inputs["reshaped_input_sizes"].cpu(),
        )
        masks = post_masks[0].squeeze(1).numpy()

        view_detections: list[dict[str, object]] = []
        overlay = image.convert("RGBA")
        for index, mask in enumerate(masks):
            binary_mask = mask > settings.ai_mask_threshold
            if id_image is not None:
                face_counts = _face_counts_from_mask(binary_mask, id_image, len(mesh.faces))
                projection_method = "face_id"
            else:
                face_counts = _face_counts_from_mask_raycast(binary_mask, mesh, camera, image.size)
                projection_method = "raycast"
            label = str(text_labels[index])
            box_values = [float(v) for v in boxes[index].tolist()]
            score = float(scores[index])
            mask_pixels = int(np.sum(binary_mask))
            color = _debug_color(index)
            view_detections.append(
                {
                    "label": label,
                    "score": score,
                    "box": box_values,
                    "mask_pixels": mask_pixels,
                    "projected_faces": len(face_counts),
                    "projection_method": projection_method,
                }
            )
            if overlays_dir is not None:
                mask_image = Image.fromarray((binary_mask.astype(np.uint8) * 100), mode="L")
                color_layer = Image.new("RGBA", image.size, (*color, 0))
                color_layer.putalpha(mask_image)
                overlay = Image.alpha_composite(overlay, color_layer)
                x0, y0, x1, y1 = box_values
                overlay_draw = ImageDraw.Draw(overlay, "RGBA")
                overlay_draw.rectangle((x0, y0, x1, y1), outline=(*color, 255), width=3)
                overlay_draw.text((x0 + 4, max(0, y0 - 16)), f"{index}:{label} {score:.2f}", fill=(*color, 255))
            if masks_dir is not None:
                mask_preview = Image.new("RGBA", image.size, (0, 0, 0, 0))
                mask_alpha = Image.fromarray((binary_mask.astype(np.uint8) * 220), mode="L")
                mask_preview.paste(Image.new("RGBA", image.size, (*color, 255)), mask=mask_alpha)
                safe_label = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in label)[:60]
                mask_preview.save(masks_dir / f"{image_path.stem}_{index:02d}_{safe_label}.png")
            if not face_counts:
                continue
            candidates.append(
                FaceDetectionCandidate(
                    label=label,
                    normalized_label=_normalize_ai_label(label),
                    score=score,
                    face_counts=face_counts,
                    view_name=image_path.name,
                )
            )
        detection_debug.append({"view": image_path.name, "detections": view_detections})
        if overlays_dir is not None:
            overlay.save(overlays_dir / image_path.name)

    if debug_dir is not None:
        (debug_dir / "detections.json").write_text(json.dumps(detection_debug, indent=2), encoding="utf-8")
    return candidates


def _debug_color(index: int) -> tuple[int, int, int]:
    palette = (
        (255, 80, 0),
        (0, 170, 255),
        (120, 220, 0),
        (255, 0, 180),
        (255, 190, 0),
        (130, 90, 255),
        (0, 210, 170),
        (255, 90, 120),
    )
    return palette[index % len(palette)]


def _cleanup_ai_labels(labels: np.ndarray, face_adjacency: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int32)
    if not np.any(labels > 0):
        return labels

    original_labels = labels.copy()
    face_adjacency = np.asarray(face_adjacency, dtype=np.int64)
    if face_adjacency.size == 0:
        return original_labels

    adjacency: list[list[int]] = [[] for _ in range(len(labels))]
    for first, second in face_adjacency:
        if first < 0 or second < 0 or first >= len(labels) or second >= len(labels):
            continue
        adjacency[int(first)].append(int(second))
        adjacency[int(second)].append(int(first))

    cleaned = np.zeros_like(labels, dtype=np.int32)
    next_label = 1
    for label in (int(value) for value in np.unique(labels) if int(value) > 0):
        label_faces = np.flatnonzero(labels == label)
        if len(label_faces) == 0:
            continue

        visited = np.zeros(len(labels), dtype=bool)
        components: list[list[int]] = []
        for face_index in label_faces:
            if visited[int(face_index)]:
                continue
            stack = [int(face_index)]
            visited[int(face_index)] = True
            component = []
            while stack:
                node = stack.pop()
                component.append(node)
                for neighbor in adjacency[node]:
                    if not visited[neighbor] and int(labels[neighbor]) == label:
                        visited[neighbor] = True
                        stack.append(neighbor)
            components.append(component)

        if not components:
            continue
        min_keep_faces = max(30, min(220, int(len(label_faces) * 0.01)))
        kept_any = False
        for component in sorted(components, key=len, reverse=True):
            if len(component) < min_keep_faces:
                continue
            cleaned[np.asarray(component, dtype=np.int64)] = next_label
            next_label += 1
            kept_any = True
        if not kept_any:
            cleaned[label_faces] = next_label
            next_label += 1

    if not np.any(cleaned > 0):
        return original_labels
    return cleaned


def _write_ai_debug_report(
    debug_dir: Path,
    settings: AppSettings,
    candidates: list[FaceDetectionCandidate],
    labels: np.ndarray,
    face_count: int,
) -> None:
    label_counts = {
        str(int(label)): int(np.sum(labels == label))
        for label in np.unique(labels)
    }
    report = {
        "backend": "grounded_sam_hf",
        "debug_dir": str(debug_dir),
        "prompt_labels": list(settings.ai_labels),
        "thresholds": {
            "detection": settings.ai_detection_threshold,
            "text": settings.ai_text_threshold,
            "mask": settings.ai_mask_threshold,
        },
        "render_views": settings.ai_render_views,
        "export_residual": settings.ai_export_residual,
        "face_count": face_count,
        "raw_projected_candidates": len(candidates),
        "candidate_summary": [
            {
                "label": candidate.label,
                "normalized_label": candidate.normalized_label,
                "score": candidate.score,
                "view": candidate.view_name,
                "projected_faces": len(candidate.face_counts),
            }
            for candidate in candidates
        ],
        "final_label_counts": label_counts,
        "final_detected_segments_without_residual": max(0, len([label for label in np.unique(labels) if int(label) != 0])),
        "export_note": (
            "Label 0 is residual/background and is exported as scene remainder."
            if settings.ai_export_residual
            else "Label 0 is residual/background and is not exported as an object segment."
        ),
    }
    (debug_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def _load_view_metadata(path: Path) -> dict[str, dict[str, list[float]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(item["file"]): item for item in raw if "file" in item}


def _face_counts_from_mask(
    binary_mask: np.ndarray,
    id_image: np.ndarray,
    face_count: int,
) -> dict[int, int]:
    if binary_mask.ndim == 3:
        binary_mask = binary_mask[..., 0]
    masked_pixels = id_image[binary_mask]
    if len(masked_pixels) == 0:
        return {}

    encoded = (
        masked_pixels[:, 0].astype(np.int64) * 65536
        + masked_pixels[:, 1].astype(np.int64) * 256
        + masked_pixels[:, 2].astype(np.int64)
    )
    face_ids = encoded - 1
    valid = (encoded > 0) & (face_ids >= 0) & (face_ids < face_count)
    if not np.any(valid):
        return {}

    unique_face_ids, counts = np.unique(face_ids[valid], return_counts=True)
    accepted: dict[int, int] = {}
    for face_id, count in zip(unique_face_ids, counts):
        if int(count) < 3:
            continue
        accepted[int(face_id)] = int(count)
    return accepted


def _face_counts_from_mask_raycast(
    binary_mask: np.ndarray,
    mesh: trimesh.Trimesh,
    camera: dict[str, list[float]],
    image_size: tuple[int, int],
    max_rays: int = 12000,
) -> dict[int, int]:
    if binary_mask.ndim == 3:
        binary_mask = binary_mask[..., 0]
    ys, xs = np.nonzero(binary_mask)
    if len(xs) == 0:
        return {}

    if len(xs) > max_rays:
        chosen = np.linspace(0, len(xs) - 1, num=max_rays, dtype=np.int64)
        xs = xs[chosen]
        ys = ys[chosen]

    width, height = image_size
    focal = 45.0 / 36.0 * float(width)
    camera_location = np.asarray(camera["location"], dtype=np.float64)
    min_corner, max_corner = np.asarray(mesh.bounds[0], dtype=np.float64), np.asarray(mesh.bounds[1], dtype=np.float64)
    target = (min_corner + max_corner) * 0.5
    forward = target - camera_location
    forward /= max(np.linalg.norm(forward), 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    right /= max(np.linalg.norm(right), 1e-12)
    up = np.cross(right, forward)
    up /= max(np.linalg.norm(up), 1e-12)

    x_camera = (xs.astype(np.float64) + 0.5 - width * 0.5) / focal
    y_camera = -(ys.astype(np.float64) + 0.5 - height * 0.5) / focal
    ray_directions = (
        right.reshape(1, 3) * x_camera.reshape(-1, 1)
        + up.reshape(1, 3) * y_camera.reshape(-1, 1)
        + forward.reshape(1, 3)
    )
    ray_directions /= np.linalg.norm(ray_directions, axis=1, keepdims=True)
    ray_origins = np.repeat(camera_location.reshape(1, 3), len(ray_directions), axis=0)

    hit_faces = mesh.ray.intersects_first(ray_origins, ray_directions)
    hit_faces = hit_faces[hit_faces >= 0]
    if len(hit_faces) == 0:
        return {}

    unique_face_ids, counts = np.unique(hit_faces.astype(np.int64), return_counts=True)
    return {int(face_id): int(count) for face_id, count in zip(unique_face_ids, counts) if int(count) >= 1}


def _merge_face_detection_candidates_into_labels(
    face_count: int,
    detection_candidates: list[FaceDetectionCandidate],
) -> np.ndarray:
    if not detection_candidates:
        return np.zeros(face_count, dtype=np.int32)

    detection_graph = nx.Graph()
    detection_graph.add_nodes_from(range(len(detection_candidates)))
    for left in range(len(detection_candidates)):
        for right in range(left + 1, len(detection_candidates)):
            if detection_candidates[left].normalized_label != detection_candidates[right].normalized_label:
                continue
            detection_graph.add_edge(left, right)

    min_candidate_faces = min(80, max(1, int(face_count * 0.001)))
    merged_candidates: list[tuple[str, dict[int, float]]] = []
    for component in nx.connected_components(detection_graph):
        merged_counts: dict[int, float] = {}
        normalized_label = ""
        for detection_index in component:
            candidate = detection_candidates[detection_index]
            normalized_label = candidate.normalized_label
            priority = _label_priority(candidate.normalized_label)
            for face_id, count in candidate.face_counts.items():
                merged_counts[face_id] = merged_counts.get(face_id, 0.0) + float(count) * candidate.score * priority
        if len(merged_counts) < min_candidate_faces:
            continue
        merged_candidates.append((normalized_label, merged_counts))

    new_labels = np.zeros(face_count, dtype=np.int32)
    best_scores = np.zeros(face_count, dtype=np.float32)
    for label_index, (_, face_scores) in enumerate(merged_candidates, start=1):
        for face_id, score in face_scores.items():
            if score > best_scores[face_id]:
                best_scores[face_id] = score
                new_labels[face_id] = label_index
    min_final_faces = min(120, max(1, int(face_count * 0.001)))
    for label in np.unique(new_labels):
        if int(label) == 0:
            continue
        if int(np.sum(new_labels == label)) < min_final_faces:
            new_labels[new_labels == label] = 0
    return _reindex_labels(new_labels)


def _normalize_ai_label(label: str) -> str:
    normalized = label.strip().lower().replace("-", " ")
    if "paper" in normalized and ("towel" in normalized or "roll" in normalized):
        return "paper_towel_roll"
    if "oil" in normalized and "bottle" in normalized:
        return "oil_bottle"
    if "tea" in normalized and ("box" in normalized or "pack" in normalized):
        return "tea_box"
    if "coffee" in normalized or "tin" in normalized:
        return "coffee_can"
    if "can" in normalized:
        return "can"
    if "bottle" in normalized:
        return "bottle"
    if "box" in normalized or "pack" in normalized:
        return "box"
    if "stool" in normalized or "chair" in normalized:
        return "stool"
    return normalized


def _label_priority(normalized_label: str) -> float:
    if normalized_label in {"stool", "table", "desk", "floor", "wall"}:
        return 0.85
    if normalized_label:
        return 1.25
    return 1.0
