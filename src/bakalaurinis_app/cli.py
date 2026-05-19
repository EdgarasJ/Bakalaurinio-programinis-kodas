from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ai_backend import inspect_ai_backend
from .ai_segmentation import download_ai_models, segment_mesh_with_grounded_sam
from .io import export_segments_scene, load_combined_mesh
from .segmentation import SegmentationConfig, segment_mesh
from .settings import DEFAULT_SETTINGS_PATH, load_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Segment a 3D model into separate objects.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    segment_parser = subparsers.add_parser("segment", help="Run mesh segmentation.")
    segment_parser.add_argument("input_path", help="Path to input 3D model.")
    segment_parser.add_argument("output_path", help="Path to output scene file, e.g. output.glb.")
    segment_parser.add_argument(
        "--settings",
        type=Path,
        default=DEFAULT_SETTINGS_PATH,
        help="Path to TOML settings file.",
    )
    segment_parser.add_argument(
        "--blender-executable",
        default=None,
        help="Path to Blender executable for FBX import/export bridge.",
    )
    segment_parser.add_argument("--angle-threshold", type=float, default=None, help="Sharp-edge threshold in degrees.")
    segment_parser.add_argument(
        "--color-threshold",
        type=float,
        default=None,
        help="Normalized RGB difference threshold from 0.0 to 1.0.",
    )
    segment_parser.add_argument("--geometry-weight", type=float, default=None, help="Weight of geometry signal.")
    segment_parser.add_argument("--color-weight", type=float, default=None, help="Weight of color signal.")
    segment_parser.add_argument(
        "--combined-threshold",
        type=float,
        default=None,
        help="Boundary score above this value becomes a split.",
    )
    segment_parser.add_argument(
        "--min-segment-faces",
        type=int,
        default=None,
        help="Small segments below this size are merged into neighbors.",
    )
    segment_parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Optional JSON file with segmentation statistics.",
    )
    gui_parser = subparsers.add_parser("gui", help="Launch the desktop GUI.")
    gui_parser.add_argument(
        "--settings",
        type=Path,
        default=DEFAULT_SETTINGS_PATH,
        help="Path to TOML settings file.",
    )
    ai_status_parser = subparsers.add_parser("ai-status", help="Check optional AI backend availability.")
    ai_status_parser.add_argument(
        "--settings",
        type=Path,
        default=DEFAULT_SETTINGS_PATH,
        help="Path to TOML settings file.",
    )
    ai_download_parser = subparsers.add_parser("ai-download-models", help="Download AI model weights into local cache.")
    ai_download_parser.add_argument(
        "--settings",
        type=Path,
        default=DEFAULT_SETTINGS_PATH,
        help="Path to TOML settings file.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "gui":
        from .gui import launch_gui

        launch_gui(args.settings)
        return

    if args.command == "ai-status":
        settings_path = Path(args.settings).expanduser().resolve()
        settings = load_settings(settings_path)
        status = inspect_ai_backend(settings.segmentation_backend)
        print(f"Backend: {status.backend}")
        print(f"Available: {status.available}")
        print(status.summary)
        print(f"Blender executable: {settings.resolve_blender_executable(settings_path)}")
        if status.missing_packages:
            print("Missing packages: " + ", ".join(status.missing_packages))
        if status.recommended_labels:
            print("Suggested labels: " + ", ".join(status.recommended_labels))
        return

    if args.command == "ai-download-models":
        settings_path = Path(args.settings).expanduser().resolve()
        settings = load_settings(settings_path)
        status = inspect_ai_backend(settings.segmentation_backend)
        if settings.segmentation_backend == "classical":
            raise RuntimeError("Set segmentation_backend to 'grounded_sam_hf' in settings.toml before downloading AI models.")
        if not status.available:
            missing_text = ", ".join(status.missing_packages) or "required AI packages"
            raise RuntimeError(f"Cannot download AI models because AI packages are missing: {missing_text}")
        configured_cache = Path(settings.ai_cache_dir).expanduser()
        cache_dir = download_ai_models(
            settings,
            configured_cache if configured_cache.is_absolute() else (settings_path.parent / configured_cache).resolve(),
        )
        print(f"AI models downloaded to: {cache_dir}")
        return

    if args.command == "segment":
        settings_path = Path(args.settings).expanduser().resolve()
        settings = load_settings(settings_path)
        backend_status = inspect_ai_backend(settings.segmentation_backend)
        if settings.segmentation_backend != "classical" and not backend_status.available:
            missing_text = ", ".join(backend_status.missing_packages) or "required AI packages"
            raise RuntimeError(
                f"Selected segmentation backend '{settings.segmentation_backend}' is not available. "
                f"Missing: {missing_text}. Run 'bakalaurinis-app ai-status' for details."
            )
        config = settings.to_segmentation_config()
        config.angle_threshold_degrees = _value_or_default(args.angle_threshold, config.angle_threshold_degrees)
        config.color_threshold = _value_or_default(args.color_threshold, config.color_threshold)
        config.geometry_weight = _value_or_default(args.geometry_weight, config.geometry_weight)
        config.color_weight = _value_or_default(args.color_weight, config.color_weight)
        config.combined_threshold = _value_or_default(args.combined_threshold, config.combined_threshold)
        config.min_segment_faces = _value_or_default(args.min_segment_faces, config.min_segment_faces)
        blender_executable = _value_or_default(args.blender_executable, settings.resolve_blender_executable(settings_path))
        report_path = _resolve_report_path(args.report_path, settings.report_path, settings_path)

        loaded = load_combined_mesh(args.input_path, blender_executable=blender_executable)
        if settings.segmentation_backend in {"grounded_sam_hf", "grounded_sam", "grounded_sam2"}:
            result = segment_mesh_with_grounded_sam(
                loaded.mesh,
                settings=settings,
                blender_executable=blender_executable,
                source_path=loaded.source_path,
            )
        else:
            result = segment_mesh(loaded.mesh, config)
        output_path = export_segments_scene(result.segments, args.output_path, blender_executable=blender_executable)

        print(f"Input: {loaded.source_path}")
        print(f"Output: {output_path}")
        print(f"Detected segments: {len(result.segments)}")

        if report_path is not None:
            report = {
                "input_path": str(loaded.source_path),
                "output_path": str(output_path),
                "segments": len(result.segments),
                "faces_per_segment": [int(len(segment.faces)) for segment in result.segments],
                "settings_path": str(settings_path),
                "config": {
                    "angle_threshold_degrees": config.angle_threshold_degrees,
                    "color_threshold": config.color_threshold,
                    "geometry_weight": config.geometry_weight,
                    "color_weight": config.color_weight,
                    "combined_threshold": config.combined_threshold,
                    "min_segment_faces": config.min_segment_faces,
                    "coarse_target_segments": config.coarse_target_segments,
                    "coarse_cluster_count": config.coarse_cluster_count,
                    "coarse_min_region_faces": config.coarse_min_region_faces,
                    "coarse_trigger_ratio": config.coarse_trigger_ratio,
                    "proxy_smoothing_iterations": config.proxy_smoothing_iterations,
                    "proxy_smoothing_lambda": config.proxy_smoothing_lambda,
                    "plane_normal_threshold": config.plane_normal_threshold,
                    "plane_min_area_ratio": config.plane_min_area_ratio,
                    "plane_height_ratio": config.plane_height_ratio,
                    "plane_interior_ratio": config.plane_interior_ratio,
                    "object_contact_ratio_max": config.object_contact_ratio_max,
                    "object_min_faces": config.object_min_faces,
                    "max_object_segments_per_plane": config.max_object_segments_per_plane,
                    "projection_cell_ratio": config.projection_cell_ratio,
                    "candidate_keep_threshold": config.candidate_keep_threshold,
                    "segmentation_backend": settings.segmentation_backend,
                    "ai_device": settings.ai_device,
                    "ai_labels": list(settings.ai_labels),
                    "blender_executable": blender_executable,
                },
            }
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Report: {report_path.resolve()}")


def _value_or_default(value: object, default: object) -> object:
    return default if value is None else value


def _resolve_report_path(cli_report_path: Path | None, settings_report_path: str | None, settings_path: Path) -> Path | None:
    if cli_report_path is not None:
        return cli_report_path.expanduser().resolve()
    if not settings_report_path:
        return None

    configured_path = Path(settings_report_path).expanduser()
    if configured_path.is_absolute():
        return configured_path
    return (settings_path.parent / configured_path).resolve()


if __name__ == "__main__":
    main()
