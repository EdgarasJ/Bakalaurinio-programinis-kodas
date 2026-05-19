from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib

from .segmentation import SegmentationConfig


DEFAULT_SETTINGS_PATH = Path("settings.toml")
DEFAULT_AI_LABELS = (
    "stool",
    "paper towel roll",
    "coffee tin can",
    "coffee can",
    "tea box",
    "box of tea",
    "cooking oil bottle",
    "oil bottle",
)


@dataclass(slots=True)
class AppSettings:
    blender_executable: str = "blender"
    report_path: str | None = None
    segmentation_backend: str = "classical"
    ai_device: str = "cuda"
    ai_labels: tuple[str, ...] = DEFAULT_AI_LABELS
    ai_cache_dir: str = ".ai-cache"
    ai_grounding_model_id: str = "IDEA-Research/grounding-dino-base"
    ai_sam_model_id: str = "facebook/sam-vit-base"
    ai_detection_threshold: float = 0.2
    ai_text_threshold: float = 0.2
    ai_mask_threshold: float = 0.5
    ai_render_views: int = 8
    ai_export_residual: bool = True
    angle_threshold: float = 15.0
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
    max_object_segments_per_plane: int = 5
    projection_cell_ratio: float = 0.035
    candidate_keep_threshold: float = 0.42

    def resolve_blender_executable(self, settings_path: str | Path | None = None) -> str:
        executable = self.blender_executable.strip() or "blender"
        if executable == "blender":
            return executable
        configured = Path(executable).expanduser()
        if configured.is_absolute():
            return str(configured)
        if settings_path is None:
            return str(configured)
        return str((Path(settings_path).expanduser().resolve().parent / configured).resolve())

    def to_segmentation_config(self) -> SegmentationConfig:
        return SegmentationConfig(
            angle_threshold_degrees=self.angle_threshold,
            color_threshold=self.color_threshold,
            geometry_weight=self.geometry_weight,
            color_weight=self.color_weight,
            combined_threshold=self.combined_threshold,
            min_segment_faces=self.min_segment_faces,
            coarse_target_segments=self.coarse_target_segments,
            coarse_cluster_count=self.coarse_cluster_count,
            coarse_min_region_faces=self.coarse_min_region_faces,
            coarse_trigger_ratio=self.coarse_trigger_ratio,
            proxy_smoothing_iterations=self.proxy_smoothing_iterations,
            proxy_smoothing_lambda=self.proxy_smoothing_lambda,
            plane_normal_threshold=self.plane_normal_threshold,
            plane_min_area_ratio=self.plane_min_area_ratio,
            plane_height_ratio=self.plane_height_ratio,
            plane_interior_ratio=self.plane_interior_ratio,
            object_contact_ratio_max=self.object_contact_ratio_max,
            object_min_faces=self.object_min_faces,
            max_object_segments_per_plane=self.max_object_segments_per_plane,
            projection_cell_ratio=self.projection_cell_ratio,
            candidate_keep_threshold=self.candidate_keep_threshold,
        )

    def to_toml(self) -> str:
        report_path = self.report_path or ""
        lines = [
            "[app]",
            f'blender_executable = "{_escape_toml_string(self.blender_executable)}"',
            f'report_path = "{_escape_toml_string(report_path)}"',
            f'segmentation_backend = "{_escape_toml_string(self.segmentation_backend)}"',
            f'ai_device = "{_escape_toml_string(self.ai_device)}"',
            f'ai_labels = {_toml_string_array(self.ai_labels)}',
            f'ai_cache_dir = "{_escape_toml_string(self.ai_cache_dir)}"',
            f'ai_grounding_model_id = "{_escape_toml_string(self.ai_grounding_model_id)}"',
            f'ai_sam_model_id = "{_escape_toml_string(self.ai_sam_model_id)}"',
            f'ai_detection_threshold = {self.ai_detection_threshold}',
            f'ai_text_threshold = {self.ai_text_threshold}',
            f'ai_mask_threshold = {self.ai_mask_threshold}',
            f'ai_render_views = {self.ai_render_views}',
            f"ai_export_residual = {_toml_bool(self.ai_export_residual)}",
            "",
            "[segmentation]",
            f"angle_threshold = {self.angle_threshold}",
            f"color_threshold = {self.color_threshold}",
            f"geometry_weight = {self.geometry_weight}",
            f"color_weight = {self.color_weight}",
            f"combined_threshold = {self.combined_threshold}",
            f"min_segment_faces = {self.min_segment_faces}",
            f"coarse_target_segments = {self.coarse_target_segments}",
            f"coarse_cluster_count = {self.coarse_cluster_count}",
            f"coarse_min_region_faces = {self.coarse_min_region_faces}",
            f"coarse_trigger_ratio = {self.coarse_trigger_ratio}",
            f"proxy_smoothing_iterations = {self.proxy_smoothing_iterations}",
            f"proxy_smoothing_lambda = {self.proxy_smoothing_lambda}",
            f"plane_normal_threshold = {self.plane_normal_threshold}",
            f"plane_min_area_ratio = {self.plane_min_area_ratio}",
            f"plane_height_ratio = {self.plane_height_ratio}",
            f"plane_interior_ratio = {self.plane_interior_ratio}",
            f"object_contact_ratio_max = {self.object_contact_ratio_max}",
            f"object_min_faces = {self.object_min_faces}",
            f"max_object_segments_per_plane = {self.max_object_segments_per_plane}",
            f"projection_cell_ratio = {self.projection_cell_ratio}",
            f"candidate_keep_threshold = {self.candidate_keep_threshold}",
            "",
        ]
        return "\n".join(lines)


def load_settings(path: str | Path | None) -> AppSettings:
    settings_path = Path(path or DEFAULT_SETTINGS_PATH).expanduser().resolve()
    if not settings_path.exists():
        return AppSettings()

    with settings_path.open("rb") as handle:
        data = tomllib.load(handle)

    app_data = data.get("app", {})
    segmentation_data = data.get("segmentation", {})

    return AppSettings(
        blender_executable=str(app_data.get("blender_executable", "blender")),
        report_path=_optional_string(app_data.get("report_path")),
        segmentation_backend=_supported_backend(str(app_data.get("segmentation_backend", "classical"))),
        ai_device=str(app_data.get("ai_device", "cuda")),
        ai_labels=tuple(_string_list(app_data.get("ai_labels", DEFAULT_AI_LABELS))),
        ai_cache_dir=str(app_data.get("ai_cache_dir", ".ai-cache")),
        ai_grounding_model_id=str(app_data.get("ai_grounding_model_id", "IDEA-Research/grounding-dino-base")),
        ai_sam_model_id=str(app_data.get("ai_sam_model_id", "facebook/sam-vit-base")),
        ai_detection_threshold=float(app_data.get("ai_detection_threshold", 0.2)),
        ai_text_threshold=float(app_data.get("ai_text_threshold", 0.2)),
        ai_mask_threshold=float(app_data.get("ai_mask_threshold", 0.5)),
        ai_render_views=int(app_data.get("ai_render_views", 8)),
        ai_export_residual=bool(app_data.get("ai_export_residual", True)),
        angle_threshold=float(segmentation_data.get("angle_threshold", 15.0)),
        color_threshold=float(segmentation_data.get("color_threshold", 0.25)),
        geometry_weight=float(segmentation_data.get("geometry_weight", 0.65)),
        color_weight=float(segmentation_data.get("color_weight", 0.35)),
        combined_threshold=float(segmentation_data.get("combined_threshold", 0.55)),
        min_segment_faces=int(segmentation_data.get("min_segment_faces", 300)),
        coarse_target_segments=int(segmentation_data.get("coarse_target_segments", 6)),
        coarse_cluster_count=int(segmentation_data.get("coarse_cluster_count", 8)),
        coarse_min_region_faces=int(segmentation_data.get("coarse_min_region_faces", 300)),
        coarse_trigger_ratio=float(segmentation_data.get("coarse_trigger_ratio", 0.82)),
        proxy_smoothing_iterations=int(segmentation_data.get("proxy_smoothing_iterations", 10)),
        proxy_smoothing_lambda=float(segmentation_data.get("proxy_smoothing_lambda", 0.18)),
        plane_normal_threshold=float(segmentation_data.get("plane_normal_threshold", 0.94)),
        plane_min_area_ratio=float(segmentation_data.get("plane_min_area_ratio", 0.001)),
        plane_height_ratio=float(segmentation_data.get("plane_height_ratio", 0.02)),
        plane_interior_ratio=float(segmentation_data.get("plane_interior_ratio", 0.12)),
        object_contact_ratio_max=float(segmentation_data.get("object_contact_ratio_max", 0.18)),
        object_min_faces=int(segmentation_data.get("object_min_faces", 250)),
        max_object_segments_per_plane=int(segmentation_data.get("max_object_segments_per_plane", 5)),
        projection_cell_ratio=float(segmentation_data.get("projection_cell_ratio", 0.035)),
        candidate_keep_threshold=float(segmentation_data.get("candidate_keep_threshold", 0.42)),
    )


def save_settings(settings: AppSettings, path: str | Path | None = None) -> Path:
    settings_path = Path(path or DEFAULT_SETTINGS_PATH).expanduser().resolve()
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(settings.to_toml(), encoding="utf-8")
    return settings_path


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _escape_toml_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _toml_string_array(values: tuple[str, ...]) -> str:
    return "[" + ", ".join(f'"{_escape_toml_string(value)}"' for value in values) + "]"


def _toml_bool(value: bool) -> str:
    return "true" if value else "false"


def _supported_backend(value: str) -> str:
    normalized = (value or "").strip().lower()
    if normalized in {"classical", "grounded_sam_hf"}:
        return normalized
    if normalized in {"grounded_sam", "grounded_sam2"}:
        return "grounded_sam_hf"
    return "grounded_sam_hf"


def _string_list(value: object) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []
