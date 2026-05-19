from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
from typing import Callable

import numpy as np
from PIL import Image


FACE_NAMES = ("front", "back", "left", "right", "top", "down")


@dataclass(slots=True)
class VideoMetadata:
    fps: float | None
    frame_count: int | None
    duration_seconds: float | None


@dataclass(slots=True)
class MediaPreparationResult:
    saved_images: list[Path]
    cubemap_images: list[Path]
    video_fps: float | None = None


@dataclass(slots=True)
class ProgressUpdate:
    phase: str
    processed: int
    total: int | None
    current_item: str = ""
    outputs_written: int = 0
    expected_outputs: int | None = None


ProgressCallback = Callable[[ProgressUpdate], None]


def detect_video_metadata(video_path: str | Path) -> VideoMetadata:
    path = Path(video_path).expanduser().resolve()
    try:
        import imageio.v2 as imageio
    except ImportError:
        return VideoMetadata(fps=None, frame_count=None, duration_seconds=None)

    reader = None
    try:
        reader = imageio.get_reader(path)
        metadata = reader.get_meta_data()
        fps = metadata.get("fps")
        frame_count = metadata.get("nframes")
        duration_seconds = metadata.get("duration")
    except Exception:
        return VideoMetadata(fps=None, frame_count=None, duration_seconds=None)
    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass

    fps_value = _safe_finite_float(fps)
    frame_count_value = _safe_non_negative_int(frame_count)
    duration_seconds_value = _safe_finite_float(duration_seconds)
    return VideoMetadata(fps=fps_value, frame_count=frame_count_value, duration_seconds=duration_seconds_value)


def prepare_photo_files(
    image_paths: list[str | Path],
    output_directory: str | Path,
    equirectangular: bool = False,
    progress_callback: ProgressCallback | None = None,
    *,
    cubemaps_in_single_folder: bool = False,
) -> MediaPreparationResult:
    destination = Path(output_directory).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    saved_images: list[Path] = []
    cubemap_images: list[Path] = []
    total_inputs = len(image_paths)
    expected_outputs = total_inputs * (7 if equirectangular else 1)
    for image_path in image_paths:
        source = Path(image_path).expanduser().resolve()
        copied = _copy_with_unique_name(source, destination)
        saved_images.append(copied)
        _emit_progress(
            progress_callback,
            ProgressUpdate(
                phase="Kopijuojamos nuotraukos",
                processed=len(saved_images),
                total=total_inputs,
                current_item=source.name,
                outputs_written=len(saved_images) + len(cubemap_images),
                expected_outputs=expected_outputs,
            ),
        )
        if equirectangular:
            cubemap_directory = destination / "cubemap" if cubemaps_in_single_folder else destination / f"{copied.stem}_views"
            cubemap_images.extend(split_equirectangular_image(copied, cubemap_directory))
            _emit_progress(
                progress_callback,
                ProgressUpdate(
                    phase="Skaidomos 360 nuotraukos",
                    processed=len(saved_images),
                    total=total_inputs,
                    current_item=source.name,
                    outputs_written=len(saved_images) + len(cubemap_images),
                    expected_outputs=expected_outputs,
                ),
            )

    return MediaPreparationResult(saved_images=saved_images, cubemap_images=cubemap_images)


def prepare_video_file(
    video_path: str | Path,
    output_directory: str | Path,
    equirectangular: bool = False,
    fps_override: float | None = None,
    progress_callback: ProgressCallback | None = None,
    *,
    frame_step: int = 1,
    cubemaps_in_single_folder: bool = False,
) -> MediaPreparationResult:
    if frame_step < 1:
        raise ValueError("frame_step must be at least 1")

    path = Path(video_path).expanduser().resolve()
    destination = Path(output_directory).expanduser().resolve()
    frames_directory = destination / f"{path.stem}_frames"
    frames_directory.mkdir(parents=True, exist_ok=True)

    metadata = detect_video_metadata(path)
    effective_fps = fps_override if fps_override is not None else metadata.fps
    total_frames = metadata.frame_count
    if total_frames is None and metadata.duration_seconds is not None and effective_fps is not None:
        total_frames = max(0, int(round(metadata.duration_seconds * effective_fps)))

    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError(
            "Video processing requires 'imageio' and usually 'imageio-ffmpeg'. "
            "Install them with: python -m pip install imageio imageio-ffmpeg"
        ) from exc

    saved_images: list[Path] = []
    cubemap_images: list[Path] = []
    selected_frames = _selected_frame_count(total_frames, frame_step) if total_frames is not None else None
    expected_outputs = selected_frames * (7 if equirectangular else 1) if selected_frames is not None else None

    reader = imageio.get_reader(path)
    try:
        for frame_index, frame in enumerate(reader):
            if frame_index % frame_step != 0:
                continue

            frame_image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
            frame_path = frames_directory / f"frame_{frame_index:05d}.png"
            frame_image.save(frame_path)
            saved_images.append(frame_path)
            _emit_progress(
                progress_callback,
                ProgressUpdate(
                    phase="Issaugomi video kadrai",
                    processed=frame_index + 1,
                    total=total_frames,
                    current_item=frame_path.name,
                    outputs_written=len(saved_images) + len(cubemap_images),
                    expected_outputs=expected_outputs,
                ),
            )

            if equirectangular:
                cubemap_root = destination / f"{path.stem}_cubemap"
                cubemap_directory = cubemap_root if cubemaps_in_single_folder else cubemap_root / f"frame_{frame_index:05d}"
                cubemap_images.extend(split_equirectangular_image(frame_path, cubemap_directory))
                _emit_progress(
                    progress_callback,
                    ProgressUpdate(
                        phase="Skaidomi 360 video kadrai",
                        processed=frame_index + 1,
                        total=total_frames,
                        current_item=frame_path.name,
                        outputs_written=len(saved_images) + len(cubemap_images),
                        expected_outputs=expected_outputs,
                    ),
                )
    finally:
        reader.close()

    return MediaPreparationResult(saved_images=saved_images, cubemap_images=cubemap_images, video_fps=effective_fps)


def split_equirectangular_image(
    image_path: str | Path,
    output_directory: str | Path,
    face_size: int | None = None,
) -> list[Path]:
    source = Path(image_path).expanduser().resolve()
    destination = Path(output_directory).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    with Image.open(source) as image:
        rgb_image = image.convert("RGB")
        pixels = np.asarray(rgb_image, dtype=np.float32)

    height, width = pixels.shape[:2]
    if width == 0 or height == 0:
        raise ValueError(f"Image has invalid size: {source}")

    resolved_face_size = face_size or max(1, width // 4)
    written_paths: list[Path] = []

    for face_name in FACE_NAMES:
        face_pixels = _sample_cube_face(pixels, face_name, resolved_face_size)
        output_path = destination / f"{source.stem}_{face_name}.png"
        Image.fromarray(face_pixels, mode="RGB").save(output_path)
        written_paths.append(output_path)

    return written_paths


def _copy_with_unique_name(source: Path, destination: Path) -> Path:
    candidate = destination / source.name
    counter = 1
    while candidate.exists():
        candidate = destination / f"{source.stem}_{counter}{source.suffix}"
        counter += 1
    shutil.copy2(source, candidate)
    return candidate


def _emit_progress(progress_callback: ProgressCallback | None, update: ProgressUpdate) -> None:
    if progress_callback is not None:
        progress_callback(update)


def _safe_finite_float(value: object) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    result = float(value)
    if not math.isfinite(result):
        return None
    return result


def _safe_non_negative_int(value: object) -> int | None:
    numeric = _safe_finite_float(value)
    if numeric is None or numeric < 0:
        return None
    return int(numeric)


def _selected_frame_count(total_frames: int, frame_step: int) -> int:
    if total_frames <= 0:
        return 0
    return ((total_frames - 1) // frame_step) + 1


def _sample_cube_face(equirectangular_pixels: np.ndarray, face_name: str, face_size: int) -> np.ndarray:
    coords = np.linspace(-1.0, 1.0, face_size, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(coords, -coords)
    x, y, z = _face_vectors(face_name, u_grid, v_grid)

    norm = np.sqrt((x * x) + (y * y) + (z * z))
    x /= norm
    y /= norm
    z /= norm

    longitude = np.arctan2(x, z)
    latitude = np.arcsin(np.clip(y, -1.0, 1.0))

    source_width = equirectangular_pixels.shape[1]
    source_height = equirectangular_pixels.shape[0]
    sample_x = ((longitude / (2.0 * np.pi)) + 0.5) * (source_width - 1)
    sample_y = (0.5 - (latitude / np.pi)) * (source_height - 1)

    return _bilinear_sample(equirectangular_pixels, sample_x, sample_y)


def _face_vectors(face_name: str, u_grid: np.ndarray, v_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if face_name == "front":
        return u_grid, v_grid, np.ones_like(u_grid)
    if face_name == "back":
        return -u_grid, v_grid, -np.ones_like(u_grid)
    if face_name == "left":
        return -np.ones_like(u_grid), v_grid, u_grid
    if face_name == "right":
        return np.ones_like(u_grid), v_grid, -u_grid
    if face_name == "top":
        return u_grid, np.ones_like(u_grid), -v_grid
    if face_name == "down":
        return u_grid, -np.ones_like(u_grid), v_grid
    raise ValueError(f"Unsupported cube face: {face_name}")


def _bilinear_sample(image: np.ndarray, sample_x: np.ndarray, sample_y: np.ndarray) -> np.ndarray:
    width = image.shape[1]
    height = image.shape[0]

    x0 = np.floor(sample_x).astype(np.int32) % width
    x1 = (x0 + 1) % width
    y0 = np.clip(np.floor(sample_y).astype(np.int32), 0, height - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)

    wx = sample_x - np.floor(sample_x)
    wy = sample_y - np.floor(sample_y)

    top = ((1.0 - wx)[..., None] * image[y0, x0]) + (wx[..., None] * image[y0, x1])
    bottom = ((1.0 - wx)[..., None] * image[y1, x0]) + (wx[..., None] * image[y1, x1])
    blended = ((1.0 - wy)[..., None] * top) + (wy[..., None] * bottom)
    return np.clip(blended, 0, 255).astype(np.uint8)
