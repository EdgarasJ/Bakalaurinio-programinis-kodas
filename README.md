# Bakalaurinis App

3D model segmentation tool intended for a bachelor thesis workflow:

`360 camera -> Metashape -> this app -> Blender / Unreal`

The current version now includes:

- a desktop GUI for media preparation, segmentation, and settings editing,
- photo/video preparation for thesis input data,
- AI-first segmentation using rendered multi-view object masks projected back onto mesh faces,
- fast, explainable classical slicing of a single combined mesh into multiple logical parts using:

- geometric discontinuities (sharp angle changes),
- color differences from UV textures, face colors, or vertex colors,
- a weighted combination of both,
- post-processing to reduce false splits.

## Why Python

Python is the best fit for this stage because it gives us:

- strong 3D processing libraries (`trimesh`, `numpy`),
- fast experimentation for thesis research,
- clean CLI tooling,
- access to free local AI models for the proof-of-concept workflow.

If needed later, the heavy parts can be rewritten in C++/Rust or moved into a GUI app without changing the segmentation logic.

## Supported formats

Input support depends on `trimesh`, which commonly handles:

- `.obj`
- `.stl`
- `.ply`
- `.glb`
- `.gltf`
- `.off`
- `.dae`

`FBX` is supported through an optional Blender bridge:

- FBX input is converted through Blender into `.glb` before segmentation
- FBX output is exported through Blender after segmentation
- Blender must be installed and either available on `PATH` or passed with `--blender-executable`

The app loads either a single mesh or a scene and combines all geometry into one analysis mesh before segmenting it.

## Segmentation idea

When `segmentation_backend = "grounded_sam_hf"`, the app uses the AI-first path:

1. loads the original model,
2. renders textured views from multiple camera angles,
3. renders matching hidden face-ID views where every mesh face has a unique color,
4. uses GroundingDINO to detect requested object classes in each textured view,
5. uses SAM to create masks for those detected objects,
6. projects each mask back onto original mesh faces using the face-ID render,
7. merges detections from different views into object segments,
8. keeps unassigned faces as one residual scene/background segment.

Temporary AI render files are created in a system temp folder and deleted automatically after segmentation.

The classical fallback works like this:

Two neighboring faces are considered likely to belong to different objects when:

1. the angle between their normals changes sharply,
2. their colors differ strongly in texture or color space,
3. both signals agree.

The algorithm:

1. loads the input mesh,
2. builds face adjacency,
3. scores every face boundary,
4. cuts boundaries whose score exceeds a threshold,
5. finds connected face groups,
6. merges tiny noisy fragments into the closest larger neighbor,
7. exports the result as one scene with multiple objects.

The classical path is fast, deterministic, and useful as an explainable baseline.

## Project structure

- `src/bakalaurinis_app/cli.py` - command line entry point
- `src/bakalaurinis_app/io.py` - loading and exporting
- `src/bakalaurinis_app/segmentation.py` - slicing logic

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

## Portable Windows Setup

For a local self-contained runtime inside the project folder:

```powershell
.\bootstrap-portable.ps1
```

For the same setup plus optional AI-related packages:

```powershell
.\bootstrap-portable.ps1 -IncludeAI
```

To also download a reusable local wheel cache for easier offline reuse:

```powershell
.\bootstrap-portable.ps1 -BuildWheelhouse
```

After that:

```bat
run-gui.bat
run-cli.bat segment input_model.fbx output_scene.fbx
```

To prepare a copyable folder with the local runtime included:

```powershell
.\package-portable.ps1
```

## Usage

```bash
bakalaurinis-app segment input_model.obj output_scene.glb
```

To open the desktop GUI:

```bash
bakalaurinis-app gui
```

or:

```bash
bakalaurinis-app-gui
```

By default, the app reads settings from [settings.toml](c:\Users\Edis\Desktop\bakalaurinisApp\settings.toml).

Example with custom thresholds:

```bash
bakalaurinis-app segment input_model.glb output_scene.glb --angle-threshold 18 --color-threshold 0.22 --geometry-weight 0.7 --color-weight 0.3 --min-segment-faces 80
```

FBX example:

```bash
bakalaurinis-app segment input_model.fbx output_scene.fbx --blender-executable "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
```

Custom settings file example:

```bash
bakalaurinis-app segment input_model.glb output_scene.glb --settings thesis_settings.toml
```

Command-line values override the settings file.

## Settings file

All configurable runtime settings now live in [settings.toml](c:\Users\Edis\Desktop\bakalaurinisApp\settings.toml):

```toml
[app]
blender_executable = "blender"
report_path = ""
segmentation_backend = "grounded_sam_hf"
ai_device = "cuda"
ai_labels = ["stool", "paper towel roll", "coffee can", "tin can", "tea box", "box of tea", "oil bottle", "cooking oil bottle", "bottle", "can", "box", "cup", "mug"]
ai_cache_dir = ".ai-cache"
ai_grounding_model_id = "IDEA-Research/grounding-dino-base"
ai_sam_model_id = "facebook/sam-vit-base"
ai_detection_threshold = 0.2
ai_text_threshold = 0.2
ai_mask_threshold = 0.5
ai_render_views = 8

[segmentation]
angle_threshold = 15.0
color_threshold = 0.25
geometry_weight = 0.65
color_weight = 0.35
combined_threshold = 0.55
min_segment_faces = 300
coarse_target_segments = 6
coarse_cluster_count = 8
coarse_min_region_faces = 300
coarse_trigger_ratio = 0.82
proxy_smoothing_iterations = 10
proxy_smoothing_lambda = 0.18
plane_normal_threshold = 0.94
plane_min_area_ratio = 0.001
plane_height_ratio = 0.02
plane_interior_ratio = 0.12
object_contact_ratio_max = 0.18
object_min_faces = 250
max_object_segments_per_plane = 5
```

Use this file for:

- Blender executable path
- default report output path
- AI backend, local model cache, labels, thresholds, and render view count
- all segmentation thresholds and weights
- coarse fallback grouping for scan-style meshes that would otherwise stay as one giant segment
- GUI-loaded and GUI-saved runtime settings

## GUI workflow

The GUI starts with two main choices:

- `Foto/Video paruosimas`
- `Segmentavimas`

`Foto/Video paruosimas` supports:

- multiple input photos,
- one `.mp4` video file,
- automatic FPS detection when metadata is available,
- manual FPS entry if automatic detection fails,
- frame extraction from video into images,
- optional equirectangular splitting into six standard views:
  `front`, `back`, `left`, `right`, `top`, `down`

MP4 reading uses `imageio` with the `imageio-ffmpeg` backend. If video preparation reports that no backend can open an `.mp4` file, reinstall portable requirements with `.\bootstrap-portable.ps1`.

`Segmentavimas` supports:

- selecting a 3D model file,
- running the current segmentation pipeline from the GUI,
- exporting the segmented output scene,
- generating the JSON report if `report_path` is configured in settings

## AI backend status

The project now includes configuration for an optional AI backend path.

Check backend availability with:

```bash
bakalaurinis-app ai-status
```

Current proof-of-concept stack:

- GroundingDINO for open-vocabulary object detection
- SAM for segmentation masks
- multi-view face-ID projection to convert 2D masks back into 3D mesh segments

If `segmentation_backend` is set to a non-classical backend in [settings.toml](C:\Users\Edis\Desktop\bakalaurinisApp\settings.toml), the app will report missing packages clearly instead of failing silently. The model labels are configured with `ai_labels`; adding specific labels like `paper towel roll`, `tea box`, or `oil bottle` usually works better than only generic labels like `box` or `bottle`.

Backend options:

- `classical` - deterministic geometry/color baseline.
- `grounded_sam_hf` - current 2D rendered-view AI backend, kept for comparison and documentation.

`Nustatymai` supports:

- editing the same values stored in `settings.toml`,
- saving them directly from the GUI

## Texture handling

For color-based slicing, the app uses this priority:

1. direct UV texture sampling from the material image,
2. face colors,
3. vertex colors,
4. geometry-only fallback if no color data exists.

Texture sampling is done per face using several barycentric UV sample points and averaging them. This is much more robust for textured meshes than relying only on converted vertex colors.

## Output

The output is a scene where each detected segment becomes a separate named geometry:

- `segment_000`
- `segment_001`
- `segment_002`

This is convenient for Blender and Unreal import.

## Thesis notes and next steps

Recommended future improvements:

- stronger multi-view consistency scoring,
- optional interactive correction of missed AI detections,
- direct 3D neural segmentation once a portable, free model is practical for the thesis setup,
- confidence scoring per segment,
- GUI for previewing splits before export.

## Suggested research direction

For best accuracy, treat segmentation as a multi-stage system:

1. AI detects semantic objects from rendered views,
2. face-ID projection assigns original mesh faces to those objects,
3. classical geometry/color logic remains available as a baseline and fallback.

That gives you a solid thesis story: an explainable classical baseline plus a free AI proof-of-concept that shows how learned object recognition improves segmentation.
