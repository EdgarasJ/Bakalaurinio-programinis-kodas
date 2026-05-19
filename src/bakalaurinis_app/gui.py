from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable

if __package__ in {None, ""}:
    package_root = Path(__file__).resolve().parents[1]
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))

    from bakalaurinis_app.ai_segmentation import segment_mesh_with_grounded_sam
    from bakalaurinis_app.io import export_segments_scene, load_combined_mesh
    from bakalaurinis_app.media import ProgressUpdate, detect_video_metadata, prepare_photo_files, prepare_video_file
    from bakalaurinis_app.segmentation import segment_mesh
    from bakalaurinis_app.settings import AppSettings, DEFAULT_SETTINGS_PATH, load_settings, save_settings
else:
    from .ai_segmentation import segment_mesh_with_grounded_sam
    from .io import export_segments_scene, load_combined_mesh
    from .media import ProgressUpdate, detect_video_metadata, prepare_photo_files, prepare_video_file
    from .segmentation import segment_mesh
    from .settings import AppSettings, DEFAULT_SETTINGS_PATH, load_settings, save_settings


SEGMENTATION_BACKENDS = ("classical", "grounded_sam_hf")


class BakalaurinisAppGui(tk.Tk):
    def __init__(self, settings_path: str | Path = DEFAULT_SETTINGS_PATH) -> None:
        super().__init__()
        self.title("Bakalaurinis App")
        self.geometry("980x700")
        self.minsize(860, 620)

        self.settings_path = Path(settings_path).expanduser().resolve()
        self.settings = load_settings(self.settings_path)

        self.status_var = tk.StringVar(value="Pasirinkite veiksma.")
        self.progress_phase_var = tk.StringVar(value="Laukiama uzduoties.")
        self.progress_count_var = tk.StringVar(value="")
        self.progress_item_var = tk.StringVar(value="")
        self.progress_mode = "idle"
        self.media_mode_var = tk.StringVar(value="photos")
        self.segment_backend_var = tk.StringVar(value=_supported_backend(self.settings.segmentation_backend))
        self.media_frame_step_var = tk.StringVar(value="1")
        self.cubemaps_single_folder_var = tk.BooleanVar(value=False)
        self.media_paths: list[Path] = []
        self.video_path: Path | None = None

        self._build_layout()
        self._load_settings_into_form()
        self.show_page("home")

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self, padding=(16, 16, 16, 8))
        header.grid(row=0, column=0, sticky="ew")
        for column in range(4):
            header.columnconfigure(column, weight=1)

        ttk.Button(header, text="Pagrindinis", command=lambda: self.show_page("home")).grid(row=0, column=0, padx=4, sticky="ew")
        ttk.Button(header, text="Foto/Video paruosimas", command=lambda: self.show_page("media")).grid(row=0, column=1, padx=4, sticky="ew")
        ttk.Button(header, text="Segmentavimas", command=lambda: self.show_page("segment")).grid(row=0, column=2, padx=4, sticky="ew")
        ttk.Button(header, text="Nustatymai", command=lambda: self.show_page("settings")).grid(row=0, column=3, padx=4, sticky="ew")

        body = ttk.Frame(self, padding=(16, 8, 16, 8))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        self.pages: dict[str, ttk.Frame] = {}
        self.pages["home"] = self._build_home_page(body)
        self.pages["media"] = self._build_media_page(body)
        self.pages["segment"] = self._build_segment_page(body)
        self.pages["settings"] = self._build_settings_page(body)

        footer = ttk.Label(self, textvariable=self.status_var, anchor="w", padding=(16, 8))
        footer.grid(row=2, column=0, sticky="ew")

        progress_frame = ttk.Frame(self, padding=(16, 0, 16, 12))
        progress_frame.grid(row=3, column=0, sticky="ew")
        progress_frame.columnconfigure(0, weight=1)

        ttk.Label(progress_frame, textvariable=self.progress_phase_var, anchor="w").grid(row=0, column=0, sticky="ew")
        self.progress_bar = ttk.Progressbar(progress_frame, mode="determinate", maximum=100)
        self.progress_bar.grid(row=1, column=0, sticky="ew", pady=4)
        ttk.Label(progress_frame, textvariable=self.progress_count_var, anchor="w").grid(row=2, column=0, sticky="ew")
        ttk.Label(progress_frame, textvariable=self.progress_item_var, anchor="w").grid(row=3, column=0, sticky="ew")

    def _build_home_page(self, parent: ttk.Frame) -> ttk.Frame:
        frame = ttk.Frame(parent)
        frame.grid(row=0, column=0, sticky="nsew")
        for column in range(2):
            frame.columnconfigure(column, weight=1)

        ttk.Label(frame, text="Pasirinkite darbo eiga", font=("Segoe UI", 20, "bold")).grid(
            row=0, column=0, columnspan=2, pady=(24, 12)
        )
        ttk.Button(frame, text="Foto/Video paruosimas", command=lambda: self.show_page("media")).grid(
            row=1, column=0, padx=12, pady=20, ipadx=20, ipady=40, sticky="nsew"
        )
        ttk.Button(frame, text="Segmentavimas", command=lambda: self.show_page("segment")).grid(
            row=1, column=1, padx=12, pady=20, ipadx=20, ipady=40, sticky="nsew"
        )
        return frame

    def _build_media_page(self, parent: ttk.Frame) -> ttk.Frame:
        frame = ttk.Frame(parent)
        frame.grid(row=0, column=0, sticky="nsew")
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Foto/Video paruosimas", font=("Segoe UI", 18, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 12)
        )

        ttk.Label(frame, text="Saltinis").grid(row=1, column=0, sticky="w", pady=4)
        mode_frame = ttk.Frame(frame)
        mode_frame.grid(row=1, column=1, columnspan=2, sticky="w")
        ttk.Radiobutton(mode_frame, text="Nuotraukos", variable=self.media_mode_var, value="photos", command=self._refresh_media_mode).pack(side="left", padx=(0, 12))
        ttk.Radiobutton(mode_frame, text="Video (mp4)", variable=self.media_mode_var, value="video", command=self._refresh_media_mode).pack(side="left")

        ttk.Button(frame, text="Pasirinkti nuotraukas", command=self._choose_photos).grid(row=2, column=0, sticky="w", pady=4)
        self.photo_selection_var = tk.StringVar(value="Nepasirinkta")
        ttk.Label(frame, textvariable=self.photo_selection_var).grid(row=2, column=1, columnspan=2, sticky="w")

        ttk.Button(frame, text="Pasirinkti video", command=self._choose_video).grid(row=3, column=0, sticky="w", pady=4)
        self.video_selection_var = tk.StringVar(value="Nepasirinkta")
        ttk.Label(frame, textvariable=self.video_selection_var).grid(row=3, column=1, columnspan=2, sticky="w")

        self.detected_fps_var = tk.StringVar(value="Automatinis FPS: nerastas")
        ttk.Label(frame, textvariable=self.detected_fps_var).grid(row=4, column=1, columnspan=2, sticky="w", pady=4)
        ttk.Label(frame, text="FPS (jei nepavyko rasti automatiskai)").grid(row=5, column=0, sticky="w", pady=4)
        self.manual_fps_var = tk.StringVar(value="")
        ttk.Entry(frame, textvariable=self.manual_fps_var, width=18).grid(row=5, column=1, sticky="w")

        self.equirectangular_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            frame,
            text="Tai equirectangular / 360 projekcija",
            variable=self.equirectangular_var,
            command=self._refresh_media_estimate,
        ).grid(
            row=6, column=0, columnspan=3, sticky="w", pady=8
        )

        ttk.Checkbutton(
            frame,
            text="Visus cubemap vaizdus saugoti viename aplanke",
            variable=self.cubemaps_single_folder_var,
            command=self._refresh_media_estimate,
        ).grid(row=7, column=0, columnspan=3, sticky="w", pady=4)

        ttk.Label(frame, text="Video kadru zingsnis").grid(row=8, column=0, sticky="w", pady=4)
        frame_step_entry = ttk.Entry(frame, textvariable=self.media_frame_step_var, width=8)
        frame_step_entry.grid(row=8, column=1, sticky="w")
        frame_step_entry.bind("<KeyRelease>", lambda _event: self._refresh_media_estimate())
        frame_step_entry.bind("<FocusOut>", lambda _event: self._refresh_media_estimate())

        ttk.Label(frame, text="Rezultatu aplankas").grid(row=9, column=0, sticky="w", pady=4)
        self.media_output_var = tk.StringVar(value=str(Path.cwd() / "prepared_media"))
        ttk.Entry(frame, textvariable=self.media_output_var).grid(row=9, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(frame, text="Narsyti", command=self._choose_media_output_directory).grid(row=9, column=2, sticky="w")

        ttk.Button(frame, text="Vykdyti paruosima", command=self._run_media_preparation).grid(
            row=10, column=0, columnspan=3, sticky="ew", pady=(12, 8)
        )
        return frame

    def _build_segment_page(self, parent: ttk.Frame) -> ttk.Frame:
        frame = ttk.Frame(parent)
        frame.grid(row=0, column=0, sticky="nsew")
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Segmentavimas", font=("Segoe UI", 18, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 12)
        )

        ttk.Label(frame, text="3D modelis").grid(row=1, column=0, sticky="w", pady=4)
        self.segment_input_var = tk.StringVar(value="")
        ttk.Entry(frame, textvariable=self.segment_input_var).grid(row=1, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(frame, text="Narsyti", command=self._choose_segment_input).grid(row=1, column=2, sticky="w")

        ttk.Label(frame, text="Isvesties failas").grid(row=2, column=0, sticky="w", pady=4)
        self.segment_output_var = tk.StringVar(value=str(Path.cwd() / "segmented_output.glb"))
        ttk.Entry(frame, textvariable=self.segment_output_var).grid(row=2, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(frame, text="Narsyti", command=self._choose_segment_output).grid(row=2, column=2, sticky="w")

        ttk.Label(frame, text="Segmentavimo metodas").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Combobox(
            frame,
            textvariable=self.segment_backend_var,
            values=SEGMENTATION_BACKENDS,
            state="readonly",
        ).grid(row=3, column=1, columnspan=2, sticky="ew", pady=4)

        ttk.Button(frame, text="Paleisti segmentavima", command=self._run_segmentation).grid(
            row=4, column=0, columnspan=3, sticky="ew", pady=(12, 8)
        )
        ttk.Label(frame, text="Pasirinktas metodas issaugomas i TOML faila pries paleidziant segmentavima.", wraplength=700).grid(
            row=5, column=0, columnspan=3, sticky="w", pady=(4, 0)
        )
        return frame

    def _build_settings_page(self, parent: ttk.Frame) -> ttk.Frame:
        outer = ttk.Frame(parent)
        outer.grid(row=0, column=0, sticky="nsew")
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)

        canvas = tk.Canvas(outer, highlightthickness=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        canvas.configure(yscrollcommand=scrollbar.set)

        frame = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=frame, anchor="nw")
        frame.columnconfigure(1, weight=1)

        def refresh_scroll_region(_event: tk.Event | None = None) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def match_canvas_width(event: tk.Event) -> None:
            canvas.itemconfigure(window_id, width=event.width)

        def enable_mousewheel(_event: tk.Event) -> None:
            canvas.bind_all("<MouseWheel>", scroll_with_mousewheel)

        def disable_mousewheel(_event: tk.Event) -> None:
            canvas.unbind_all("<MouseWheel>")

        def scroll_with_mousewheel(event: tk.Event) -> None:
            if event.delta == 0:
                return
            direction = -1 if event.delta > 0 else 1
            canvas.yview_scroll(direction, "units")

        frame.bind("<Configure>", refresh_scroll_region)
        canvas.bind("<Configure>", match_canvas_width)
        outer.bind("<Enter>", enable_mousewheel)
        outer.bind("<Leave>", disable_mousewheel)

        ttk.Label(frame, text="Nustatymai", font=("Segoe UI", 18, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 12)
        )
        ttk.Button(frame, text="Issaugoti", command=self._save_settings_from_form).grid(
            row=0, column=2, sticky="e", pady=(0, 12)
        )

        ttk.Label(frame, text="AI atpazinimo objektai").grid(row=1, column=0, sticky="nw", pady=4)
        ai_labels_frame = ttk.Frame(frame)
        ai_labels_frame.grid(row=1, column=1, columnspan=2, sticky="nsew", pady=4)
        ai_labels_frame.columnconfigure(0, weight=1)

        self.ai_label_listbox = tk.Listbox(ai_labels_frame, height=7, exportselection=False)
        self.ai_label_listbox.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ai_label_scrollbar = ttk.Scrollbar(ai_labels_frame, orient="vertical", command=self.ai_label_listbox.yview)
        ai_label_scrollbar.grid(row=0, column=1, sticky="ns")
        self.ai_label_listbox.configure(yscrollcommand=ai_label_scrollbar.set)

        ai_label_controls = ttk.Frame(ai_labels_frame)
        ai_label_controls.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ai_label_controls.columnconfigure(0, weight=1)
        self.ai_label_entry_var = tk.StringVar()
        ai_label_entry = ttk.Entry(ai_label_controls, textvariable=self.ai_label_entry_var)
        ai_label_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ai_label_entry.bind("<Return>", lambda _event: self._add_ai_label())
        ttk.Button(ai_label_controls, text="Prideti", command=self._add_ai_label).grid(row=0, column=1, padx=(0, 8))
        ttk.Button(ai_label_controls, text="Salinti", command=self._remove_selected_ai_labels).grid(row=0, column=2, padx=(0, 8))
        ttk.Button(ai_label_controls, text="Issaugoti", command=self._save_settings_from_form).grid(row=0, column=3)

        self.setting_vars: dict[str, tk.StringVar] = {
            "blender_executable": tk.StringVar(),
            "report_path": tk.StringVar(),
            "segmentation_backend": tk.StringVar(),
            "angle_threshold": tk.StringVar(),
            "color_threshold": tk.StringVar(),
            "geometry_weight": tk.StringVar(),
            "color_weight": tk.StringVar(),
            "combined_threshold": tk.StringVar(),
            "min_segment_faces": tk.StringVar(),
            "coarse_target_segments": tk.StringVar(),
            "coarse_cluster_count": tk.StringVar(),
            "coarse_min_region_faces": tk.StringVar(),
            "coarse_trigger_ratio": tk.StringVar(),
            "proxy_smoothing_iterations": tk.StringVar(),
            "proxy_smoothing_lambda": tk.StringVar(),
            "plane_normal_threshold": tk.StringVar(),
            "plane_min_area_ratio": tk.StringVar(),
            "plane_height_ratio": tk.StringVar(),
            "plane_interior_ratio": tk.StringVar(),
            "object_contact_ratio_max": tk.StringVar(),
            "object_min_faces": tk.StringVar(),
            "max_object_segments_per_plane": tk.StringVar(),
            "projection_cell_ratio": tk.StringVar(),
            "candidate_keep_threshold": tk.StringVar(),
        }
        labels = [
            ("Blender executable", "blender_executable"),
            ("Report path", "report_path"),
            ("Segmentation backend", "segmentation_backend"),
            ("Angle threshold", "angle_threshold"),
            ("Color threshold", "color_threshold"),
            ("Geometry weight", "geometry_weight"),
            ("Color weight", "color_weight"),
            ("Combined threshold", "combined_threshold"),
            ("Min segment faces", "min_segment_faces"),
            ("Coarse target segments", "coarse_target_segments"),
            ("Coarse cluster count", "coarse_cluster_count"),
            ("Coarse min region faces", "coarse_min_region_faces"),
            ("Coarse trigger ratio", "coarse_trigger_ratio"),
            ("Proxy smoothing iterations", "proxy_smoothing_iterations"),
            ("Proxy smoothing lambda", "proxy_smoothing_lambda"),
            ("Plane normal threshold", "plane_normal_threshold"),
            ("Plane min area ratio", "plane_min_area_ratio"),
            ("Plane height ratio", "plane_height_ratio"),
            ("Plane interior ratio", "plane_interior_ratio"),
            ("Object contact ratio max", "object_contact_ratio_max"),
            ("Object min faces", "object_min_faces"),
            ("Max object segments per plane", "max_object_segments_per_plane"),
            ("Projection cell ratio", "projection_cell_ratio"),
            ("Candidate keep threshold", "candidate_keep_threshold"),
        ]
        for row_index, (label_text, key) in enumerate(labels, start=2):
            ttk.Label(frame, text=label_text).grid(row=row_index, column=0, sticky="w", pady=4)
            ttk.Entry(frame, textvariable=self.setting_vars[key]).grid(row=row_index, column=1, sticky="ew", padx=(0, 8))

        action_row = len(labels) + 2
        ttk.Button(frame, text="Issaugoti nustatymus", command=self._save_settings_from_form).grid(
            row=action_row, column=0, columnspan=3, sticky="ew", pady=(12, 8)
        )
        ttk.Label(frame, text=f"Failas: {self.settings_path}").grid(row=action_row + 1, column=0, columnspan=3, sticky="w")
        return outer

    def show_page(self, page_name: str) -> None:
        for name, page in self.pages.items():
            if name == page_name:
                page.tkraise()

    def _refresh_media_mode(self) -> None:
        if self.media_mode_var.get() == "photos":
            self.status_var.set("Pasirinktos nuotraukos bus nukopijuotos ir, jei reikia, isskaidytos i 6 vaizdus.")
        else:
            self.status_var.set("Pasirinktas video bus suskaidytas i kadrus ir, jei reikia, i 6 vaizdus kiekvienam kadrui.")

    def _choose_photos(self) -> None:
        selected = filedialog.askopenfilenames(
            title="Pasirinkite nuotraukas",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp")],
        )
        if not selected:
            return
        self.media_paths = [Path(path) for path in selected]
        self.photo_selection_var.set(f"Pasirinkta failu: {len(self.media_paths)}")
        self._refresh_media_estimate()
        self.media_mode_var.set("photos")
        self._refresh_media_mode()

    def _choose_video(self) -> None:
        selected = filedialog.askopenfilename(title="Pasirinkite MP4 video", filetypes=[("MP4", "*.mp4")])
        if not selected:
            return
        self.video_path = Path(selected)
        self.video_selection_var.set(str(self.video_path))
        self.media_mode_var.set("video")
        metadata = detect_video_metadata(self.video_path)
        if metadata.fps is not None:
            self.detected_fps_var.set(f"Automatinis FPS: {metadata.fps:.3f}")
            self.manual_fps_var.set(f"{metadata.fps:.3f}")
        else:
            self.detected_fps_var.set("Automatinis FPS: nepavyko nustatyti, iveskite ranka")
            self.manual_fps_var.set("")
        if metadata.frame_count is not None:
            self.progress_count_var.set(f"Numatomi kadrai: {metadata.frame_count}")
        elif metadata.duration_seconds is not None and metadata.fps is not None:
            estimated_frames = int(round(metadata.duration_seconds * metadata.fps))
            self.progress_count_var.set(f"Numatomi kadrai: apie {estimated_frames}")
        else:
            self.progress_count_var.set("Numatomi kadrai: nepavyko nustatyti")
        self._refresh_media_estimate()
        self._refresh_media_mode()

    def _choose_media_output_directory(self) -> None:
        selected = filedialog.askdirectory(title="Pasirinkite rezultatu aplanka")
        if selected:
            self.media_output_var.set(selected)

    def _refresh_media_estimate(self) -> None:
        if self.media_mode_var.get() == "photos" and self.media_paths:
            estimated_outputs = len(self.media_paths) * (7 if self.equirectangular_var.get() else 1)
            self.progress_count_var.set(f"Numatomos isvestys: {estimated_outputs}")
            return

        if self.media_mode_var.get() == "video" and self.video_path is not None:
            metadata = detect_video_metadata(self.video_path)
            total_frames = metadata.frame_count
            if total_frames is None and metadata.duration_seconds is not None and metadata.fps is not None:
                total_frames = int(round(metadata.duration_seconds * metadata.fps))
            if total_frames is not None:
                frame_step = self._get_media_frame_step(show_error=False)
                selected_frames = self._selected_frame_count(total_frames, frame_step)
                estimated_outputs = selected_frames * (7 if self.equirectangular_var.get() else 1)
                self.progress_count_var.set(
                    f"Numatomi kadrai: {selected_frames}/{total_frames} | Numatomos isvestys: {estimated_outputs}"
                )
            else:
                self.progress_count_var.set("Numatomi kadrai: nepavyko nustatyti")

    def _choose_segment_input(self) -> None:
        selected = filedialog.askopenfilename(
            title="Pasirinkite 3D modeli",
            filetypes=[("3D models", "*.obj *.stl *.ply *.glb *.gltf *.off *.dae *.fbx"), ("All files", "*.*")],
        )
        if selected:
            self.segment_input_var.set(selected)

    def _choose_segment_output(self) -> None:
        selected = filedialog.asksaveasfilename(
            title="Pasirinkite isvesties faila",
            defaultextension=".glb",
            filetypes=[("GLB", "*.glb"), ("GLTF", "*.gltf"), ("FBX", "*.fbx"), ("All files", "*.*")],
        )
        if selected:
            self.segment_output_var.set(selected)

    def _run_media_preparation(self) -> None:
        mode = self.media_mode_var.get()
        output_directory = self.media_output_var.get().strip()
        if not output_directory:
            messagebox.showerror("Klaida", "Pasirinkite rezultatu aplanka.")
            return
        if mode == "photos" and not self.media_paths:
            messagebox.showerror("Klaida", "Pasirinkite bent viena nuotrauka.")
            return
        if mode == "video" and self.video_path is None:
            messagebox.showerror("Klaida", "Pasirinkite video faila.")
            return
        if mode == "video" and self._get_media_frame_step(show_error=True) is None:
            return

        self.status_var.set("Vykdomas foto/video paruosimas...")
        self._set_progress_indeterminate("Pradedamas foto/video paruosimas...")
        self._run_background(self._media_job, mode, output_directory)

    def _media_job(self, mode: str, output_directory: str) -> str:
        progress_callback = self._make_threadsafe_progress_callback()
        if mode == "photos":
            result = prepare_photo_files(
                self.media_paths,
                output_directory,
                self.equirectangular_var.get(),
                progress_callback=progress_callback,
                cubemaps_in_single_folder=self.cubemaps_single_folder_var.get(),
            )
            return f"Issaugota {len(result.saved_images)} nuotrauku ir sukurta {len(result.cubemap_images)} perspektyvu."

        frame_step = self._get_media_frame_step(show_error=False)
        if frame_step is None:
            frame_step = 1
        fps_override = None
        manual_fps = self.manual_fps_var.get().strip()
        if manual_fps:
            fps_override = float(manual_fps)
        result = prepare_video_file(
            self.video_path,
            output_directory,
            self.equirectangular_var.get(),
            fps_override,
            progress_callback=progress_callback,
            frame_step=frame_step,
            cubemaps_in_single_folder=self.cubemaps_single_folder_var.get(),
        )
        fps_text = f"{result.video_fps:.3f}" if result.video_fps is not None else "nezinomas"
        return (
            f"Issaugota {len(result.saved_images)} video kadru, sukurta {len(result.cubemap_images)} perspektyvu, "
            f"FPS: {fps_text}, kadru zingsnis: {frame_step}."
        )

    def _run_segmentation(self) -> None:
        input_path = self.segment_input_var.get().strip()
        output_path = self.segment_output_var.get().strip()
        if not input_path or not output_path:
            messagebox.showerror("Klaida", "Pasirinkite ivesties ir isvesties failus.")
            return

        backend = _supported_backend(self.segment_backend_var.get().strip() or "grounded_sam_hf")
        if backend not in SEGMENTATION_BACKENDS:
            messagebox.showerror("Klaida", f"Nepalaikomas segmentavimo metodas: {backend}")
            return

        self.settings = load_settings(self.settings_path)
        if backend in {"grounded_sam_hf", "grounded_sam", "grounded_sam2"} and not self.settings.ai_labels:
            messagebox.showerror("Klaida", "AI atpazinimui reikia bent vieno objekto pavadinimo nustatymuose.")
            return
        self.settings.segmentation_backend = backend
        save_settings(self.settings, self.settings_path)
        if hasattr(self, "setting_vars"):
            self.setting_vars["segmentation_backend"].set(backend)

        self.status_var.set(f"Vykdomas segmentavimas ({backend})...")
        self._set_progress_indeterminate(f"Vykdomas segmentavimas ({backend})...")
        self._run_background(self._segment_job, input_path, output_path)

    def _segment_job(self, input_path: str, output_path: str) -> str:
        self._notify_progress_text("Ikeliamas 3D modelis...", "", Path(input_path).name)
        self.settings = load_settings(self.settings_path)
        blender_executable = self.settings.resolve_blender_executable(self.settings_path)
        loaded = load_combined_mesh(input_path, blender_executable=blender_executable)
        self._notify_progress_text("Analizuojamas ir segmentuojamas modelis...", "", Path(input_path).name)
        if self.settings.segmentation_backend in {"grounded_sam_hf", "grounded_sam", "grounded_sam2"}:
            result = segment_mesh_with_grounded_sam(
                loaded.mesh,
                settings=self.settings,
                blender_executable=blender_executable,
                source_path=loaded.source_path,
            )
        else:
            result = segment_mesh(loaded.mesh, self.settings.to_segmentation_config())
        self._notify_progress_text("Eksportuojami segmentai...", f"Rasta segmentu: {len(result.segments)}", Path(output_path).name)
        written_path = export_segments_scene(result.segments, output_path, blender_executable=blender_executable)
        report_path = self._resolve_report_path()

        if report_path is not None:
            report = {
                "input_path": str(loaded.source_path),
                "output_path": str(written_path),
                "segments": len(result.segments),
                "faces_per_segment": [int(len(segment.faces)) for segment in result.segments],
                "settings_path": str(self.settings_path),
                "config": {
                    "angle_threshold_degrees": self.settings.angle_threshold,
                    "color_threshold": self.settings.color_threshold,
                    "geometry_weight": self.settings.geometry_weight,
                    "color_weight": self.settings.color_weight,
                    "combined_threshold": self.settings.combined_threshold,
                    "min_segment_faces": self.settings.min_segment_faces,
                    "blender_executable": blender_executable,
                },
            }
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        message = f"Segmentavimas baigtas. Rasta segmentu: {len(result.segments)}. Issaugota: {written_path}"
        if self.settings.segmentation_backend in {"grounded_sam_hf", "grounded_sam", "grounded_sam2"}:
            debug_stem = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in loaded.source_path.stem).strip("_") or "latest"
            message += f"\nAI debug: {(loaded.source_path.parent / '.ai-debug' / debug_stem).resolve()}"
        return message

    def _save_settings_from_form(self) -> None:
        try:
            settings = AppSettings(
                blender_executable=self.setting_vars["blender_executable"].get().strip() or "blender",
                report_path=self.setting_vars["report_path"].get().strip() or None,
                segmentation_backend=_supported_backend(self.setting_vars["segmentation_backend"].get().strip() or "grounded_sam_hf"),
                ai_device=self.settings.ai_device,
                ai_labels=self._get_ai_labels_from_form(),
                ai_cache_dir=self.settings.ai_cache_dir,
                ai_grounding_model_id=self.settings.ai_grounding_model_id,
                ai_sam_model_id=self.settings.ai_sam_model_id,
                ai_detection_threshold=self.settings.ai_detection_threshold,
                ai_text_threshold=self.settings.ai_text_threshold,
                ai_mask_threshold=self.settings.ai_mask_threshold,
                ai_render_views=self.settings.ai_render_views,
                ai_export_residual=self.settings.ai_export_residual,
                angle_threshold=float(self.setting_vars["angle_threshold"].get().strip()),
                color_threshold=float(self.setting_vars["color_threshold"].get().strip()),
                geometry_weight=float(self.setting_vars["geometry_weight"].get().strip()),
                color_weight=float(self.setting_vars["color_weight"].get().strip()),
                combined_threshold=float(self.setting_vars["combined_threshold"].get().strip()),
                min_segment_faces=int(self.setting_vars["min_segment_faces"].get().strip()),
                coarse_target_segments=int(self.setting_vars["coarse_target_segments"].get().strip()),
                coarse_cluster_count=int(self.setting_vars["coarse_cluster_count"].get().strip()),
                coarse_min_region_faces=int(self.setting_vars["coarse_min_region_faces"].get().strip()),
                coarse_trigger_ratio=float(self.setting_vars["coarse_trigger_ratio"].get().strip()),
                proxy_smoothing_iterations=int(self.setting_vars["proxy_smoothing_iterations"].get().strip()),
                proxy_smoothing_lambda=float(self.setting_vars["proxy_smoothing_lambda"].get().strip()),
                plane_normal_threshold=float(self.setting_vars["plane_normal_threshold"].get().strip()),
                plane_min_area_ratio=float(self.setting_vars["plane_min_area_ratio"].get().strip()),
                plane_height_ratio=float(self.setting_vars["plane_height_ratio"].get().strip()),
                plane_interior_ratio=float(self.setting_vars["plane_interior_ratio"].get().strip()),
                object_contact_ratio_max=float(self.setting_vars["object_contact_ratio_max"].get().strip()),
                object_min_faces=int(self.setting_vars["object_min_faces"].get().strip()),
                max_object_segments_per_plane=int(self.setting_vars["max_object_segments_per_plane"].get().strip()),
                projection_cell_ratio=float(self.setting_vars["projection_cell_ratio"].get().strip()),
                candidate_keep_threshold=float(self.setting_vars["candidate_keep_threshold"].get().strip()),
            )
        except ValueError as exc:
            messagebox.showerror("Klaida", f"Neteisinga nustatymu reiksme: {exc}")
            return

        save_settings(settings, self.settings_path)
        self.settings = settings
        self.segment_backend_var.set(settings.segmentation_backend)
        self.status_var.set(f"Nustatymai issaugoti i {self.settings_path}")
        messagebox.showinfo("Nustatymai", "Nustatymai sekmingai issaugoti.")

    def _load_settings_into_form(self) -> None:
        self._set_ai_labels_in_form(self.settings.ai_labels)
        self.setting_vars["blender_executable"].set(self.settings.blender_executable)
        self.setting_vars["report_path"].set(self.settings.report_path or "")
        backend = _supported_backend(self.settings.segmentation_backend)
        self.setting_vars["segmentation_backend"].set(backend)
        self.segment_backend_var.set(backend)
        self.setting_vars["angle_threshold"].set(str(self.settings.angle_threshold))
        self.setting_vars["color_threshold"].set(str(self.settings.color_threshold))
        self.setting_vars["geometry_weight"].set(str(self.settings.geometry_weight))
        self.setting_vars["color_weight"].set(str(self.settings.color_weight))
        self.setting_vars["combined_threshold"].set(str(self.settings.combined_threshold))
        self.setting_vars["min_segment_faces"].set(str(self.settings.min_segment_faces))
        self.setting_vars["coarse_target_segments"].set(str(self.settings.coarse_target_segments))
        self.setting_vars["coarse_cluster_count"].set(str(self.settings.coarse_cluster_count))
        self.setting_vars["coarse_min_region_faces"].set(str(self.settings.coarse_min_region_faces))
        self.setting_vars["coarse_trigger_ratio"].set(str(self.settings.coarse_trigger_ratio))
        self.setting_vars["proxy_smoothing_iterations"].set(str(self.settings.proxy_smoothing_iterations))
        self.setting_vars["proxy_smoothing_lambda"].set(str(self.settings.proxy_smoothing_lambda))
        self.setting_vars["plane_normal_threshold"].set(str(self.settings.plane_normal_threshold))
        self.setting_vars["plane_min_area_ratio"].set(str(self.settings.plane_min_area_ratio))
        self.setting_vars["plane_height_ratio"].set(str(self.settings.plane_height_ratio))
        self.setting_vars["plane_interior_ratio"].set(str(self.settings.plane_interior_ratio))
        self.setting_vars["object_contact_ratio_max"].set(str(self.settings.object_contact_ratio_max))
        self.setting_vars["object_min_faces"].set(str(self.settings.object_min_faces))
        self.setting_vars["max_object_segments_per_plane"].set(str(self.settings.max_object_segments_per_plane))
        self.setting_vars["projection_cell_ratio"].set(str(self.settings.projection_cell_ratio))
        self.setting_vars["candidate_keep_threshold"].set(str(self.settings.candidate_keep_threshold))

    def _set_ai_labels_in_form(self, labels: tuple[str, ...]) -> None:
        self.ai_label_listbox.delete(0, tk.END)
        for label in labels:
            cleaned_label = label.strip()
            if cleaned_label:
                self.ai_label_listbox.insert(tk.END, cleaned_label)

    def _get_ai_labels_from_form(self) -> tuple[str, ...]:
        labels: list[str] = []
        seen: set[str] = set()
        for index in range(self.ai_label_listbox.size()):
            label = str(self.ai_label_listbox.get(index)).strip()
            normalized = label.casefold()
            if label and normalized not in seen:
                labels.append(label)
                seen.add(normalized)
        return tuple(labels)

    def _add_ai_label(self) -> None:
        label = self.ai_label_entry_var.get().strip()
        if not label:
            return
        existing_labels = {str(self.ai_label_listbox.get(index)).strip().casefold() for index in range(self.ai_label_listbox.size())}
        if label.casefold() in existing_labels:
            self.ai_label_entry_var.set("")
            return
        self.ai_label_listbox.insert(tk.END, label)
        self.ai_label_entry_var.set("")

    def _remove_selected_ai_labels(self) -> None:
        for index in reversed(self.ai_label_listbox.curselection()):
            self.ai_label_listbox.delete(index)

    def _resolve_report_path(self) -> Path | None:
        if not self.settings.report_path:
            return None
        configured_path = Path(self.settings.report_path).expanduser()
        if configured_path.is_absolute():
            return configured_path
        return (self.settings_path.parent / configured_path).resolve()

    def _run_background(self, job, *args) -> None:
        def runner() -> None:
            started_at = time.perf_counter()
            try:
                result = job(*args)
            except Exception as exc:
                error_message = str(exc)
                self.after(0, lambda message=error_message: self._show_error(message))
                return
            elapsed_seconds = time.perf_counter() - started_at
            message = f"{result}\nUžtroko: {self._format_elapsed(elapsed_seconds)}"
            self.after(0, lambda message=message: self._show_success(message))

        threading.Thread(target=runner, daemon=True).start()

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        total_seconds = max(0, int(round(seconds)))
        minutes, remaining_seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours} h {minutes} min {remaining_seconds} s"
        if minutes:
            return f"{minutes} min {remaining_seconds} s"
        return f"{remaining_seconds} s"

    def _show_error(self, message: str) -> None:
        self._reset_progress()
        self.status_var.set(message)
        ErrorDialog(self, "Klaida", message)

    def _show_success(self, message: str) -> None:
        self.progress_bar.stop()
        self.progress_bar.configure(mode="determinate", maximum=100, value=100)
        self.progress_mode = "determinate"
        self.progress_phase_var.set("Uzduotis baigta.")
        self.status_var.set(message)
        messagebox.showinfo("Baigta", message)

    def _set_progress_indeterminate(self, phase: str) -> None:
        self.progress_mode = "indeterminate"
        self.progress_phase_var.set(phase)
        self.progress_count_var.set("Vykdoma...")
        self.progress_item_var.set("")
        self.progress_bar.stop()
        self.progress_bar.configure(mode="indeterminate")
        self.progress_bar.start(12)

    def _reset_progress(self) -> None:
        self.progress_bar.stop()
        self.progress_bar.configure(mode="determinate", maximum=100, value=0)
        self.progress_mode = "idle"
        self.progress_phase_var.set("Laukiama uzduoties.")
        self.progress_count_var.set("")
        self.progress_item_var.set("")

    def _update_progress(self, update: ProgressUpdate) -> None:
        if update.total is None or update.total <= 0:
            if self.progress_mode != "indeterminate":
                self.progress_bar.stop()
                self.progress_bar.configure(mode="indeterminate")
                self.progress_bar.start(12)
                self.progress_mode = "indeterminate"
        else:
            if self.progress_mode != "determinate":
                self.progress_bar.stop()
                self.progress_bar.configure(mode="determinate")
                self.progress_mode = "determinate"
            self.progress_bar.configure(maximum=update.total, value=min(update.processed, update.total))

        self.progress_phase_var.set(update.phase)
        if update.expected_outputs is not None:
            total_text = str(update.total) if update.total is not None else "?"
            self.progress_count_var.set(
                f"Apdorota: {update.processed}/{total_text} | Isvestys: {update.outputs_written}/{update.expected_outputs}"
            )
        elif update.total is not None:
            self.progress_count_var.set(f"Apdorota: {update.processed}/{update.total}")
        else:
            self.progress_count_var.set(f"Apdorota: {update.processed}")

        self.progress_item_var.set(f"Dabar: {update.current_item}" if update.current_item else "")

    def _notify_progress_text(self, phase: str, count_text: str, item_text: str) -> None:
        self.after(0, lambda: self._apply_progress_text(phase, count_text, item_text))

    def _apply_progress_text(self, phase: str, count_text: str, item_text: str) -> None:
        if self.progress_mode != "indeterminate":
            self.progress_bar.stop()
            self.progress_bar.configure(mode="indeterminate")
            self.progress_bar.start(12)
            self.progress_mode = "indeterminate"
        self.progress_phase_var.set(phase)
        self.progress_count_var.set(count_text)
        self.progress_item_var.set(f"Dabar: {item_text}" if item_text else "")

    def _make_threadsafe_progress_callback(self) -> Callable[[ProgressUpdate], None]:
        def callback(update: ProgressUpdate) -> None:
            self.after(0, lambda progress=update: self._update_progress(progress))

        return callback

    def _get_media_frame_step(self, show_error: bool) -> int | None:
        raw_value = self.media_frame_step_var.get().strip()
        try:
            frame_step = int(raw_value)
        except ValueError:
            if show_error:
                messagebox.showerror("Klaida", "Video kadru zingsnis turi buti sveikas skaicius.")
            return None
        if frame_step < 1:
            if show_error:
                messagebox.showerror("Klaida", "Video kadru zingsnis turi buti bent 1.")
            return None
        return frame_step

    @staticmethod
    def _selected_frame_count(total_frames: int, frame_step: int | None) -> int:
        resolved_step = frame_step if frame_step is not None and frame_step >= 1 else 1
        if total_frames <= 0:
            return 0
        return ((total_frames - 1) // resolved_step) + 1

def launch_gui(settings_path: str | Path = DEFAULT_SETTINGS_PATH) -> None:
    app = BakalaurinisAppGui(settings_path=settings_path)
    app.mainloop()


def _supported_backend(value: str) -> str:
    normalized = (value or "").strip().lower()
    if normalized in SEGMENTATION_BACKENDS:
        return normalized
    if normalized in {"grounded_sam", "grounded_sam2"}:
        return "grounded_sam_hf"
    return "grounded_sam_hf"


class ErrorDialog(tk.Toplevel):
    def __init__(self, parent: tk.Tk, title: str, message: str) -> None:
        super().__init__(parent)
        self.title(title)
        self.transient(parent)
        self.geometry("760x420")
        self.minsize(520, 260)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        container = ttk.Frame(self, padding=12)
        container.grid(row=0, column=0, sticky="nsew")
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)

        text_frame = ttk.Frame(container)
        text_frame.grid(row=0, column=0, sticky="nsew")
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)

        self.message_text = tk.Text(text_frame, wrap="word", height=12)
        self.message_text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(text_frame, orient="vertical", command=self.message_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.message_text.configure(yscrollcommand=scrollbar.set)
        self.message_text.insert("1.0", message)
        self.message_text.configure(state="disabled")

        button_frame = ttk.Frame(container)
        button_frame.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        button_frame.columnconfigure(0, weight=1)

        self.copy_status_var = tk.StringVar(value="")
        ttk.Label(button_frame, textvariable=self.copy_status_var).grid(row=0, column=0, sticky="w")
        ttk.Button(button_frame, text="Copy", command=lambda: self._copy_message(message)).grid(row=0, column=1, padx=(0, 8))
        ttk.Button(button_frame, text="OK", command=self.destroy).grid(row=0, column=2)

        self.bind("<Escape>", lambda _event: self.destroy())
        self.bind("<Control-c>", lambda _event: self._copy_message(message))
        self.after(0, self._center_on_parent)
        self.grab_set()
        self.focus_set()

    def _copy_message(self, message: str) -> None:
        self.clipboard_clear()
        self.clipboard_append(message)
        self.copy_status_var.set("Copied")

    def _center_on_parent(self) -> None:
        parent = self.master
        if parent is None:
            return
        self.update_idletasks()
        parent_x = parent.winfo_rootx()
        parent_y = parent.winfo_rooty()
        parent_width = parent.winfo_width()
        parent_height = parent.winfo_height()
        width = self.winfo_width()
        height = self.winfo_height()
        x = parent_x + max(0, (parent_width - width) // 2)
        y = parent_y + max(0, (parent_height - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")


if __name__ == "__main__":
    launch_gui()
