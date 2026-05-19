from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


BLENDER_BRIDGE_EXTENSIONS = {".fbx"}


def needs_blender_bridge(path: str | Path) -> bool:
    return Path(path).suffix.lower() in BLENDER_BRIDGE_EXTENSIONS


def convert_with_blender_bridge(
    source_path: str | Path,
    destination_path: str | Path,
    blender_executable: str = "blender",
) -> Path:
    source = Path(source_path).expanduser().resolve()
    destination = Path(destination_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    blender_binary = shutil.which(blender_executable) if blender_executable == "blender" else blender_executable
    if not blender_binary or not Path(blender_binary).exists():
        raise RuntimeError(
            "FBX import/export requires Blender. Install Blender and either add it to PATH "
            "or pass --blender-executable with the full path to blender.exe."
        )

    script_path = Path(__file__).with_name("blender_convert_script.py")
    command = [
        str(blender_binary),
        "--background",
        "--factory-startup",
        "--python",
        str(script_path),
        "--",
        str(source),
        str(destination),
    ]

    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip() or "Blender conversion failed."
        raise RuntimeError(message)

    if not destination.exists():
        raise RuntimeError(f"Blender did not create expected output file: {destination}")

    return destination


def _main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: blender_bridge.py <source_path> <destination_path>")

    convert_with_blender_bridge(sys.argv[1], sys.argv[2])
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

