from __future__ import annotations

from dataclasses import dataclass
import importlib.util


DEFAULT_AI_LABELS = [
    "stool",
    "paper towel roll",
    "coffee tin can",
    "coffee can",
    "tea box",
    "box of tea",
    "cooking oil bottle",
    "oil bottle",
]


@dataclass(slots=True)
class AIBackendStatus:
    backend: str
    available: bool
    summary: str
    missing_packages: list[str]
    recommended_labels: list[str]


def inspect_ai_backend(backend: str) -> AIBackendStatus:
    normalized = (backend or "classical").strip().lower()
    if normalized == "classical":
        return AIBackendStatus(
            backend="classical",
            available=True,
            summary="Classical segmentation backend is available.",
            missing_packages=[],
            recommended_labels=[],
        )

    if normalized in {"grounded_sam2", "grounded_sam_hf", "grounded_sam"}:
        normalized = "grounded_sam_hf"

    if normalized != "grounded_sam_hf":
        return AIBackendStatus(
            backend=normalized,
            available=False,
            summary=f"Unknown AI backend: {normalized}",
            missing_packages=[],
            recommended_labels=DEFAULT_AI_LABELS,
        )

    required_packages = {
        "torch": "torch",
        "transformers": "transformers",
        "huggingface_hub": "huggingface-hub",
    }
    missing = [display_name for module_name, display_name in required_packages.items() if importlib.util.find_spec(module_name) is None]
    available = len(missing) == 0
    if available:
        summary = "GroundingDINO + SAM multi-view backend is available."
    else:
        summary = (
            "Grounded SAM backend is not installed yet. "
            "This proof-of-concept backend expects local open-source packages for Hugging Face Transformers, Grounding DINO, and SAM."
        )
    return AIBackendStatus(
        backend="grounded_sam_hf",
        available=available,
        summary=summary,
        missing_packages=missing,
        recommended_labels=DEFAULT_AI_LABELS,
    )
