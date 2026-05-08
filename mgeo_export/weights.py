"""Weight loading and export helpers for the MGeo MAX runtime."""

from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

DROP_PREFIXES = (
    "bert.gis_encoder.",
    "bert.gis2text.",
    "bert.gis_type.",
    "bert.text_encoder.embeddings.position_ids",
)

RENAME_SUBSTRINGS = {
    ".LayerNorm.": ".layer_norm.",
}

REGISTRY_ALIGNMENT = 64


def adapt_weight_name(name: str) -> str | None:
    if any(name == prefix or name.startswith(prefix) for prefix in DROP_PREFIXES):
        return None
    adapted = name
    for before, after in RENAME_SUBSTRINGS.items():
        adapted = adapted.replace(before, after)
    return adapted


def load_state_dict(weights_path: Path) -> dict[str, np.ndarray]:
    if not weights_path.exists():
        raise FileNotFoundError(
            f"missing weights: {weights_path}. Run `pixi run convert-weights` first."
        )
    state_dict = load_file(str(weights_path))
    return {key: np.ascontiguousarray(value) for key, value in state_dict.items()}


def registry_manifest_path(weights_path: Path) -> Path:
    return weights_path.with_name(f"{weights_path.stem}.registry.tsv")


def registry_data_path(weights_path: Path) -> Path:
    return weights_path.with_name(f"{weights_path.stem}.registry.bin")


def write_registry_pack(
    state_dict: dict[str, np.ndarray],
    manifest_path: Path,
    data_path: Path,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.parent.mkdir(parents=True, exist_ok=True)

    offset = 0
    with data_path.open("wb") as data_file, manifest_path.open(
        "w", encoding="utf-8"
    ) as manifest_file:
        manifest_file.write("mgeo-registry-v1\n")
        for name, value in sorted(state_dict.items()):
            array = np.ascontiguousarray(value)
            raw = array.tobytes(order="C")
            padding = (-offset) % REGISTRY_ALIGNMENT
            if padding:
                data_file.write(b"\x00" * padding)
                offset += padding
            data_file.write(raw)
            manifest_file.write(f"{name}\t{offset}\t{len(raw)}\n")
            offset += len(raw)

