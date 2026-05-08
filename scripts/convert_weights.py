"""Convert the upstream MGeo checkpoint into MAX-ready artifacts."""

import json
from pathlib import Path
import sys

import torch
from safetensors.numpy import save_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mgeo_export.weights import (
    adapt_weight_name,
    registry_data_path,
    registry_manifest_path,
    write_registry_pack,
)

MODEL_DIR = PROJECT_ROOT / "model"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
OUTPUT = WEIGHTS_DIR / "mgeo.safetensors"


def main() -> None:
    pytorch_bin = MODEL_DIR / "pytorch_model.bin"
    if not pytorch_bin.exists():
        raise FileNotFoundError(
            f"missing {pytorch_bin}. Run `pixi run download-model` first."
        )

    raw_state = torch.load(pytorch_bin, map_location="cpu", weights_only=False)
    adapted_tensors: dict[str, object] = {}
    for key, value in raw_state.items():
        adapted_name = adapt_weight_name(key)
        if adapted_name is None:
            continue
        adapted_tensors[adapted_name] = value.detach().to(torch.float32).cpu().numpy()

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    save_file(adapted_tensors, str(OUTPUT))
    manifest_path = registry_manifest_path(OUTPUT)
    data_path = registry_data_path(OUTPUT)
    write_registry_pack(adapted_tensors, manifest_path, data_path)
    write_labels_file()

    print(f"[convert] wrote {len(adapted_tensors)} tensors to {OUTPUT}")
    print(f"[convert] wrote registry manifest to {manifest_path}")
    print(f"[convert] wrote registry data to {data_path}")
    print(f"[convert] wrote labels to {MODEL_DIR / 'labels.txt'}")


def write_labels_file() -> None:
    configuration_json = json.loads(
        (MODEL_DIR / "configuration.json").read_text(encoding="utf-8")
    )
    labels = [
        configuration_json["model"]["id2label"][str(index)]
        for index in range(configuration_json["model"]["num_labels"])
    ]
    (MODEL_DIR / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
