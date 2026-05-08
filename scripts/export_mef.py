"""Export the MGeo MAX graph to a device-specific MEF file."""

import argparse
import json
import platform
import sys
from pathlib import Path

from max.driver import Accelerator, CPU, accelerator_count
from max.engine import InferenceSession
from max.graph import DeviceRef

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mgeo_export.config import MGeoModelConfig
from mgeo_export.graph import MGeoGraphConfig, build_graph
from mgeo_export.weights import load_state_dict

DEFAULT_MODEL_DIR = PROJECT_ROOT / "model"
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "mgeo.safetensors"
DEFAULT_OUTPUT = PROJECT_ROOT / "weights" / "mgeo.mef"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the MGeo MAX graph to a MEF file")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default="gpu")
    return parser.parse_args()


def select_device(device_name: str):
    normalized = device_name.lower()
    if normalized == "cpu":
        return CPU()
    if normalized == "gpu":
        return Accelerator()
    if normalized == "auto":
        if platform.system() == "Darwin":
            return CPU()
        return Accelerator() if accelerator_count() > 0 else CPU()
    raise ValueError(f"unsupported device '{device_name}', expected auto/cpu/gpu")


def main() -> None:
    args = parse_args()

    device = select_device(args.device)
    device_ref = DeviceRef(device.label, device.id)
    config = MGeoModelConfig.from_model_dir(args.model_dir)
    graph_config = MGeoGraphConfig.from_model_config(config, device_ref)
    state_dict = load_state_dict(args.weights)

    session = InferenceSession(devices=[device])
    model = session.load(build_graph(graph_config, state_dict), weights_registry=state_dict)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model._export_mef(str(args.output))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "requested_device": args.device,
                "resolved_device": device.label,
            }
        )
    )


if __name__ == "__main__":
    main()

