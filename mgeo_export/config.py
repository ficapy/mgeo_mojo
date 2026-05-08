"""Configuration loading for the MGeo token-classification model."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(kw_only=True)
class MGeoModelConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    hidden_act: str
    max_position_embeddings: int
    type_vocab_size: int
    layer_norm_eps: float
    num_labels: int

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "MGeoModelConfig":
        model_dir = Path(model_dir)
        config_json = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        configuration_json = json.loads(
            (model_dir / "configuration.json").read_text(encoding="utf-8")
        )
        model_meta = configuration_json["model"]
        return cls(
            vocab_size=config_json["vocab_size"],
            hidden_size=config_json["hidden_size"],
            num_hidden_layers=config_json["num_hidden_layers"],
            num_attention_heads=config_json["num_attention_heads"],
            intermediate_size=config_json["intermediate_size"],
            hidden_act=config_json["hidden_act"],
            max_position_embeddings=config_json["max_position_embeddings"],
            type_vocab_size=config_json["type_vocab_size"],
            layer_norm_eps=config_json.get("layer_norm_eps", 1e-12),
            num_labels=model_meta["num_labels"],
        )

