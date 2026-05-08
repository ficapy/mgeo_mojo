"""MAX graph for the single-modal MGeo token-classification model."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, TensorValue, ops
from max.nn.activation import activation_function_from_name
from max.nn.embedding import Embedding
from max.nn.layer import Module
from max.nn.linear import Linear
from max.nn.norm import LayerNorm
from max.nn.sequential import Sequential

from .config import MGeoModelConfig


@dataclass(kw_only=True)
class MGeoGraphConfig:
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
    dtype: DType
    device: DeviceRef

    @classmethod
    def from_model_config(
        cls, model_config: MGeoModelConfig, device: DeviceRef
    ) -> "MGeoGraphConfig":
        return cls(
            vocab_size=model_config.vocab_size,
            hidden_size=model_config.hidden_size,
            num_hidden_layers=model_config.num_hidden_layers,
            num_attention_heads=model_config.num_attention_heads,
            intermediate_size=model_config.intermediate_size,
            hidden_act=model_config.hidden_act,
            max_position_embeddings=model_config.max_position_embeddings,
            type_vocab_size=model_config.type_vocab_size,
            layer_norm_eps=model_config.layer_norm_eps,
            num_labels=model_config.num_labels,
            dtype=DType.float32,
            device=device,
        )


class BertEmbeddings(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.word_embeddings = Embedding(
            config.vocab_size,
            config.hidden_size,
            config.dtype,
            config.device,
        )
        self.position_embeddings = Embedding(
            config.max_position_embeddings,
            config.hidden_size,
            config.dtype,
            config.device,
        )
        self.token_type_embeddings = Embedding(
            config.type_vocab_size,
            config.hidden_size,
            config.dtype,
            config.device,
        )
        self.layer_norm = LayerNorm(
            config.hidden_size,
            devices=[config.device],
            dtype=DType.float32,
            eps=config.layer_norm_eps,
            use_bias=True,
        )

    def __call__(
        self,
        input_ids: TensorValue,
        token_type_ids: TensorValue | None = None,
    ) -> TensorValue:
        seq_length = input_ids.shape[1]
        position_ids = ops.range(0, seq_length, dtype=DType.int64, device=DeviceRef.CPU())
        position_ids = ops.unsqueeze(position_ids, 0).to(input_ids.device)
        if token_type_ids is None:
            token_type_ids = ops.broadcast_to(
                ops.constant(0, DType.int64, device=input_ids.device),
                input_ids.shape,
            )
        embeddings = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(position_ids)
            + self.token_type_embeddings(token_type_ids)
        )
        return self.layer_norm(embeddings)


class BertSelfAttention(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = Linear(
            config.hidden_size,
            self.all_head_size,
            config.dtype,
            config.device,
            has_bias=True,
        )
        self.key = Linear(
            config.hidden_size,
            self.all_head_size,
            config.dtype,
            config.device,
            has_bias=True,
        )
        self.value = Linear(
            config.hidden_size,
            self.all_head_size,
            config.dtype,
            config.device,
            has_bias=True,
        )

    def _transpose_for_scores(self, x: TensorValue) -> TensorValue:
        x = ops.reshape(
            x,
            x.shape[:-1] + [self.num_attention_heads, self.attention_head_size],
        )
        return ops.permute(x, [0, 2, 1, 3])

    def __call__(
        self,
        hidden_states: TensorValue,
        attention_mask: TensorValue,
    ) -> TensorValue:
        query_layer = self._transpose_for_scores(self.query(hidden_states))
        key_layer = self._transpose_for_scores(self.key(hidden_states))
        value_layer = self._transpose_for_scores(self.value(hidden_states))

        attention_scores = query_layer @ key_layer.transpose(-1, -2)
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask
        attention_probs = ops.softmax(attention_scores)
        context_layer = attention_probs @ value_layer
        context_layer = ops.permute(context_layer, [0, 2, 1, 3])
        return ops.reshape(
            context_layer,
            context_layer.shape[:-2] + [self.all_head_size],
        )


class BertSelfOutput(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.dense = Linear(
            config.hidden_size,
            config.hidden_size,
            config.dtype,
            config.device,
            has_bias=True,
        )
        self.layer_norm = LayerNorm(
            config.hidden_size,
            devices=[config.device],
            dtype=DType.float32,
            eps=config.layer_norm_eps,
            use_bias=True,
        )

    def __call__(
        self,
        hidden_states: TensorValue,
        input_tensor: TensorValue,
    ) -> TensorValue:
        return self.layer_norm(self.dense(hidden_states) + input_tensor)


class BertAttention(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.self = BertSelfAttention(config)
        self.output = BertSelfOutput(config)

    def __call__(
        self,
        hidden_states: TensorValue,
        attention_mask: TensorValue,
    ) -> TensorValue:
        return self.output(self.self(hidden_states, attention_mask), hidden_states)


class BertIntermediate(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.dense = Linear(
            config.hidden_size,
            config.intermediate_size,
            config.dtype,
            config.device,
            has_bias=True,
        )
        self.intermediate_act_fn = activation_function_from_name(config.hidden_act)

    def __call__(self, hidden_states: TensorValue) -> TensorValue:
        return self.intermediate_act_fn(self.dense(hidden_states))


class BertOutput(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.dense = Linear(
            config.intermediate_size,
            config.hidden_size,
            config.dtype,
            config.device,
            has_bias=True,
        )
        self.layer_norm = LayerNorm(
            config.hidden_size,
            devices=[config.device],
            dtype=DType.float32,
            eps=config.layer_norm_eps,
            use_bias=True,
        )

    def __call__(
        self,
        hidden_states: TensorValue,
        input_tensor: TensorValue,
    ) -> TensorValue:
        return self.layer_norm(self.dense(hidden_states) + input_tensor)


class BertLayer(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.attention = BertAttention(config)
        self.intermediate = BertIntermediate(config)
        self.output = BertOutput(config)

    def __call__(
        self,
        hidden_states: TensorValue,
        attention_mask: TensorValue,
    ) -> TensorValue:
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return self.output(intermediate_output, attention_output)


class BertEncoder(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.layer = Sequential(
            [BertLayer(config) for _ in range(config.num_hidden_layers)]
        )

    def __call__(
        self,
        hidden_states: TensorValue,
        attention_mask: TensorValue,
    ) -> TensorValue:
        for layer in self.layer.layers:
            hidden_states = layer(hidden_states, attention_mask)
        return hidden_states


class BertTextEncoder(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.embeddings = BertEmbeddings(config)
        self.encoder = BertEncoder(config)

    def __call__(
        self,
        input_ids: TensorValue,
        attention_mask: TensorValue,
    ) -> TensorValue:
        embedding_output = self.embeddings(input_ids)
        extended_attention_mask = ops.reshape(
            attention_mask, ("batch_size", 1, 1, "seq_len")
        )
        extended_attention_mask = (1 - extended_attention_mask) * ops.constant(
            -1e4,
            DType.float32,
            device=attention_mask.device,
        )
        return self.encoder(embedding_output, extended_attention_mask)


class MGeoBackbone(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.text_encoder = BertTextEncoder(config)

    def __call__(
        self,
        input_ids: TensorValue,
        attention_mask: TensorValue,
    ) -> TensorValue:
        return self.text_encoder(input_ids, attention_mask)


class MGeoForTokenClassification(Module):
    def __init__(self, config: MGeoGraphConfig) -> None:
        super().__init__()
        self.bert = MGeoBackbone(config)
        self.classifier = Linear(
            config.hidden_size,
            config.num_labels,
            config.dtype,
            config.device,
            has_bias=True,
        )

    def __call__(
        self,
        input_ids: TensorValue,
        attention_mask: TensorValue,
    ) -> TensorValue:
        return self.classifier(self.bert(input_ids, attention_mask))


def build_graph(
    config: MGeoGraphConfig,
    state_dict: Mapping[str, np.ndarray],
) -> Graph:
    input_ids_type = TensorType(
        DType.int64, shape=["batch_size", "seq_len"], device=config.device
    )
    attention_mask_type = TensorType(
        DType.float32, shape=["batch_size", "seq_len"], device=config.device
    )
    with Graph(
        "mgeo_token_classifier",
        input_types=[input_ids_type, attention_mask_type],
    ) as graph:
        model = MGeoForTokenClassification(config)
        model.load_state_dict(state_dict)
        input_ids = graph.inputs[0].tensor
        attention_mask = graph.inputs[1].tensor
        graph.output(model(input_ids, attention_mask))
    return graph

