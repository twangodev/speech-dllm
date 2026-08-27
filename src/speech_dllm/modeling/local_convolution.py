from __future__ import annotations

from typing import Any

from torch import Tensor, nn


class LocalConvolutionResidual(nn.Module):
    """Conformer-style depthwise convolution that restores local speech-token bias."""

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int = 31,
        dropout: float = 0.1,
        *,
        initialize_as_identity: bool = False,
    ) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")

        self.normalization = nn.LayerNorm(hidden_size)
        self.input_projection = nn.Conv1d(hidden_size, hidden_size * 2, kernel_size=1)
        self.gate = nn.GLU(dim=1)
        self.depthwise_convolution = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=hidden_size,
        )
        self.activation = nn.SiLU()
        self.output_projection = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        if initialize_as_identity:
            nn.init.zeros_(self.output_projection.weight)
            if self.output_projection.bias is not None:
                nn.init.zeros_(self.output_projection.bias)

    def forward(self, hidden_states: Tensor) -> Tensor:
        residual = hidden_states
        channels_first = self.normalization(hidden_states).transpose(1, 2)
        adapted = self.input_projection(channels_first)
        adapted = self.gate(adapted)
        adapted = self.depthwise_convolution(adapted)
        adapted = self.activation(adapted)
        adapted = self.output_projection(adapted).transpose(1, 2)
        return residual + self.dropout(adapted)


class TransformerLayerWithLocalConvolution(nn.Module):
    """Preserves an upstream layer's API while adding a trainable local residual."""

    def __init__(self, upstream_layer: nn.Module, adapter: LocalConvolutionResidual) -> None:
        super().__init__()
        self.upstream_layer = upstream_layer
        self.local_convolution = adapter

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        output = self.upstream_layer(*args, **kwargs)
        if isinstance(output, tuple):
            return (self.local_convolution(output[0]), *output[1:])
        if isinstance(output, Tensor):
            return self.local_convolution(output)
        if hasattr(output, "last_hidden_state"):
            output.last_hidden_state = self.local_convolution(output.last_hidden_state)
            return output
        raise TypeError(f"unsupported transformer layer output: {type(output)!r}")


def attach_local_convolution_adapters(
    layers: nn.ModuleList,
    *,
    hidden_size: int,
    kernel_size: int = 31,
    dropout: float = 0.1,
    initialize_as_identity: bool = False,
) -> None:
    for index, layer in enumerate(layers):
        if isinstance(layer, TransformerLayerWithLocalConvolution):
            raise ValueError(f"transformer layer {index} already has a local convolution adapter")
        layers[index] = TransformerLayerWithLocalConvolution(
            layer,
            LocalConvolutionResidual(
                hidden_size,
                kernel_size,
                dropout,
                initialize_as_identity=initialize_as_identity,
            ),
        )
