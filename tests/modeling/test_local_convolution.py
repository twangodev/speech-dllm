import torch
from torch import nn

from speech_dllm.modeling.local_convolution import (
    LocalConvolutionResidual,
    TransformerLayerWithLocalConvolution,
)


def test_local_convolution_preserves_sequence_shape() -> None:
    adapter = LocalConvolutionResidual(hidden_size=8, kernel_size=3, dropout=0.0)
    inputs = torch.randn(2, 7, 8)

    assert adapter(inputs).shape == inputs.shape


def test_layer_wrapper_preserves_auxiliary_outputs() -> None:
    class TupleLayer(nn.Module):
        def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, str]:
            return inputs, "cache"

    wrapped = TransformerLayerWithLocalConvolution(
        TupleLayer(),
        LocalConvolutionResidual(hidden_size=4, kernel_size=3, dropout=0.0),
    )

    hidden, cache = wrapped(torch.randn(1, 3, 4))

    assert hidden.shape == (1, 3, 4)
    assert cache == "cache"
