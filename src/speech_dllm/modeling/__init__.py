"""Model transformations used by speech-token denoisers."""

from speech_dllm.modeling.attention_layout import PrefixBidirectionalAttention
from speech_dllm.modeling.local_convolution import LocalConvolutionResidual
from speech_dllm.modeling.parameter_adaptation import LoraAdaptation, freeze_parameters
from speech_dllm.modeling.trainable_state import TrainableParameterState

__all__ = [
    "LocalConvolutionResidual",
    "LoraAdaptation",
    "PrefixBidirectionalAttention",
    "TrainableParameterState",
    "freeze_parameters",
]
