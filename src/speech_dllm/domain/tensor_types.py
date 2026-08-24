"""Named tensor shapes used by the public speech-dLLM domain model."""

from __future__ import annotations

from jaxtyping import Bool, Float, Int
from torch import Tensor

SpeechTokenTensor = Int[Tensor, "batch time codebook"]
FramePositionTensor = Bool[Tensor, "batch time"]
TokenPositionTensor = Bool[Tensor, "batch time codebook"]
NoiseLevelTensor = Float[Tensor, "batch"]
CodebookLogitTensor = Float[Tensor, "batch time vocabulary"]
