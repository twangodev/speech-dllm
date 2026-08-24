"""Contract for predicting the target token-frame count before denoising."""

from __future__ import annotations

from typing import Protocol, TypeVar

from torch import Tensor

ConditioningT = TypeVar("ConditioningT", contravariant=True)


class TargetLengthEstimator(Protocol[ConditioningT]):
    """Estimate a positive frame count for every conditioning item."""

    def estimate_frame_counts(self, conditioning: ConditioningT) -> Tensor: ...
