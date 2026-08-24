"""Contract for translating user/backend inputs into denoiser conditioning."""

from __future__ import annotations

from typing import Protocol, TypeVar

RawConditioningT = TypeVar("RawConditioningT", contravariant=True)
EncodedConditioningT = TypeVar("EncodedConditioningT", covariant=True)


class ConditioningEncoder(Protocol[RawConditioningT, EncodedConditioningT]):
    """Build backend-specific conditioning without leaking it into diffusion code."""

    def encode_conditioning(self, raw: RawConditioningT) -> EncodedConditioningT: ...
