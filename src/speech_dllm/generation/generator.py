"""Compose iterative token denoising, lattice completion, and waveform rendering."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Generic, TypeVar

import torch
from torch import Generator, Tensor

from speech_dllm.contracts import SpeechDenoiser, TokenLatticeCompleter, WaveformRenderer
from speech_dllm.domain import CorruptedSpeechTokenLattice, DenoisingState, SpeechTokenLayout
from speech_dllm.domain.sampling_trace import SamplingTrace
from speech_dllm.domain.token_generation_stages import (
    CodecCompleteSpeechTokenLattice,
    GeneratedSpeechTokenLattice,
)
from speech_dllm.sampling import IterativeMaskedSampler

DenoiserConditioningT = TypeVar("DenoiserConditioningT")
CompletionConditioningT = TypeVar("CompletionConditioningT")
RenderConditioningT = TypeVar("RenderConditioningT")


@dataclass(frozen=True, slots=True)
class SpeechTokenGenerationResult:
    """Completed speech tokens before the independently costly waveform renderer."""

    generated_tokens: GeneratedSpeechTokenLattice
    codec_tokens: CodecCompleteSpeechTokenLattice
    trace: SamplingTrace | None
    denoising_seconds: float

    def __post_init__(self) -> None:
        if self.codec_tokens.lattice.batch_size != self.generated_tokens.lattice.batch_size:
            raise ValueError("generated and codec-complete tokens need equal batch size")
        if self.denoising_seconds < 0:
            raise ValueError("denoising duration cannot be negative")


@dataclass(frozen=True, slots=True)
class SpeechGenerationResult:
    generated_tokens: GeneratedSpeechTokenLattice
    codec_tokens: CodecCompleteSpeechTokenLattice
    waveforms: Tensor
    waveform_lengths: Tensor
    trace: SamplingTrace | None
    denoising_seconds: float
    rendering_seconds: float

    def __post_init__(self) -> None:
        batch_size = self.generated_tokens.lattice.batch_size
        if self.codec_tokens.lattice.batch_size != batch_size:
            raise ValueError("generated and codec-complete tokens need equal batch size")
        if self.waveforms.ndim != 2 or self.waveforms.shape[0] != batch_size:
            raise ValueError("waveforms must have shape [batch, samples]")
        if self.waveform_lengths.shape != (batch_size,):
            raise ValueError("waveform_lengths must contain one value per generated waveform")
        if self.waveform_lengths.dtype not in (torch.int32, torch.int64):
            raise TypeError("waveform_lengths must use an integer dtype")
        if bool(
            torch.any(
                (self.waveform_lengths < 0) | (self.waveform_lengths > self.waveforms.shape[1])
            ).item()
        ):
            raise ValueError("waveform_lengths must lie within the padded waveform axis")
        if self.denoising_seconds < 0 or self.rendering_seconds < 0:
            raise ValueError("generation durations cannot be negative")


@dataclass(frozen=True, slots=True)
class SpeechGenerator(Generic[DenoiserConditioningT, CompletionConditioningT, RenderConditioningT]):
    """Generate a complete waveform from already prepared backend conditioning."""

    generated_layout: SpeechTokenLayout
    denoiser: SpeechDenoiser[DenoiserConditioningT]
    sampler: IterativeMaskedSampler[DenoiserConditioningT]
    lattice_completer: TokenLatticeCompleter[CompletionConditioningT]
    waveform_renderer: WaveformRenderer[RenderConditioningT]

    def __post_init__(self) -> None:
        if self.lattice_completer.generated_layout != self.generated_layout:
            raise ValueError("lattice completer and generator need the same generated layout")

    def generate(
        self,
        *,
        target_lengths: Tensor,
        denoiser_conditioning: DenoiserConditioningT,
        completion_conditioning: CompletionConditioningT,
        render_conditioning: RenderConditioningT,
        random_generator: Generator | None = None,
        record_trace: bool = False,
    ) -> SpeechGenerationResult:
        token_generation = self.generate_tokens(
            target_lengths=target_lengths,
            denoiser_conditioning=denoiser_conditioning,
            completion_conditioning=completion_conditioning,
            random_generator=random_generator,
            record_trace=record_trace,
        )
        return self.render_tokens(token_generation, render_conditioning)

    def generate_tokens(
        self,
        *,
        target_lengths: Tensor,
        denoiser_conditioning: DenoiserConditioningT,
        completion_conditioning: CompletionConditioningT,
        random_generator: Generator | None = None,
        record_trace: bool = False,
    ) -> SpeechTokenGenerationResult:
        """Denoise and complete speech tokens without invoking waveform synthesis."""

        initial_state = _fully_masked_state(target_lengths, self.generated_layout)

        _synchronize(initial_state.noisy_tokens.tokens.device)
        denoising_started = perf_counter()
        sampling_result = self.sampler.sample(
            self.denoiser,
            initial_state,
            denoiser_conditioning,
            generator=random_generator,
            record_trace=record_trace,
        )
        _synchronize(initial_state.noisy_tokens.tokens.device)
        denoising_seconds = perf_counter() - denoising_started

        generated_tokens = GeneratedSpeechTokenLattice(sampling_result.tokens)
        codec_tokens = self.lattice_completer.complete_lattice(
            generated_tokens,
            completion_conditioning,
        )

        return SpeechTokenGenerationResult(
            generated_tokens=generated_tokens,
            codec_tokens=codec_tokens,
            trace=sampling_result.trace,
            denoising_seconds=denoising_seconds,
        )

    def render_tokens(
        self,
        token_generation: SpeechTokenGenerationResult,
        render_conditioning: RenderConditioningT,
    ) -> SpeechGenerationResult:
        """Render one already-selected token candidate into its final waveform."""

        render_device = token_generation.codec_tokens.lattice.tokens.device
        _synchronize(render_device)
        rendering_started = perf_counter()
        waveforms, waveform_lengths = self.waveform_renderer.render(
            token_generation.codec_tokens,
            render_conditioning,
        )
        _synchronize(waveforms.device)
        rendering_seconds = perf_counter() - rendering_started

        return SpeechGenerationResult(
            generated_tokens=token_generation.generated_tokens,
            codec_tokens=token_generation.codec_tokens,
            waveforms=waveforms,
            waveform_lengths=waveform_lengths,
            trace=token_generation.trace,
            denoising_seconds=token_generation.denoising_seconds,
            rendering_seconds=rendering_seconds,
        )


def _fully_masked_state(
    target_lengths: Tensor,
    layout: SpeechTokenLayout,
) -> DenoisingState:
    if target_lengths.dtype not in (torch.int32, torch.int64) or target_lengths.ndim != 1:
        raise ValueError("target_lengths must be integer with shape [batch]")
    if target_lengths.numel() == 0 or bool(torch.any(target_lengths < 1).item()):
        raise ValueError("target_lengths must contain at least one positive length")

    maximum_length = int(target_lengths.max().item())
    valid_positions = (
        torch.arange(maximum_length, device=target_lengths.device)[None, :]
        < target_lengths[:, None]
    )
    unknown_positions = valid_positions.unsqueeze(-1).expand(
        -1,
        -1,
        layout.codebook_count,
    )
    tokens = torch.zeros(
        (*valid_positions.shape, layout.codebook_count),
        dtype=torch.int64,
        device=target_lengths.device,
    )
    for codebook_index, codebook in enumerate(layout.codebooks):
        tokens[..., codebook_index].masked_fill_(valid_positions, codebook.mask_token_id)

    return DenoisingState(
        noisy_tokens=CorruptedSpeechTokenLattice(
            tokens=tokens,
            valid_positions=valid_positions,
            unknown_positions=unknown_positions,
            layout=layout,
        ),
        noise_levels=torch.ones(
            target_lengths.shape[0],
            dtype=torch.float32,
            device=target_lengths.device,
        ),
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
