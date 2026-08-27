from fractions import Fraction

import pytest
import torch
from torch import Tensor

from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    CleanTokenDistribution,
    CodebookRole,
    CodebookSpec,
    DenoisingState,
    SpeechTokenLayout,
    TokenPositionMask,
)
from speech_dllm.domain.token_generation_stages import (
    CodecCompleteSpeechTokenLattice,
    GeneratedSpeechTokenLattice,
)
from speech_dllm.generation import SpeechGenerator, SpeechTokenGenerationResult
from speech_dllm.sampling import IterativeMaskedSampler


class PositionDenoiser:
    def __init__(self, layout: SpeechTokenLayout) -> None:
        self.layout = layout

    def predict_clean_tokens(
        self,
        state: DenoisingState,
        conditioning: object,
    ) -> CleanTokenDistribution:
        del conditioning
        vocabulary_size = self.layout.codebooks[0].vocabulary_size
        target_ids = (
            torch.arange(
                state.noisy_tokens.tokens.shape[1], device=state.noisy_tokens.tokens.device
            )
            + 1
        ) % vocabulary_size
        target_ids = target_ids[None, :].expand(state.noisy_tokens.batch_size, -1)
        logits = torch.full((*target_ids.shape, vocabulary_size), -100.0)
        logits.scatter_(-1, target_ids.unsqueeze(-1), 100.0)
        return CleanTokenDistribution((logits,), self.layout)


class IdentityCompleter:
    def __init__(self, layout: SpeechTokenLayout) -> None:
        self.generated_layout = layout
        self.codec_layout = layout

    def complete_lattice(
        self,
        generated_tokens: GeneratedSpeechTokenLattice,
        conditioning: object,
    ) -> CodecCompleteSpeechTokenLattice:
        del conditioning
        return CodecCompleteSpeechTokenLattice(generated_tokens.lattice)


class TokenWaveformRenderer:
    def __init__(self) -> None:
        self.render_count = 0

    def render(
        self,
        tokens: CodecCompleteSpeechTokenLattice,
        conditioning: object,
        *,
        seed: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        del conditioning, seed
        self.render_count += 1
        lattice = tokens.lattice
        return (
            lattice.tokens[..., 0].to(torch.float32),
            lattice.valid_positions.sum(dim=1),
        )


def test_generator_composes_sampling_completion_and_rendering() -> None:
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 8, mask_token_id=9),),
        frame_rate_hz=Fraction(25, 1),
    )
    renderer = TokenWaveformRenderer()
    generator = SpeechGenerator[object, object, object](
        generated_layout=layout,
        denoiser=PositionDenoiser(layout),
        sampler=IterativeMaskedSampler(maximum_steps=2),
        lattice_completer=IdentityCompleter(layout),
        waveform_renderer=renderer,
    )

    result = generator.generate(
        target_lengths=torch.tensor([4, 2]),
        denoiser_conditioning=object(),
        completion_conditioning=object(),
        render_conditioning=object(),
        random_generator=torch.Generator().manual_seed(7),
        record_trace=True,
    )

    assert result.generated_tokens.lattice.tokens.tolist() == [
        [[1], [2], [3], [4]],
        [[1], [2], [0], [0]],
    ]
    assert result.waveforms.tolist() == [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 0.0, 0.0]]
    assert result.waveform_lengths.tolist() == [4, 2]
    assert result.trace is not None
    assert len(result.trace.steps) == 2
    assert renderer.render_count == 1


def test_generator_exposes_tokens_before_rendering() -> None:
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 8, mask_token_id=9),),
        frame_rate_hz=Fraction(25, 1),
    )
    renderer = TokenWaveformRenderer()
    generator = SpeechGenerator[object, object, object](
        generated_layout=layout,
        denoiser=PositionDenoiser(layout),
        sampler=IterativeMaskedSampler(maximum_steps=2),
        lattice_completer=IdentityCompleter(layout),
        waveform_renderer=renderer,
    )

    token_generation = generator.generate_tokens(
        target_lengths=torch.tensor([4]),
        denoiser_conditioning=object(),
        random_generator=torch.Generator().manual_seed(7),
        record_trace=True,
    )

    assert isinstance(token_generation, SpeechTokenGenerationResult)
    assert token_generation.generated_tokens.lattice.tokens.tolist() == [[[1], [2], [3], [4]]]
    assert renderer.render_count == 0

    result = generator.render_tokens(
        token_generation,
        completion_conditioning=object(),
        render_conditioning=object(),
        seed=7,
    )

    assert result.waveforms.tolist() == [[1.0, 2.0, 3.0, 4.0]]
    assert renderer.render_count == 1


def test_generator_repairs_only_selected_positions_without_rendering() -> None:
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 8, mask_token_id=9),),
        frame_rate_hz=Fraction(25, 1),
    )
    renderer = TokenWaveformRenderer()
    generator = SpeechGenerator[object, object, object](
        generated_layout=layout,
        denoiser=PositionDenoiser(layout),
        sampler=IterativeMaskedSampler(maximum_steps=2),
        lattice_completer=IdentityCompleter(layout),
        waveform_renderer=renderer,
    )
    initial_lattice = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[7], [7], [7], [4]]]),
        valid_positions=torch.ones((1, 4), dtype=torch.bool),
        layout=layout,
    )
    initial = SpeechTokenGenerationResult(
        generated_tokens=GeneratedSpeechTokenLattice(initial_lattice),
        trace=None,
        denoising_seconds=0.1,
    )
    repair_values = torch.zeros_like(initial_lattice.tokens, dtype=torch.bool)
    repair_values[:, :3] = True

    repaired = generator.repair_tokens(
        initial,
        TokenPositionMask(repair_values),
        denoiser_conditioning=object(),
        repair_sampler=IterativeMaskedSampler(maximum_steps=2),
        random_generator=torch.Generator().manual_seed(11),
        record_trace=True,
    )

    assert repaired.generated_tokens.lattice.tokens.tolist() == [[[1], [2], [3], [4]]]
    assert repaired.trace is not None
    assert [step.noise_levels_after.item() for step in repaired.trace.steps] == pytest.approx(
        [0.5, 0.0]
    )
    assert renderer.render_count == 0
