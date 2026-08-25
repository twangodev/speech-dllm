from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch

from speech_dllm.evaluation.seed_tts_speaker_similarity import (
    SeedTtsWavLmSpeakerSimilarity,
    _validate_checkpoint_coverage,
)


class FixtureEmbeddingModel:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        mean = waveform.mean(dim=1)
        return torch.stack((mean, mean * 2), dim=1)


def test_similarity_scores_and_caches_full_utterance_embeddings(tmp_path: Path) -> None:
    positive_path = tmp_path / "positive.wav"
    negative_path = tmp_path / "negative.wav"
    soundfile.write(positive_path, np.full(24_000, 0.25, dtype=np.float32), 24_000)
    soundfile.write(negative_path, np.full(16_000, -0.25, dtype=np.float32), 16_000)
    model = FixtureEmbeddingModel()
    scorer = SeedTtsWavLmSpeakerSimilarity(
        model=model,
        model_digest="speaker-model-sha",
        device=torch.device("cpu"),
    )

    assert scorer.score(positive_path, positive_path) == pytest.approx(1.0)
    assert scorer.score(positive_path, negative_path) == pytest.approx(-1.0)
    assert model.calls == 2


def test_checkpoint_coverage_allows_official_training_only_projection() -> None:
    _validate_checkpoint_coverage(
        missing_keys=[],
        unexpected_keys=["loss_calculator.projection.weight"],
    )


def test_checkpoint_coverage_rejects_inference_model_mismatch() -> None:
    with pytest.raises(ValueError, match=r"encoder\.weight"):
        _validate_checkpoint_coverage(
            missing_keys=["encoder.weight"],
            unexpected_keys=["loss_calculator.projection.weight"],
        )
