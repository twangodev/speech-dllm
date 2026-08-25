from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile
import torch

from speech_dllm.backends.cosyvoice3.autoregressive_generator import (
    CosyVoice3AutoregressiveGenerator,
)
from speech_dllm.evaluation import SpeechEvaluationCase


class FixtureRuntime:
    sample_rate = 24_000

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def inference_zero_shot(
        self,
        target_text: str,
        prompt_text: str,
        prompt_audio_path: str,
        **kwargs: object,
    ) -> tuple[dict[str, torch.Tensor], ...]:
        self.calls.append(
            {
                "target_text": target_text,
                "prompt_text": prompt_text,
                "prompt_audio_path": prompt_audio_path,
                **kwargs,
            }
        )
        return (
            {"tts_speech": torch.zeros(1, 1_200)},
            {"tts_speech": torch.ones(1, 1_200) * 0.1},
        )


def test_native_ar_generator_writes_backend_neutral_evidence(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.wav"
    soundfile.write(prompt_path, np.zeros(16_000, dtype=np.float32), 16_000)
    runtime = FixtureRuntime()
    generator = CosyVoice3AutoregressiveGenerator(
        runtime=runtime,
        recipe_digest="ar-recipe-sha",
        checkpoint_digest="base-model-sha",
    )
    output_path = tmp_path / "sample.wav"

    artifact = generator.generate(
        SpeechEvaluationCase(
            case_id="case-1",
            prompt_audio_path=prompt_path,
            prompt_text="Prompt transcript.",
            target_text="Target sentence.",
        ),
        seed=42,
        output_audio_path=output_path,
    )

    assert output_path.is_file()
    assert output_path.with_name("sample.artifact.json").is_file()
    assert artifact.case.case_id == "case-1"
    assert artifact.metrics["audio_duration_seconds"] == 0.1
    assert artifact.metrics["end_to_end_rtf"] >= 0
    assert "token_rtf" not in artifact.metrics
    assert runtime.calls[0]["target_text"] == "Target sentence."
    assert runtime.calls[0]["prompt_text"] == (
        "You are a helpful assistant.<|endofprompt|>Prompt transcript."
    )
    assert runtime.calls[0]["prompt_audio_path"] == str(prompt_path)
