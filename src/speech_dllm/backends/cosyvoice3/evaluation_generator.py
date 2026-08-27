"""CosyVoice implementation of the backend-neutral speech evaluation generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from speech_dllm.backends.cosyvoice3.inference_runner import CosyVoice3InferenceSession
from speech_dllm.backends.cosyvoice3.prompts import DEFAULT_COSYVOICE3_INSTRUCTION
from speech_dllm.evaluation.artifacts import GenerationArtifact
from speech_dllm.evaluation.speech_manifest import SpeechEvaluationCase


@dataclass(frozen=True, slots=True)
class CosyVoice3EvaluationGenerator:
    session: CosyVoice3InferenceSession

    @property
    def recipe_digest(self) -> str:
        return self.session.resolved_recipe.digest

    @property
    def checkpoint_digest(self) -> str:
        return self.session.checkpoint_digest

    @property
    def checkpoint_step(self) -> int | None:
        return self.session.checkpoint_step

    def generate(
        self,
        case: SpeechEvaluationCase,
        *,
        seed: int,
        output_audio_path: Path,
    ) -> GenerationArtifact:
        return self.session.sample(
            prompt_audio_path=case.prompt_audio_path,
            prompt_text=case.prompt_text,
            target_text=case.target_text,
            output_audio_path=output_audio_path,
            seed=seed,
            target_frames=case.target_frames,
            instruction=case.instruction or DEFAULT_COSYVOICE3_INSTRUCTION,
            case_id=case.case_id,
            prompt_utterance_id=case.prompt_utterance_id,
            target_utterance_id=case.target_utterance_id,
            language=case.language,
        ).artifact
