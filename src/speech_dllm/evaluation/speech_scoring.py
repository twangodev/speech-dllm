"""Content-addressed speech-recognition scoring identities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SpeechEvaluationScoringProfile(BaseModel):
    """Everything that can change a generated-audio transcription score."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    transcriber_name: str = Field(min_length=1)
    transcriber_implementation_identity: str = Field(min_length=1)
    transcriber_model_directory: Path
    transcriber_model_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    transcription_dtype: Literal["float16", "float32"]
    transcription_batch_size: int = Field(gt=0)
    verification_pass_count: int = Field(default=1, gt=0)
    language: str = Field(min_length=1)
    task: str = Field(min_length=1)
    word_error_metric_identity: str = Field(min_length=1)

    @property
    def digest(self) -> str:
        encoded = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
