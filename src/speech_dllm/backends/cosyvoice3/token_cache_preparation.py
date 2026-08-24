"""Resumable CosyVoice3 speech-token cache preparation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
import torch

from speech_dllm.backends.cosyvoice3.audio_features import whisper_log_mel_spectrogram
from speech_dllm.backends.cosyvoice3.token_layout import (
    COSYVOICE3_MASK_TOKEN_ID,
    COSYVOICE3_VOCABULARY_SIZE,
)
from speech_dllm.data import (
    CodebookFingerprint,
    CorpusManifest,
    SpeechTokenLayoutFingerprint,
    TokenCacheEntry,
    TokenCacheFingerprint,
    TokenCacheReader,
    TokenCacheWriter,
)
from speech_dllm.data.corpora import LibriTtsAudioLocator
from speech_dllm.data.token_extraction_workspace import TokenExtractionWorkspace
from speech_dllm.experiments.provenance import sha256_file

TOKENIZER_FILENAME = "speech_tokenizer_v3.batch.onnx"


class BatchSpeechTokenExtractor(Protocol):
    """Turn one ordered audio batch into one token sequence per utterance."""

    def extract(self, audio_paths: Sequence[Path]) -> tuple[npt.NDArray[np.int64], ...]: ...


@dataclass(frozen=True, slots=True)
class TokenCachePreparationProgress:
    completed: int
    total: int
    extracted_this_run: int

    @property
    def remaining(self) -> int:
        return self.total - self.completed


@dataclass(frozen=True, slots=True)
class TokenCachePreparationResult:
    fingerprint: TokenCacheFingerprint
    completed: int
    total: int
    extracted_this_run: int
    cache_directory: Path | None
    workspace_path: Path

    @property
    def ready(self) -> bool:
        return self.cache_directory is not None


class CosyVoice3BatchSpeechTokenizer:
    """Batched ONNX adapter for the pinned CosyVoice3 tokenizer checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device_id: int = 0,
        feature_workers: int = 8,
    ) -> None:
        if feature_workers <= 0:
            raise ValueError("feature_workers must be positive")
        import onnxruntime

        checkpoint = Path(checkpoint_path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"CosyVoice tokenizer checkpoint is missing: {checkpoint}")
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            str(checkpoint),
            sess_options=options,
            providers=[("CUDAExecutionProvider", {"device_id": device_id})],
        )
        if "CUDAExecutionProvider" not in self._session.get_providers():
            raise RuntimeError("CosyVoice token extraction requires ONNX CUDAExecutionProvider")
        self._feature_workers = feature_workers

    def extract(self, audio_paths: Sequence[Path]) -> tuple[npt.NDArray[np.int64], ...]:
        if not audio_paths:
            return ()
        with ThreadPoolExecutor(max_workers=self._feature_workers) as executor:
            features = tuple(executor.map(_load_whisper_features, audio_paths))
        feature_lengths = np.asarray([feature.shape[1] for feature in features], dtype=np.int32)
        padded = torch.nn.utils.rnn.pad_sequence(
            [feature.transpose(0, 1) for feature in features],
            batch_first=True,
        ).transpose(1, 2)
        inputs = self._session.get_inputs()
        raw_tokens = self._session.run(
            None,
            {
                inputs[0].name: padded.numpy(),
                inputs[1].name: feature_lengths,
            },
        )[0]
        token_lengths = _token_lengths_for_feature_lengths(feature_lengths)
        return tuple(
            np.asarray(tokens[:token_length], dtype=np.int64).reshape(-1, 1)
            for tokens, token_length in zip(raw_tokens, token_lengths, strict=True)
        )


class CosyVoice3TokenCachePreparer:
    """Extract missing entries, checkpoint them, and atomically publish completeness."""

    def __init__(
        self,
        *,
        manifest: CorpusManifest,
        audio_locator: LibriTtsAudioLocator,
        extractor: BatchSpeechTokenExtractor,
        fingerprint: TokenCacheFingerprint,
        cache_root: str | Path,
        workspace_root: str | Path,
        batch_size: int = 32,
        progress: Callable[[TokenCachePreparationProgress], None] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.manifest = manifest
        self.audio_locator = audio_locator
        self.extractor = extractor
        self.fingerprint = fingerprint
        self.cache_root = Path(cache_root)
        self.workspace_path = Path(workspace_root) / f"{fingerprint.digest}.sqlite3"
        self.batch_size = batch_size
        self.progress = progress

    def prepare(self, *, max_utterances: int | None = None) -> TokenCachePreparationResult:
        if max_utterances is not None and max_utterances <= 0:
            raise ValueError("max_utterances must be positive when set")
        expected_ids = tuple(record.utterance_id for record in self.manifest)
        cache_directory = self.cache_root / self.fingerprint.digest
        if cache_directory.exists():
            TokenCacheReader(
                cache_directory,
                expected_fingerprint=self.fingerprint,
            ).require_exact_coverage(expected_ids)
            return TokenCachePreparationResult(
                fingerprint=self.fingerprint,
                completed=len(expected_ids),
                total=len(expected_ids),
                extracted_this_run=0,
                cache_directory=cache_directory,
                workspace_path=self.workspace_path,
            )

        extracted_this_run = 0
        with TokenExtractionWorkspace(self.workspace_path, self.fingerprint) as workspace:
            completed_ids = workspace.completed_utterance_ids()
            missing_records = tuple(
                record for record in self.manifest if record.utterance_id not in completed_ids
            )
            if max_utterances is not None:
                missing_records = missing_records[:max_utterances]
            for offset in range(0, len(missing_records), self.batch_size):
                batch = missing_records[offset : offset + self.batch_size]
                audio_paths = tuple(
                    self.audio_locator.resolve(record.audio_uri) for record in batch
                )
                token_sequences = self.extractor.extract(audio_paths)
                if len(token_sequences) != len(batch):
                    raise RuntimeError(
                        "CosyVoice tokenizer returned a different number of sequences than inputs"
                    )
                inserted = workspace.store(
                    TokenCacheEntry(record.utterance_id, tokens)
                    for record, tokens in zip(batch, token_sequences, strict=True)
                )
                extracted_this_run += inserted
                self._report_progress(workspace.completed_count, extracted_this_run)

            completed = workspace.completed_count
            if completed != len(expected_ids):
                return TokenCachePreparationResult(
                    fingerprint=self.fingerprint,
                    completed=completed,
                    total=len(expected_ids),
                    extracted_this_run=extracted_this_run,
                    cache_directory=None,
                    workspace_path=self.workspace_path,
                )
            published = TokenCacheWriter(
                self.cache_root,
                self.fingerprint,
                expected_utterance_ids=expected_ids,
            ).publish(workspace.entries())

        return TokenCachePreparationResult(
            fingerprint=self.fingerprint,
            completed=len(expected_ids),
            total=len(expected_ids),
            extracted_this_run=extracted_this_run,
            cache_directory=published,
            workspace_path=self.workspace_path,
        )

    def _report_progress(self, completed: int, extracted_this_run: int) -> None:
        if self.progress is not None:
            self.progress(
                TokenCachePreparationProgress(
                    completed=completed,
                    total=len(self.manifest),
                    extracted_this_run=extracted_this_run,
                )
            )


def cosyvoice3_token_cache_fingerprint(
    manifest: CorpusManifest,
    *,
    tokenizer_checkpoint: str | Path,
    backend_revision: str,
) -> TokenCacheFingerprint:
    import onnxruntime
    import soundfile
    import torchaudio

    return TokenCacheFingerprint(
        manifest_sha256=manifest.digest,
        backend_name="cosyvoice3",
        backend_revision=backend_revision,
        checkpoint_sha256=sha256_file(Path(tokenizer_checkpoint)),
        preprocessing={
            "audio_sample_rate_hz": 16_000,
            "feature": "whisper_slaney_log_mel",
            "n_mels": 128,
            "onnxruntime_version": str(onnxruntime.__version__),
            "soundfile_version": str(soundfile.__version__),
            "token_length_rule": "ceil(feature_frames/4)",
            "torch_version": str(torch.__version__),
            "torchaudio_version": str(torchaudio.__version__),
            "tokenizer_filename": TOKENIZER_FILENAME,
        },
        layout=SpeechTokenLayoutFingerprint(
            frame_rate_hz=Fraction(25, 1),
            codebooks=(
                CodebookFingerprint(
                    name="semantic",
                    role="semantic",
                    vocabulary_size=COSYVOICE3_VOCABULARY_SIZE,
                    mask_token_id=COSYVOICE3_MASK_TOKEN_ID,
                ),
            ),
        ),
    )


def _load_whisper_features(audio_path: Path) -> torch.Tensor:
    import soundfile
    import torchaudio

    audio, sample_rate = soundfile.read(
        audio_path,
        dtype="float32",
        always_2d=True,
    )
    waveform = torch.from_numpy(audio.T)
    waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != 16_000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 16_000)
    return whisper_log_mel_spectrogram(waveform, n_mels=128).squeeze(0)


def _token_lengths_for_feature_lengths(
    feature_lengths: npt.NDArray[np.int32],
) -> npt.NDArray[np.int32]:
    """Match the tokenizer's stride-four convolution with ceiling division."""

    return (feature_lengths + 3) // 4
