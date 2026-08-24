"""Machine-readable backend features used by recipe validation."""

from __future__ import annotations

from dataclasses import dataclass

from speech_dllm.domain.speech_token_layout import SpeechTokenLayout


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """Declares experimental choices supported by one concrete backend."""

    backend_name: str
    supported_codebook_counts: frozenset[int]
    supports_semantic_only_diffusion: bool
    supports_joint_codebook_diffusion: bool
    supports_prompt_speech: bool
    has_separate_renderer: bool
    has_separate_codebook_completer: bool

    def __post_init__(self) -> None:
        if not self.backend_name.strip():
            raise ValueError("backend_name must not be empty")
        if not self.supported_codebook_counts or any(
            count <= 0 for count in self.supported_codebook_counts
        ):
            raise ValueError("supported_codebook_counts must contain positive counts")

    def validate_layout(self, layout: SpeechTokenLayout) -> None:
        if layout.codebook_count not in self.supported_codebook_counts:
            supported = ", ".join(str(count) for count in sorted(self.supported_codebook_counts))
            raise ValueError(
                f"{self.backend_name} supports codebook counts {{{supported}}}, "
                f"not {layout.codebook_count}"
            )
