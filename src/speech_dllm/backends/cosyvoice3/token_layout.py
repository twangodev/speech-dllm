"""CosyVoice 3 token vocabulary, temporal layout, and capabilities."""

from fractions import Fraction

from speech_dllm.domain import BackendCapabilities, CodebookRole, CodebookSpec, SpeechTokenLayout

COSYVOICE3_VOCABULARY_SIZE = 6561
COSYVOICE3_MASK_TOKEN_ID = 6565
COSYVOICE3_LAYOUT = SpeechTokenLayout(
    codebooks=(
        CodebookSpec(
            name="semantic",
            role=CodebookRole.SEMANTIC,
            vocabulary_size=COSYVOICE3_VOCABULARY_SIZE,
            mask_token_id=COSYVOICE3_MASK_TOKEN_ID,
        ),
    ),
    frame_rate_hz=Fraction(25, 1),
)
COSYVOICE3_CAPABILITIES = BackendCapabilities(
    backend_name="cosyvoice3",
    supported_codebook_counts=frozenset({1}),
    supports_semantic_only_diffusion=True,
    supports_joint_codebook_diffusion=False,
    supports_prompt_speech=True,
    has_separate_renderer=True,
    has_separate_codebook_completer=False,
)
