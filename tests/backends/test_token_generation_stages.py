import torch

from speech_dllm.backends.cosyvoice3 import COSYVOICE3_LAYOUT
from speech_dllm.backends.cosyvoice3.lattice_completer import IdentityLatticeCompleter
from speech_dllm.backends.cosyvoice3.target_projector import IdentityTargetProjector
from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    CodecCompleteSpeechTokenLattice,
    GeneratedSpeechTokenLattice,
)


def test_cosyvoice_projection_and_completion_make_generation_stages_explicit() -> None:
    codec_target = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[1], [2]]]),
        valid_positions=torch.tensor([[True, True]]),
        layout=COSYVOICE3_LAYOUT,
    )
    projector = IdentityTargetProjector(COSYVOICE3_LAYOUT, COSYVOICE3_LAYOUT)
    completer = IdentityLatticeCompleter(COSYVOICE3_LAYOUT, COSYVOICE3_LAYOUT)

    generated_target = projector.project_training_target(codec_target)
    completed = completer.complete_lattice(
        GeneratedSpeechTokenLattice(generated_target),
        conditioning=None,
    )

    assert isinstance(completed, CodecCompleteSpeechTokenLattice)
    assert completed.lattice is codec_target
