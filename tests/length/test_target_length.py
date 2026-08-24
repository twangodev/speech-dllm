import torch

from speech_dllm.length.oracle_target_length import OracleTargetLength
from speech_dllm.length.prompt_text_ratio_length import PromptTextRatioLength


def test_oracle_length_returns_an_independent_tensor() -> None:
    reference = torch.tensor([12, 24])

    estimated = OracleTargetLength().estimate(reference)

    torch.testing.assert_close(estimated, reference)
    assert estimated.data_ptr() != reference.data_ptr()


def test_prompt_ratio_scales_codec_frames_by_weighted_text() -> None:
    estimator = PromptTextRatioLength()

    estimated = estimator.estimate(torch.tensor([20]), ("four",), ("eight!!",))

    assert estimated.item() == 30
