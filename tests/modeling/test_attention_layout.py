import torch

from speech_dllm.modeling.attention_layout import BidirectionalAttention


def test_every_valid_query_sees_the_complete_multimodal_sequence() -> None:
    layout = BidirectionalAttention()

    visible = layout.visibility(torch.tensor([3]), torch.tensor([4]))[0, 0]

    assert torch.all(visible)


def test_padding_queries_and_keys_are_blocked() -> None:
    layout = BidirectionalAttention()

    visible = layout.visibility(
        torch.tensor([2, 3]),
        torch.tensor([2, 3]),
        maximum_sequence_length=7,
    )

    assert not visible[0, 0, 4:].any()
    assert not visible[0, 0, :, 4:].any()
