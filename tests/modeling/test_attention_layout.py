import torch

from speech_dllm.modeling.attention_layout import PrefixBidirectionalAttention


def test_shifted_first_prediction_query_sees_entire_target() -> None:
    layout = PrefixBidirectionalAttention(preserve_autoregressive_label_shift=True)

    visible = layout.visibility(torch.tensor([3]), torch.tensor([4]))[0, 0]

    assert visible[1].tolist() == [True, True, False, False, False, False, False]
    assert visible[2].tolist() == [True] * 7
    assert visible[5].tolist() == [True] * 7


def test_padding_queries_and_keys_are_blocked() -> None:
    layout = PrefixBidirectionalAttention()

    visible = layout.visibility(
        torch.tensor([2, 3]),
        torch.tensor([2, 3]),
        maximum_sequence_length=7,
    )

    assert not visible[0, 0, 4:].any()
    assert not visible[0, 0, :, 4:].any()
