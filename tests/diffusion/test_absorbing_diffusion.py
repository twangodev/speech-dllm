from fractions import Fraction

import pytest
import torch

from speech_dllm.diffusion import (
    AbsorbingMaskCorruption,
    BoundedSpanEnrichedMasking,
    ContiguousSpanMasking,
    InverseNoiseLevelWeighting,
    MaskedCleanTokenCrossEntropy,
    MaskedTokenReduction,
    MixedIndependentBoundedSpanMasking,
    MixedIndependentContiguousSpanMasking,
    PredictedRunContrastiveMaskedCleanTokenCrossEntropy,
    SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy,
    SemanticTransitionLossWeighting,
    SemanticTransitionWeightedMaskedCleanTokenCrossEntropy,
    StratifiedUniformNoiseLevelDistribution,
    UniformNoiseLevelDistribution,
    select_wrong_predicted_token_runs,
)
from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    CleanTokenDistribution,
    CodebookRole,
    CodebookSpec,
    DenoisingProblem,
    SpeechTokenLayout,
    TokenPositionMask,
)


def make_problem() -> DenoisingProblem[str]:
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 4, mask_token_id=9),),
        frame_rate_hz=Fraction(25, 1),
    )
    clean = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[0], [1], [2]], [[1], [2], [3]]]),
        valid_positions=torch.ones(2, 3, dtype=torch.bool),
        layout=layout,
    )
    corruptible = TokenPositionMask(
        torch.tensor(
            [
                [[False], [True], [True]],
                [[False], [True], [True]],
            ]
        )
    )
    fixed = TokenPositionMask(clean.valid_token_positions.values & ~corruptible.values)
    return DenoisingProblem(clean, "text", corruptible, fixed)


def test_uniform_noise_distribution_respects_bounds_and_seed() -> None:
    distribution = UniformNoiseLevelDistribution(minimum=0.2, maximum=0.7)
    first = distribution.sample(32, device="cpu", generator=torch.Generator().manual_seed(3))
    second = distribution.sample(32, device="cpu", generator=torch.Generator().manual_seed(3))

    assert torch.equal(first, second)
    assert bool(torch.all((first >= 0.2) & (first < 0.7)))


def test_stratified_uniform_distribution_covers_each_interval_once() -> None:
    distribution = StratifiedUniformNoiseLevelDistribution(minimum=0.2, maximum=0.7)
    first = distribution.sample(8, device="cpu", generator=torch.Generator().manual_seed(3))
    second = distribution.sample(8, device="cpu", generator=torch.Generator().manual_seed(3))
    unit_samples = (first - 0.2) / (0.7 - 0.2)
    occupied_strata = torch.floor(unit_samples * 8).to(dtype=torch.int64)

    assert torch.equal(first, second)
    assert torch.equal(occupied_strata.sort().values, torch.arange(8))
    assert bool(torch.all((first >= 0.2) & (first < 0.7)))


def test_absorbing_corruption_preserves_fixed_positions() -> None:
    problem = make_problem()
    state = AbsorbingMaskCorruption().corrupt(
        problem,
        torch.ones(2),
        generator=torch.Generator().manual_seed(1),
    )

    assert torch.equal(state.noisy_tokens.tokens[:, 0], problem.clean_tokens.tokens[:, 0])
    assert torch.all(state.noisy_tokens.unknown_positions[:, 1:])
    assert torch.all(state.noisy_tokens.tokens[:, 1:] == 9)
    assert state.corruption_group_names == ("independent_token",)
    assert state.corruption_group_indices is not None
    assert state.corruption_group_indices.tolist() == [0, 0]


def test_absorbing_corruption_does_not_force_a_mask_after_bernoulli_sampling() -> None:
    problem = make_problem()
    state = AbsorbingMaskCorruption().corrupt(
        problem,
        torch.full((2,), 1.0e-9),
        generator=torch.Generator().manual_seed(5),
    )

    assert state.noisy_tokens.unknown_position_mask.count().tolist() == [0, 0]


def test_contiguous_span_masking_selects_one_exact_frame_interval() -> None:
    corruptible = TokenPositionMask(torch.ones(2, 8, 2, dtype=torch.bool))

    selected = ContiguousSpanMasking().select(
        corruptible,
        torch.tensor([0.5, 0.25]),
        generator=torch.Generator().manual_seed(11),
    )

    assert selected.positions.count().tolist() == [8, 4]
    assert torch.equal(selected.positions.values[..., 0], selected.positions.values[..., 1])
    for example, expected_frame_count in zip(
        selected.positions.values[..., 0], (4, 2), strict=True
    ):
        selected_indices = example.nonzero().flatten()
        assert selected_indices.numel() == expected_frame_count
        assert torch.equal(
            selected_indices,
            torch.arange(int(selected_indices[0]), int(selected_indices[-1]) + 1),
        )


def test_contiguous_span_masking_never_selects_ineligible_tokens() -> None:
    corruptible = TokenPositionMask(
        torch.tensor(
            [
                [
                    [False, False],
                    [True, False],
                    [True, True],
                    [True, True],
                    [True, False],
                    [False, False],
                ]
            ]
        )
    )

    selected = ContiguousSpanMasking().select(
        corruptible,
        torch.ones(1),
        generator=torch.Generator().manual_seed(3),
    )

    assert torch.equal(selected.positions.values, corruptible.values)


def test_mixed_masking_can_apply_span_geometry_to_every_example() -> None:
    corruptible = TokenPositionMask(torch.ones(8, 10, 1, dtype=torch.bool))

    selected = MixedIndependentContiguousSpanMasking(span_probability=1).select(
        corruptible,
        torch.full((8,), 0.4),
        generator=torch.Generator().manual_seed(5),
    )

    assert selected.positions.count().tolist() == [4] * 8
    assert selected.group_names == ("independent_token", "contiguous_span")
    assert selected.group_indices.tolist() == [1] * 8
    for example in selected.positions.values[..., 0]:
        transitions = example[1:].to(torch.int8) - example[:-1].to(torch.int8)
        assert int((transitions == 1).sum()) <= 1
        assert int((transitions == -1).sum()) <= 1


@pytest.mark.parametrize("span_probability", (0.0, -0.1, 1.1))
def test_mixed_masking_rejects_invalid_span_probability(span_probability: float) -> None:
    with pytest.raises(ValueError, match="span_probability"):
        MixedIndependentContiguousSpanMasking(span_probability)


def test_bounded_span_enrichment_preserves_expected_mask_rate() -> None:
    batch_size = 4096
    selected = BoundedSpanEnrichedMasking(maximum_span_frames=16).select(
        TokenPositionMask(torch.ones(batch_size, 100, 1, dtype=torch.bool)),
        torch.full((batch_size,), 0.5),
        generator=torch.Generator().manual_seed(17),
    )

    mean_selected_frames = selected.positions.count().to(torch.float32).mean()
    assert mean_selected_frames.item() == pytest.approx(50, abs=0.25)
    assert selected.group_names == ("bounded_span_enriched",)
    for example in selected.positions.values[:32, ..., 0]:
        rolling_counts = example.to(torch.int64).unfold(0, 16, 1).sum(dim=-1)
        assert int(rolling_counts.max()) == 16


def test_mixed_bounded_span_masking_reports_per_example_geometry() -> None:
    selected = MixedIndependentBoundedSpanMasking(
        span_probability=1,
        maximum_span_frames=8,
    ).select(
        TokenPositionMask(torch.ones(4, 40, 1, dtype=torch.bool)),
        torch.full((4,), 0.5),
        generator=torch.Generator().manual_seed(23),
    )

    assert selected.group_names == ("independent_token", "bounded_span_enriched")
    assert selected.group_indices.tolist() == [1] * 4
    assert selected.positions.count().to(torch.float32).mean().item() == pytest.approx(
        20,
        abs=4,
    )


@pytest.mark.parametrize("maximum_span_frames", (0, -1))
def test_bounded_span_enrichment_requires_positive_maximum(
    maximum_span_frames: int,
) -> None:
    with pytest.raises(ValueError, match="maximum_span_frames"):
        BoundedSpanEnrichedMasking(maximum_span_frames)


def test_inverse_noise_weighting_is_clamped_at_zero() -> None:
    weights = InverseNoiseLevelWeighting(minimum_noise_level=0.1).weights(
        torch.tensor([0.0, 0.5, 1.0])
    )
    assert torch.allclose(weights, torch.tensor([10.0, 2.0, 1.0]))


def test_masked_x0_loss_ignores_fixed_positions() -> None:
    problem = make_problem()
    logits = torch.full((2, 3, 4), -10.0)
    logits.scatter_(-1, problem.clean_tokens.tokens, 10.0)
    logits[:, 0] = -10.0
    logits[:, 0, 3] = 10.0  # Deliberately wrong at fixed positions.
    prediction = CleanTokenDistribution((logits,), problem.clean_tokens.layout)
    objective = MaskedCleanTokenCrossEntropy(
        weighting=InverseNoiseLevelWeighting(),
        reduction=MaskedTokenReduction.MEAN_OVER_SELECTED_TOKENS,
    )

    loss = objective.compute_loss(
        prediction,
        problem.clean_tokens,
        problem.corruptible_positions,
        torch.ones(2),
    )

    assert loss.selected_token_count == 4
    assert loss.loss.item() < 1.0e-6
    assert loss.mean_loss_per_target_token.item() < 1.0e-6


def test_masked_x0_loss_returns_a_differentiable_zero_for_an_empty_selection() -> None:
    problem = make_problem()
    logits = torch.zeros(2, 3, 4, requires_grad=True)
    prediction = CleanTokenDistribution(
        (logits,),
        problem.clean_tokens.layout,
    )
    loss = MaskedCleanTokenCrossEntropy().compute_loss(
        prediction,
        problem.clean_tokens,
        TokenPositionMask(torch.zeros_like(problem.corruptible_positions.values)),
        torch.ones(2),
    )

    assert loss.selected_token_count == 0
    assert loss.loss.item() == 0
    assert loss.mean_loss_per_target_token.item() == 0
    loss.loss.backward()
    assert logits.grad is not None and not logits.grad.any()


def test_masked_x0_loss_does_not_interpret_padding_as_a_class_id() -> None:
    problem = make_problem()
    padded_target = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[0], [1], [-999]], [[1], [2], [-999]]]),
        valid_positions=torch.tensor([[True, True, False], [True, True, False]]),
        layout=problem.clean_tokens.layout,
    )
    selected = TokenPositionMask(
        torch.tensor(
            [
                [[False], [True], [False]],
                [[False], [True], [False]],
            ]
        )
    )

    loss = MaskedCleanTokenCrossEntropy().compute_loss(
        CleanTokenDistribution((torch.zeros(2, 3, 4),), padded_target.layout),
        padded_target,
        selected,
        torch.ones(2),
    )

    assert torch.isfinite(loss.loss)
    assert torch.isfinite(loss.mean_loss_per_target_token)


def test_semantic_transition_weights_preserve_selected_loss_mass() -> None:
    problem = make_problem()
    selected = problem.clean_tokens.valid_token_positions
    weighting = SemanticTransitionLossWeighting(transition_multiplier=2)

    result = weighting.weights(
        problem.clean_tokens,
        selected,
        dtype=torch.float32,
    )

    assert result.transition_positions.count().tolist() == [2, 2]
    assert result.steady_positions.count().tolist() == [1, 1]
    selected_weight_mass = (result.multipliers * selected.values).sum(dim=1)
    assert torch.allclose(
        selected_weight_mass,
        selected.values.sum(dim=1).to(torch.float32),
    )
    assert (
        result.multipliers[result.transition_positions.values].min()
        > result.multipliers[result.steady_positions.values].max()
    )


def test_semantic_transition_objective_reports_boundary_diagnostics() -> None:
    problem = make_problem()
    prediction = CleanTokenDistribution(
        logits=(torch.zeros(2, 3, 4, requires_grad=True),),
        layout=problem.clean_tokens.layout,
    )
    objective = SemanticTransitionWeightedMaskedCleanTokenCrossEntropy(
        transition_weighting=SemanticTransitionLossWeighting(transition_multiplier=2),
    )

    loss = objective.compute_loss(
        prediction,
        problem.clean_tokens,
        problem.clean_tokens.valid_token_positions,
        torch.ones(2),
    )

    diagnostics = {diagnostic.name: diagnostic.value for diagnostic in loss.diagnostics}
    assert loss.loss.requires_grad
    assert diagnostics["semantic_transition/selected_fraction"].item() == pytest.approx(2 / 3)
    assert diagnostics["semantic_transition/mean_cross_entropy"].item() == pytest.approx(
        torch.log(torch.tensor(4)).item()
    )
    assert diagnostics["semantic_steady/mean_cross_entropy"].item() == pytest.approx(
        torch.log(torch.tensor(4)).item()
    )


def test_semantic_transition_contrastive_objective_adds_margin_without_reweighting_ce() -> None:
    problem = make_problem()
    logits = torch.zeros(2, 3, 4, requires_grad=True)
    prediction = CleanTokenDistribution((logits,), problem.clean_tokens.layout)
    base = MaskedCleanTokenCrossEntropy().compute_loss(
        prediction,
        problem.clean_tokens,
        problem.clean_tokens.valid_token_positions,
        torch.ones(2),
    )
    objective = SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy(
        auxiliary_weight=0.1,
        margin=1,
    )

    loss = objective.compute_loss(
        prediction,
        problem.clean_tokens,
        problem.clean_tokens.valid_token_positions,
        torch.ones(2),
    )

    diagnostics = {diagnostic.name: diagnostic.value for diagnostic in loss.diagnostics}
    assert loss.loss.item() == pytest.approx(base.loss.item() + 0.2)
    assert loss.mean_loss_per_target_token.item() == pytest.approx(
        base.mean_loss_per_target_token.item() + 0.2 / 3
    )
    assert diagnostics["semantic_transition/selected_fraction"].item() == pytest.approx(2 / 3)
    assert diagnostics[
        "semantic_transition_contrastive/mean_margin_violation"
    ].item() == pytest.approx(1)
    assert diagnostics["semantic_transition_contrastive/active_fraction"].item() == 1
    assert (
        diagnostics["semantic_transition_contrastive/previous_not_below_target_fraction"].item()
        == 1
    )
    assert diagnostics[
        "semantic_transition_contrastive/weighted_auxiliary_loss"
    ].item() == pytest.approx(0.2)
    loss.loss.backward()
    assert logits.grad is not None
    assert logits.grad.any()


def test_semantic_transition_contrastive_objective_is_zero_above_the_margin() -> None:
    problem = make_problem()
    logits = torch.zeros(2, 3, 4)
    logits.scatter_(-1, problem.clean_tokens.tokens, 2)
    prediction = CleanTokenDistribution((logits,), problem.clean_tokens.layout)
    base = MaskedCleanTokenCrossEntropy().compute_loss(
        prediction,
        problem.clean_tokens,
        problem.clean_tokens.valid_token_positions,
        torch.ones(2),
    )
    contrastive = SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy(
        auxiliary_weight=0.1,
        margin=1,
    ).compute_loss(
        prediction,
        problem.clean_tokens,
        problem.clean_tokens.valid_token_positions,
        torch.ones(2),
    )

    assert contrastive.loss == base.loss
    diagnostics = {diagnostic.name: diagnostic.value for diagnostic in contrastive.diagnostics}
    assert diagnostics["semantic_transition_contrastive/active_fraction"].item() == 0
    assert (
        diagnostics["semantic_transition_contrastive/previous_not_below_target_fraction"].item()
        == 0
    )


@pytest.mark.parametrize(
    ("auxiliary_weight", "margin"),
    ((0, 1), (-1, 1), (float("inf"), 1), (0.1, 0), (0.1, float("inf"))),
)
def test_semantic_transition_contrastive_objective_requires_positive_finite_parameters(
    auxiliary_weight: float,
    margin: float,
) -> None:
    with pytest.raises(ValueError, match=r"auxiliary_weight|margin"):
        SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy(
            auxiliary_weight=auxiliary_weight,
            margin=margin,
        )


def test_predicted_run_selection_mines_only_wrong_repeated_argmax_tokens() -> None:
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 4, mask_token_id=9),),
        frame_rate_hz=Fraction(25, 1),
    )
    target = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[0], [1], [2], [3], [0]]]),
        valid_positions=torch.ones(1, 5, dtype=torch.bool),
        layout=layout,
    )
    predicted_ids = torch.tensor([[2, 2, 2, 3, 3]])
    logits = torch.zeros(1, 5, 4).scatter_(-1, predicted_ids.unsqueeze(-1), 2)
    prediction = CleanTokenDistribution((logits,), layout)

    selection = select_wrong_predicted_token_runs(
        prediction,
        target,
        target.valid_token_positions,
        minimum_run_length=2,
    )

    assert selection.positions.values[..., 0].tolist() == [[False, True, False, False, True]]
    assert torch.equal(selection.negative_token_ids[..., 0], predicted_ids)


def test_predicted_run_contrastive_objective_is_sparse_and_preserves_base_ce() -> None:
    problem = make_problem()
    logits = torch.zeros(2, 3, 4, requires_grad=True)
    prediction = CleanTokenDistribution((logits,), problem.clean_tokens.layout)
    base = MaskedCleanTokenCrossEntropy().compute_loss(
        prediction,
        problem.clean_tokens,
        problem.clean_tokens.valid_token_positions,
        torch.ones(2),
    )
    objective = PredictedRunContrastiveMaskedCleanTokenCrossEntropy(
        auxiliary_weight=0.1,
        margin=1,
        minimum_run_length=2,
    )

    loss = objective.compute_loss(
        prediction,
        problem.clean_tokens,
        problem.clean_tokens.valid_token_positions,
        torch.ones(2),
    )

    diagnostics = {diagnostic.name: diagnostic.value for diagnostic in loss.diagnostics}
    assert loss.loss.item() == pytest.approx(base.loss.item() + 0.2)
    assert diagnostics["predicted_run/selected_fraction"].item() == pytest.approx(2 / 3)
    assert diagnostics["predicted_run_contrastive/mean_margin_violation"].item() == 1
    assert diagnostics["predicted_run_contrastive/active_fraction"].item() == 1
    assert diagnostics["predicted_run_contrastive/repeated_not_below_target_fraction"].item() == 1
    assert diagnostics["predicted_run_contrastive/weighted_auxiliary_loss"].item() == pytest.approx(
        0.2
    )
    loss.loss.backward()
    assert logits.grad is not None
    assert logits.grad.any()


def test_predicted_run_contrastive_objective_is_zero_without_wrong_runs() -> None:
    problem = make_problem()
    logits = torch.zeros(2, 3, 4)
    logits.scatter_(-1, problem.clean_tokens.tokens, 2)
    prediction = CleanTokenDistribution((logits,), problem.clean_tokens.layout)
    base = MaskedCleanTokenCrossEntropy().compute_loss(
        prediction,
        problem.clean_tokens,
        problem.clean_tokens.valid_token_positions,
        torch.ones(2),
    )

    contrastive = PredictedRunContrastiveMaskedCleanTokenCrossEntropy(
        auxiliary_weight=0.1,
        margin=1,
        minimum_run_length=2,
    ).compute_loss(
        prediction,
        problem.clean_tokens,
        problem.clean_tokens.valid_token_positions,
        torch.ones(2),
    )

    assert contrastive.loss == base.loss
    diagnostics = {diagnostic.name: diagnostic.value for diagnostic in contrastive.diagnostics}
    assert diagnostics["predicted_run/selected_fraction"].item() == 0
    assert diagnostics["predicted_run_contrastive/active_fraction"].item() == 0


@pytest.mark.parametrize("minimum_run_length", (True, 1, 2.5))
def test_predicted_run_contrastive_objective_requires_an_integer_run_length(
    minimum_run_length: int,
) -> None:
    with pytest.raises(ValueError, match="minimum_run_length"):
        PredictedRunContrastiveMaskedCleanTokenCrossEntropy(
            auxiliary_weight=0.1,
            margin=1,
            minimum_run_length=minimum_run_length,
        )


@pytest.mark.parametrize("transition_multiplier", (1, 0, float("inf")))
def test_semantic_transition_weighting_requires_a_finite_emphasis(
    transition_multiplier: float,
) -> None:
    with pytest.raises(ValueError, match="transition_multiplier"):
        SemanticTransitionLossWeighting(transition_multiplier)
