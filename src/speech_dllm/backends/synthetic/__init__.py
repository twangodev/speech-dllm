"""Backend-independent reference implementation for fast end-to-end checks."""

from speech_dllm.backends.synthetic.denoiser import (
    SyntheticDenoiserArchitecture,
    SyntheticTokenDenoiser,
)
from speech_dllm.backends.synthetic.grammar import (
    SyntheticGrammarConditioning,
    SyntheticGrammarDataset,
)
from speech_dllm.backends.synthetic.runner import SyntheticRunResult, run_synthetic_experiment
from speech_dllm.backends.synthetic.settings import (
    SyntheticDataSettings,
    SyntheticExperimentSettings,
    SyntheticModelSettings,
    SyntheticTokenSettings,
)

__all__ = [
    "SyntheticDataSettings",
    "SyntheticDenoiserArchitecture",
    "SyntheticExperimentSettings",
    "SyntheticGrammarConditioning",
    "SyntheticGrammarDataset",
    "SyntheticModelSettings",
    "SyntheticRunResult",
    "SyntheticTokenDenoiser",
    "SyntheticTokenSettings",
    "run_synthetic_experiment",
]
