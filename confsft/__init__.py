"""ConfSFT: confidence-supervised fine-tuning of reasoning models.

Paper terms and where they live:

- reasoning rollouts: ``confsft.rollouts``
- decision points (default marker ``Wait``): ``confsft.rollouts``, ``confsft.sft``
- confidence label (geometric mean of trial-answer token probabilities): ``confsft.confidence``
- priming prefix and percentage label: ``confsft.prompts``, ``confsft.sft``
- loss only on the label tokens: ``confsft.sft``, ``confsft.train``
- iterative rounds: ``confsft.train``
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
