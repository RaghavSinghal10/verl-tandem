# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Token selection strategies for tandem training.

Each strategy determines which model generates each token during rollout.
Strategies return per-sample boolean tensors at each generation step.
"""

from abc import ABC, abstractmethod

import torch

__all__ = [
    "TokenSelectionStrategy",
    "BernoulliStrategy",
    "ChunkStrategy",
    "AlternatingStrategy",
    "build_strategy",
]


class TokenSelectionStrategy(ABC):
    """Base class for tandem token selection strategies.

    All strategies produce a boolean mask of shape (batch_size,) at each
    generation step, where True means "use primary model" and False means
    "use tandem model".
    """

    @abstractmethod
    def select(self, batch_size: int, step: int, response_length: int, device: torch.device) -> torch.BoolTensor:
        """Return a boolean tensor of shape (batch_size,) for this step.

        Args:
            batch_size: Number of sequences in the batch.
            step: Current generation step (0-indexed).
            response_length: Total number of response tokens to generate.
            device: Device to create the tensor on.

        Returns:
            Boolean tensor of shape (batch_size,).
            True = use primary model, False = use tandem model.
        """

    def reset(self):
        """Reset any internal state. Called before each batch."""


class BernoulliStrategy(TokenSelectionStrategy):
    """Per-token independent coin flip.

    At each position, independently samples from Bernoulli(p_primary)
    to decide which model generates the token.

    Args:
        p_primary: Probability of selecting the primary model. Default 0.5.
    """

    def __init__(self, p_primary: float = 0.5):
        if not 0.0 <= p_primary <= 1.0:
            raise ValueError(f"p_primary must be in [0, 1], got {p_primary}")
        self.p_primary = p_primary

    def select(self, batch_size: int, step: int, response_length: int, device: torch.device) -> torch.BoolTensor:
        return torch.rand(batch_size, device=device) < self.p_primary


class ChunkStrategy(TokenSelectionStrategy):
    """Random contiguous chunks of tokens assigned to each model.

    On the first call per batch, partitions the response into chunks of
    ``chunk_size`` tokens and randomly assigns each chunk to primary or tandem.
    All subsequent calls for the same batch return the precomputed assignment.

    Args:
        chunk_size: Number of consecutive tokens per chunk. Default 8.
        p_primary: Probability of assigning a chunk to the primary model. Default 0.5.
    """

    def __init__(self, chunk_size: int = 8, p_primary: float = 0.5):
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if not 0.0 <= p_primary <= 1.0:
            raise ValueError(f"p_primary must be in [0, 1], got {p_primary}")
        self.chunk_size = chunk_size
        self.p_primary = p_primary
        self._assignments: torch.BoolTensor | None = None

    def reset(self):
        self._assignments = None

    def select(self, batch_size: int, step: int, response_length: int, device: torch.device) -> torch.BoolTensor:
        if self._assignments is None:
            num_chunks = (response_length + self.chunk_size - 1) // self.chunk_size
            # Sample chunk-level assignments: (batch_size, num_chunks)
            chunk_mask = torch.rand(batch_size, num_chunks, device=device) < self.p_primary
            # Expand to token-level: repeat each chunk assignment chunk_size times
            self._assignments = chunk_mask.repeat_interleave(self.chunk_size, dim=1)[:, :response_length]
        return self._assignments[:, step]


class AlternatingStrategy(TokenSelectionStrategy):
    """Strict alternation between primary and tandem models.

    Tokens alternate deterministically: primary, tandem, primary, tandem, ...
    (or the reverse if ``start_with_primary=False``).

    Args:
        start_with_primary: If True, the first token is from the primary model.
    """

    def __init__(self, start_with_primary: bool = True):
        self.start_with_primary = start_with_primary

    def select(self, batch_size: int, step: int, response_length: int, device: torch.device) -> torch.BoolTensor:
        use_primary = (step % 2 == 0) == self.start_with_primary
        return torch.full((batch_size,), use_primary, dtype=torch.bool, device=device)


_STRATEGY_REGISTRY: dict[str, type[TokenSelectionStrategy]] = {
    "bernoulli": BernoulliStrategy,
    "chunk": ChunkStrategy,
    "alternating": AlternatingStrategy,
}


def build_strategy(name: str, **kwargs) -> TokenSelectionStrategy:
    """Build a token selection strategy by name.

    Args:
        name: Strategy name. One of "bernoulli", "chunk", "alternating".
        **kwargs: Strategy-specific keyword arguments.

    Returns:
        An instance of the requested strategy.
    """
    if name not in _STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{name}'. Available: {list(_STRATEGY_REGISTRY.keys())}")
    return _STRATEGY_REGISTRY[name](**kwargs)
