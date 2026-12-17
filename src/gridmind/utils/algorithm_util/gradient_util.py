from typing import Iterable, Optional

import torch


def gradient_norm(grads: Iterable[Optional[torch.Tensor]]) -> torch.Tensor:
    """Global L2 norm over a sequence of gradient tensors, skipping None entries.

    This is the norm of all gradients concatenated into a single vector, the
    same quantity used for norm-based gradient clipping.
    """
    return torch.sqrt(sum(grad.norm() ** 2 for grad in grads if grad is not None))
