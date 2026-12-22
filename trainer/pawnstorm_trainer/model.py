"""Pawnstorm NNUE training model.

Float mirror of the integer inference described in ``docs/NNUE_SPEC.md``:

* a HalfKA2 feature transformer shared by both perspectives
  (``45056 -> 256``),
* a value head ``512 -> 32 -> 1`` in centipawns,
* a policy head ``512 -> 64 -> 4096`` with ``index = from * 64 + to``.

The two perspectives are concatenated in side-to-move order, so the first
256 activations belong to the side to move and the second 256 to the
opponent.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .spec import FEATURES, FT_OUT, POLICY_HIDDEN, POLICY_OUT, VALUE_HIDDEN

__all__ = [
    "HALF",
    "PawnstormNet",
    "count_params",
    "masked_policy_logits",
    "split_counts",
]

#: Feature slots per perspective (32 columns of the ``[B, 64]`` input).
HALF = 32
#: Clipped-ReLU limit of the float mirror. Activations are trained in
#: [0, 1]; at export the feature transformer is scaled so 1.0 maps to the
#: integer inference maximum 255 (see docs/NNUE_SPEC.md).
ACT_MAX = 1.0
#: Fill value for illegal policy moves.
MASKED_LOGIT = -1e9


def split_counts(counts, batch_size: int | None = None):
    """Normalize ``counts`` to per-half valid feature counts ``(c0, c1)``.

    Accepted forms:

    * ``[B, 2]`` - explicit ``(c0, c1)`` per row (``c0 + c1`` features total),
    * ``[B]`` (or a scalar) - total valid features per row, split evenly
      (in real positions both perspectives always have the same number of
      features, so the split is exact),
    * ``[2]`` for a single position (``batch_size == 1`` or unknown) -
      treated as an explicit ``(c0, c1)`` pair.

    Returns two ``LongTensor``s ``(c0, c1)``.
    """
    tensor = torch.as_tensor(counts)
    single_pair = (
        tensor.dim() == 1
        and tensor.numel() == 2
        and (batch_size is None or batch_size == 1)
    )
    if (tensor.dim() >= 2 and tensor.shape[-1] == 2) or single_pair:
        if single_pair:
            tensor = tensor.unsqueeze(0)
        return tensor[..., 0].long(), tensor[..., 1].long()
    total = tensor.reshape(-1).long()
    return (total + 1) // 2, total // 2


class PawnstormNet(nn.Module):
    """Float NNUE used for training; exported to the integer ``.psw`` format."""

    def __init__(self) -> None:
        super().__init__()
        self.ft = nn.Embedding(FEATURES, FT_OUT)
        self.ft_bias = nn.Parameter(torch.zeros(FT_OUT))

        self.value_h1 = nn.Linear(2 * FT_OUT, VALUE_HIDDEN)
        self.value_h2 = nn.Linear(VALUE_HIDDEN, 1)

        self.policy_h1 = nn.Linear(2 * FT_OUT, POLICY_HIDDEN)
        self.policy_h2 = nn.Linear(POLICY_HIDDEN, POLICY_OUT)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize per the spec: FT ``N(0, 0.02)``, hidden Kaiming, value out 0."""
        nn.init.normal_(self.ft.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.ft_bias)

        for hidden in (self.value_h1, self.policy_h1):
            nn.init.kaiming_uniform_(hidden.weight, a=math.sqrt(5))
            bound = 1.0 / math.sqrt(hidden.in_features)
            nn.init.uniform_(hidden.bias, -bound, bound)

        nn.init.kaiming_uniform_(self.policy_h2.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(self.policy_h2.in_features)
        nn.init.uniform_(self.policy_h2.bias, -bound, bound)

        # The final value layer starts at zero (spec section 6).
        nn.init.zeros_(self.value_h2.weight)
        nn.init.zeros_(self.value_h2.bias)

    # ------------------------------------------------------------------
    # Feature transformer
    # ------------------------------------------------------------------
    def ft_activations(self, features: torch.Tensor, counts) -> torch.Tensor:
        """Return the clamped FT activations ``[B, 512]`` for ``features``.

        ``features`` is ``[B, 64]``: 32 feature indices for the side to move
        followed by 32 for the opponent, zero-padded. ``counts`` is described
        in :func:`split_counts`.

        The per-perspective sums are computed with ``index_add`` on the used
        embedding rows only, so the backward pass touches exactly those rows
        (no dense ``[B, 45056]`` one-hot is ever built).
        """
        features = torch.as_tensor(features, dtype=torch.long)
        if features.dim() != 2 or features.shape[1] != 2 * HALF:
            raise ValueError(
                f"features must be [B, {2 * HALF}], got {tuple(features.shape)}"
            )
        batch = features.shape[0]
        device = features.device

        c0, c1 = split_counts(counts, batch)
        c0 = c0.to(device).reshape(-1)
        c1 = c1.to(device).reshape(-1)
        if c0.numel() == 1:
            c0 = c0.expand(batch)
        if c1.numel() == 1:
            c1 = c1.expand(batch)
        if c0.numel() != batch or c1.numel() != batch:
            raise ValueError(
                f"counts must have one entry per row ({batch}), "
                f"got {c0.numel()} / {c1.numel()}"
            )
        limits = torch.stack([c0, c1], dim=1)  # [B, 2]
        if int(limits.min()) < 0:
            raise ValueError("counts must be non-negative")
        if int(limits.max()) > HALF:
            raise ValueError(f"counts must not exceed {HALF} per half")

        # Segment 2*r is row r's side-to-move half, 2*r+1 its opponent half:
        # the same order as the [B, 2, 32] view of ``features``, so the sums
        # reshape straight to [B, 512] = [stm | opp] afterwards.
        limits = limits.reshape(-1)  # [2B]
        within = torch.arange(HALF, device=device)
        valid = within.unsqueeze(0) < limits.unsqueeze(1)  # [2B, 32]
        selected = features.reshape(2 * batch, HALF)[valid]  # [N]
        segments = torch.arange(2 * batch, device=device).unsqueeze(1).expand_as(valid)[valid]

        embedded = self.ft(selected)  # [N, FT_OUT]
        sums = torch.zeros(
            2 * batch, FT_OUT, dtype=embedded.dtype, device=embedded.device
        )
        sums.index_add_(0, segments, embedded)
        sums.add_(self.ft_bias).clamp_(0.0, ACT_MAX)
        return sums.view(batch, 2 * FT_OUT)

    # ------------------------------------------------------------------
    # Heads
    # ------------------------------------------------------------------
    def forward(self, features: torch.Tensor, counts):
        """Return ``(value [B] in centipawns, policy_logits [B, 4096])``."""
        act = self.ft_activations(features, counts)
        value = self.value_h2(torch.relu(self.value_h1(act))).squeeze(-1)
        policy = self.policy_h2(torch.relu(self.policy_h1(act)))
        return value, policy


def masked_policy_logits(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    fill_value: float | None = None,
) -> torch.Tensor:
    """Set logits of illegal moves to a very negative value.

    ``legal_mask`` may be ``[4096]`` (shared by the batch) or ``[B, 4096]``;
    it is broadcast against ``logits``. ``True`` marks a legal move.
    """
    mask = legal_mask.to(dtype=torch.bool, device=logits.device)
    if fill_value is None:
        fill_value = MASKED_LOGIT
    return logits.masked_fill(~mask, fill_value)


def count_params(model: nn.Module) -> int:
    """Total number of scalar parameters in ``model``."""
    return int(sum(p.numel() for p in model.parameters()))
