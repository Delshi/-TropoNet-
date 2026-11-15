"""SRigL allocation and rewiring policy used by the packed adapter.

Adapted from calgaryml/condensed-sparsity, commit
3052bb8bd708918576df4e6e66f273e37c960b24, Copyright 2023 Mike Lasby.
MIT license: see licenses/SRigL-MIT.txt and THIRD_PARTY_NOTICES.txt.
The per-neuron survivor cap ranks weight magnitudes, correcting the
upstream boolean-sort implementation. The packed adapter materializes
dense selection arrays only at topology events.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


def erk_sparsities(
    shapes: list[tuple[int, ...]],
    density: float,
    dense_indices: set[int] | None = None,
    power: float = 1.0,
) -> list[float]:
    """Author ERK allocation including its per-layer integer rounding."""
    if not 0 < density <= 1:
        raise ValueError("density must be in (0, 1]")
    dense = set(dense_indices or ())
    if density == 1:
        return [0.0] * len(shapes)
    while True:
        rhs, divisor = 0, 0.0
        raw = {}
        for i, shape in enumerate(shapes):
            n = math.prod(shape)
            n_zero = int(n * (1 - density))
            if i in dense:
                rhs -= n_zero
            else:
                rhs += n - n_zero
                raw[i] = (sum(shape) / n) ** power
                divisor += raw[i] * n
        if not raw or rhs <= 0:
            raise ValueError("Dense exceptions exceed the requested ERK budget")
        epsilon = rhs / divisor
        maximum = max(raw.values())
        if maximum * epsilon <= 1:
            return [
                0.0 if i in dense else 1 - epsilon * raw[i] for i in range(len(shapes))
            ]
        dense.add(next(i for i, value in raw.items() if value == maximum))


def constant_fan_mask(
    shape: tuple[int, ...], sparsity: float, generator: torch.Generator
) -> torch.Tensor:
    """Author CPU randperm per output row, dropping the first shuffled entries."""
    rows, width = shape[0], math.prod(shape[1:])
    fan_in = int(math.prod(shape) * (1 - sparsity)) // rows
    if fan_in < 1:
        raise ValueError("ERK allocation gives zero fan-in; increase density")
    mask = torch.ones((rows, width), dtype=torch.bool)
    for row in range(rows):
        mask[row, torch.randperm(width, generator=generator)[: width - fan_in]] = False
    return mask.reshape(shape)


@torch.no_grad()
def author_sparse_init(
    weight: torch.Tensor, mask: torch.Tensor, generator: torch.Generator
) -> None:
    """Author CIFAR sweep grad_flow_init: NORMAL std=2/fan_in, not sqrt(2/fan_in).

    The unusual scale is retained and recorded in SOURCE_AUDIT.md. Initialize
    on CPU with its own RNG so topology/data randomness cannot affect values.
    """
    values = torch.empty(weight.shape, dtype=weight.dtype, device="cpu")
    fan = mask.detach().cpu().flatten(1).sum(1)
    for row in range(len(values)):
        if fan[row] > 0:
            values[row].normal_(0, 2 / int(fan[row]), generator=generator)
        else:
            values[row].zero_()
    weight.copy_(values.to(weight.device))
    weight.mul_(mask)


@torch.no_grad()
def rewire_masks(
    weight: torch.Tensor,
    dense_grad: torch.Tensor,
    mask: torch.Tensor,
    sparsity: float,
    drop_fraction: float,
    gamma_sal: float,
    ablate: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Pure per-layer SRigL decision; no optimizer/model mutation.

    Saliency is the union of global top-magnitude and top-gradient entries.
    The code's capacity guard and integer thresholds are retained. The only
    intentional selection change is capping survivors by magnitude, not bool.
    """
    if not bool(torch.isfinite(weight).all()) or not bool(
        torch.isfinite(dense_grad).all()
    ):
        raise FloatingPointError("Non-finite SRigL topology scores")
    shape = weight.shape
    rows, width = shape[0], math.prod(shape[1:])
    magnitude = weight.abs().reshape(rows, width)
    growth = dense_grad.abs().reshape(rows, width)
    n_ones = int(mask.sum())
    n_prune = int(n_ones * drop_fraction)
    n_keep = min(n_ones - n_prune, int(torch.count_nonzero(magnitude)))
    n_prune = n_ones - n_keep
    budget = int(weight.numel() * (1 - sparsity))
    ablated = torch.zeros(rows, dtype=torch.bool, device=weight.device)
    threshold = 0
    if ablate and gamma_sal > 0:
        salient = torch.zeros(weight.numel(), dtype=torch.bool, device=weight.device)
        salient[magnitude.flatten().sort(descending=True).indices[:n_keep]] = True
        salient[growth.flatten().sort(descending=True).indices[:n_prune]] = True
        counts = salient.reshape(rows, width).sum(1)
        threshold = (
            int(gamma_sal)
            if gamma_sal >= 1
            else max(1, int(gamma_sal * (budget // rows)))
        )
        # Author guard guarantees enough live neurons for the layer budget.
        minimum_neurons = budget // width
        threshold = min(
            threshold, int(counts.sort(descending=True).values[minimum_neurons])
        )
        ablated = counts < threshold
    active_rows = rows - int(ablated.sum())
    fan_in = budget // active_rows
    if not 0 < fan_in <= width:
        raise ValueError("Invalid fan-in after SRigL neuron ablation")

    drop_scores = magnitude.clone()
    drop_scores[ablated] = magnitude.min() - 1
    keep = torch.zeros(weight.numel(), dtype=torch.bool, device=weight.device)
    keep[torch.topk(drop_scores.flatten(), k=n_keep, sorted=False).indices] = True
    keep = keep.reshape(rows, width)
    keep[ablated] = False
    # Paper-consistent correction: retain the highest-magnitude global
    # survivors per neuron when redistribution reduces its available fan-in.
    row_best = torch.topk(
        magnitude.masked_fill(~keep, -torch.inf), fan_in, dim=1
    ).indices
    capped = torch.zeros_like(keep).scatter_(1, row_best, True)
    keep &= capped
    need = fan_in - keep.sum(1)
    need[ablated] = 0
    grown = torch.zeros_like(keep)
    grow_scores = growth.masked_fill(keep, -torch.inf)
    # Group equal deficits to avoid a host/GPU sync per output channel.
    for count in need.unique().tolist():
        if count == 0:
            continue
        row_idx = (need == count).nonzero(as_tuple=True)[0]
        indices = torch.topk(grow_scores[row_idx], int(count), dim=1).indices
        grown[row_idx[:, None], indices] = True
    new_mask = (keep | grown).reshape(shape)
    old_rows = mask.flatten(1).any(1)
    new_rows = new_mask.flatten(1).any(1)
    return new_mask, {
        "connections_before": n_ones,
        "connections_after": int(new_mask.sum()),
        "removed": int((mask & ~new_mask).sum()),
        "added": int((~mask & new_mask).sum()),
        "active_neurons_before": int(old_rows.sum()),
        "active_neurons_after": int(new_rows.sum()),
        "neurons_removed": int((old_rows & ~new_rows).sum()),
        "neurons_reactivated": int((~old_rows & new_rows).sum()),
        "fan_in": fan_in,
        "saliency_threshold": threshold,
        "allocated_budget": budget,
        "rounding_unused": budget - int(new_mask.sum()),
    }
