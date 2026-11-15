"""Streaming, read-only statistics for a calibrated reciprocal tree.

These estimates use the *original* scales and selected directed tree edges.
They do not change the tree, its compensations, or the training algorithm.
No PyTorch import occurs until an accumulator is constructed.
"""
from __future__ import annotations

import math


SCHEMA = "fixed_panel_gate_drift_v1"


def _mean_abs(values):
    values = [value for value in values if value is not None]
    return sum(abs(value) for value in values) / len(values) if values else None


def _max_abs(values):
    values = [value for value in values if value is not None]
    return max(map(abs, values)) if values else None


class GateDriftAccumulator:
    """Accumulate statistics from nonnegative gate inputs ``hidden[N,C,H,W]``.

    ``order`` and ``parents`` use the frozen CompactReciprocalTree convention.
    Directed edges are emitted in cell / edge / direction order: parent to
    child, then child to parent. The source is the channel whose squared
    activity weights the neighboring channel's saturation:

        x_i = h_i / u_i(0),  s(x) = x / (1+x),
        c_ij(t) = sum(x_i**2 * s(x_j)) / sum(x_i**2).

    A direction with zero source energy is unidentified and is reported as
    ``None``, rather than assigned an artificial compensation of zero. All
    sums are float64, and only O(channels + edges) state is retained on CPU.
    ``finish(baseline=...)`` additionally compares against a previous result
    from the same fixed panel and calibration. The caller must check image
    identities and transformations; position counts alone do not prove that
    panels match.
    """

    def __init__(self, units, order, parents, compensation):
        import torch

        self._torch = torch
        self._units = torch.as_tensor(units).detach().to(device="cpu", dtype=torch.float64).clone()
        if self._units.ndim != 1 or self._units.numel() == 0 or self._units.numel() % 4:
            raise ValueError("Scales must be a nonempty vector of complete channel quartets")
        if not torch.isfinite(self._units).all() or not (self._units > 0).all():
            raise ValueError("Original scales must be finite and strictly positive")
        self.channels = self._units.numel()
        cells = self.channels // 4
        order = self._integer_tensor(order, (cells, 4), "order")
        parents = self._integer_tensor(parents, (cells, 3), "parents")
        if not torch.equal(order.sort(dim=1).values, torch.arange(4).expand(cells, 4)):
            raise ValueError("Every order row must be a permutation of the quartet")
        if (parents < 0).any() or (parents > torch.arange(3)).any():
            raise ValueError("Parents must precede their children in rooted order")
        frozen = torch.as_tensor(compensation).detach().to(device="cpu", dtype=torch.float64).clone()
        if frozen.shape != (cells, 3, 2) or not torch.isfinite(frozen).all():
            raise ValueError("Compensation must have finite shape [cells,3,2]")
        if (frozen < 0).any() or (frozen > 1).any():
            raise ValueError("Calibrated saturation compensations must lie in [0,1]")
        edges = []
        for cell in range(cells):
            for edge in range(3):
                source = 4 * cell + int(order[cell, parents[cell, edge]])
                target = 4 * cell + int(order[cell, edge + 1])
                edges.extend(((source, target), (target, source)))
        self._edges = torch.tensor(edges, dtype=torch.long)
        self._frozen = frozen.flatten()
        self._raw_square_sum = torch.zeros(self.channels, dtype=torch.float64)
        self._normalized_square_sum = torch.zeros(self.channels, dtype=torch.float64)
        self._numerator = torch.zeros(len(edges), dtype=torch.float64)
        self.positions = 0
        self.examples = 0
        self.batches = 0

    def _integer_tensor(self, value, shape, name):
        torch = self._torch
        value = torch.as_tensor(value).detach().cpu()
        if value.shape != shape or value.dtype == torch.bool or not torch.isfinite(value).all():
            raise ValueError(name + " has invalid shape or entries")
        converted = value.to(dtype=torch.long)
        if not torch.equal(value, converted):
            raise ValueError(name + " entries must be integers")
        return converted.clone()

    def update(self, hidden):
        """Add one forward's input without storing activations or gradients."""
        torch = self._torch
        with torch.no_grad():
            h = torch.as_tensor(hidden).detach()
            if h.ndim != 4 or h.shape[1] != self.channels or any(size < 1 for size in h.shape):
                raise ValueError("Expected a nonempty [N,C,H,W] gate-input tensor")
            h = h.to(dtype=torch.float64)
            if not torch.isfinite(h).all() or (h < 0).any():
                raise ValueError("Gate-input activities must be finite and nonnegative")
            units = self._units.to(device=h.device)
            x = h / units[None, :, None, None]
            if not torch.isfinite(x).all():
                raise ValueError("Normalization overflow in diagnostic input")
            raw = h.square().sum((0, 2, 3)).cpu()
            den = x.square().sum((0, 2, 3)).cpu()
            numerator = torch.empty_like(self._numerator)
            # Bounded edge chunks avoid an expanded all-pairs activation tensor.
            for start in range(0, len(self._edges), 64):
                pairs = self._edges[start:start + 64].to(device=h.device)
                source = x.index_select(1, pairs[:, 0])
                target = x.index_select(1, pairs[:, 1])
                numerator[start:start + len(pairs)] = (
                    source.square() * (target / (1 + target))
                ).sum((0, 2, 3)).cpu()
            if not all(torch.isfinite(item).all() for item in (raw, den, numerator)):
                raise ValueError("Overflow in diagnostic sufficient statistics")
            new_raw = self._raw_square_sum + raw
            new_den = self._normalized_square_sum + den
            new_num = self._numerator + numerator
            if not all(torch.isfinite(item).all() for item in (new_raw, new_den, new_num)):
                raise ValueError("Overflow in accumulated diagnostic statistics")
            self._raw_square_sum, self._normalized_square_sum, self._numerator = new_raw, new_den, new_num
            self.positions += h.shape[0] * h.shape[2] * h.shape[3]
            self.examples += h.shape[0]
            self.batches += 1

    def finish(self, baseline=None):
        """Return finite JSON-ready arrays and unweighted channel/edge summaries.

        ``normalized_rms_shift`` equals ``(RMS_t-RMS_0)/u_0``. In particular,
        a dormant channel with the calibration fallback ``u_0=1`` has zero
        drift if it stays dormant. Compensation shifts compare only directions
        with positive source energy at both observations.
        """
        if not self.positions:
            raise ValueError("At least one batch is required")
        rms = (self._raw_square_sum / self.positions).sqrt().tolist()
        edges = self._edges.tolist()
        units = self._units.tolist()
        frozen = self._frozen.tolist()
        source_den = self._normalized_square_sum[self._edges[:, 0]].tolist()
        valid = [value > 0 for value in source_den]
        shadow = [numerator / denominator if ok else None for numerator, denominator, ok
                  in zip(self._numerator.tolist(), source_den, valid)]
        residual = [value - original if ok else None for value, original, ok
                    in zip(shadow, frozen, valid)]
        rms_shift = [None] * self.channels
        temporal = [None] * len(edges)
        jointly_valid = became_valid = became_invalid = None
        if baseline is not None:
            expected = {"schema": SCHEMA, "fixed_units": units, "directed_edges": edges,
                        "frozen_compensation": frozen, "positions": self.positions, "examples": self.examples}
            for key, value in expected.items():
                if baseline.get(key) != value:
                    raise ValueError("Baseline has incompatible " + key)
            base_rms = baseline.get("channel_rms", [])
            base_shadow = baseline.get("shadow_compensation", [])
            base_valid = baseline.get("valid_directions", [])
            if len(base_rms) != self.channels or len(base_shadow) != len(edges) or len(base_valid) != len(edges):
                raise ValueError("Baseline arrays have incompatible lengths")
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in base_rms):
                raise ValueError("Baseline RMS values must be finite and nonnegative")
            for value, ok in zip(base_shadow, base_valid):
                if not isinstance(ok, bool) or (ok and (not isinstance(value, (int, float))
                        or not math.isfinite(value) or not 0 <= value <= 1)) or (not ok and value is not None):
                    raise ValueError("Baseline compensation validity is inconsistent")
            rms_shift = [(current - previous) / unit for current, previous, unit in zip(rms, base_rms, units)]
            if not all(math.isfinite(value) for value in rms_shift):
                raise ValueError("Nonfinite normalized RMS drift")
            temporal = [current - previous if ok and before_ok else None
                        for current, previous, ok, before_ok in zip(shadow, base_shadow, valid, base_valid)]
            jointly_valid = sum(now and before for now, before in zip(valid, base_valid))
            became_valid = sum(now and not before for now, before in zip(valid, base_valid))
            became_invalid = sum(not now and before for now, before in zip(valid, base_valid))
        summary = {
            "rms_shift_rms": math.hypot(*rms_shift) / math.sqrt(self.channels)
                             if baseline is not None else None,
            "rms_shift_max_abs": _max_abs(rms_shift),
            "compensation_residual_mae": _mean_abs(residual),
            "compensation_residual_max_abs": _max_abs(residual),
            "temporal_compensation_shift_mae": _mean_abs(temporal),
            "temporal_compensation_shift_max_abs": _max_abs(temporal),
            "valid_directions": sum(valid), "invalid_directions": len(valid) - sum(valid),
            "jointly_valid_directions": jointly_valid, "became_valid_directions": became_valid,
            "became_invalid_directions": became_invalid,
            "dormant_channels": sum(value == 0 for value in rms),
        }
        return {"schema": SCHEMA, "batches": self.batches, "examples": self.examples,
                "positions": self.positions, "fixed_units": units, "channel_rms": rms,
                "directed_edges": edges, "frozen_compensation": frozen,
                "shadow_compensation": shadow, "valid_directions": valid,
                "compensation_residual": residual, "normalized_rms_shift": rms_shift,
                "temporal_compensation_shift": temporal, "summary": summary}
