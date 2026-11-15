"""Named-coordinate Adam from M332, including one-shot history inheritance.

This is intentionally a separate optimizer, rather than calling stock Adam and
then editing its buffers: coordinate age, second-moment mass and transactional
finite validation are part of the specified update.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn


FIELDS = ("u", "v", "z", "age", "pending")


def aged_state(snapshot: Mapping[str, Tensor], elapsed: int,
               beta1: float = .9, beta2: float = .999) -> dict[str, Tensor]:
    """Discount one archive snapshot, without fictitious zero observations."""
    if elapsed < 0:
        raise ValueError("Dormant age cannot be negative")
    result = {key: value.detach().clone() for key, value in snapshot.items() if key in FIELDS}
    result["u"].mul_(beta1 ** elapsed)
    result["v"].mul_(beta2 ** elapsed)
    result["z"].mul_(beta2 ** elapsed)
    return result


class StructuralAdam:
    def __init__(self, model: nn.Module, lr: float = .001, betas=(.9, .999),
                 eps: float = 1e-8, v_min: float = 1e-12, rho_v: float = 1.,
                 chi_enabled: bool = True, weight_decay: float = 0.):
        if not 0 < betas[0] < 1 or not 0 < betas[1] < 1:
            raise ValueError("beta1 and beta2 must be in (0,1)")
        if lr < 0 or eps <= 0 or v_min <= 0 or not 0 <= rho_v <= 1:
            raise ValueError("Invalid Adam hyperparameters")
        if weight_decay != 0:
            raise ValueError("M332 uses weight_decay=0; implicit regularization is not supported")
        self.beta1, self.beta2 = map(float, betas)
        self.eps, self.v_min, self.rho_v = float(eps), float(v_min), float(rho_v)
        self.chi_enabled = bool(chi_enabled)
        self.parameters = dict(model.named_parameters())
        self.masks = self._masks(model)
        self.state = {name: self._empty(param) for name, param in self.parameters.items()}
        self.param_groups = [{"params": list(self.parameters.values()), "lr": float(lr)}]
        self.last_metrics: dict[str, float | int] = {}
        self.last_updates: dict[str, dict[str, float | int]] = {}
        # Optional development diagnostics reuse the already computed proposal.
        # Only O(inner channels) reductions survive a step; no weight snapshots
        # or additional Adam proposals are retained for logging.
        self.track_channel_updates = False
        self.last_channel_updates: dict[str, dict[str, Tensor]] = {}

    @staticmethod
    def _masks(model: nn.Module) -> dict[str, Tensor]:
        return {f"{name}.weight" if name else "weight": module.mask
                for name, module in model.named_modules() if hasattr(module, "mask")}

    @staticmethod
    def _empty(parameter: Tensor) -> dict[str, Tensor]:
        return {"u": torch.zeros_like(parameter), "v": torch.zeros_like(parameter),
                "z": torch.zeros_like(parameter),
                "age": torch.zeros_like(parameter, dtype=torch.int32),
                "pending": torch.zeros_like(parameter, dtype=torch.bool)}

    @property
    def lr(self) -> float:
        return float(self.param_groups[0]["lr"])

    @lr.setter
    def lr(self, value: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError("LR must be finite and nonnegative")
        self.param_groups[0]["lr"] = float(value)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.parameters.values():
            if parameter.grad is not None:
                if set_to_none:
                    parameter.grad = None
                else:
                    parameter.grad.zero_()

    def _proposal(self, name: str):
        parameter = self.parameters[name]
        if parameter.grad is None:
            return None
        if parameter.grad.is_sparse:
            raise ValueError("Sparse tensor gradients are not supported; masks use dense storage")
        old = self.state[name]
        active = self.masks.get(name)
        if active is None:
            active = torch.ones_like(parameter, dtype=torch.bool)
        g = torch.where(active, parameter.grad.detach(), 0.)
        pending = old["pending"] & active
        coefficient = torch.full_like(g, self.beta2)
        coefficient[pending] = self.beta2 * self.rho_v
        v = coefficient * old["v"] + (1 - coefficient) * g.square()
        z = coefficient * old["z"] + (1 - coefficient)
        corrected_v = v / z.clamp_min(torch.finfo(z.dtype).tiny)
        denominator = corrected_v.clamp_min(self.v_min).sqrt() + self.eps
        inherited = self.beta1 * old["u"]
        fresh = (1 - self.beta1) * g
        conflict = pending & (g * inherited < 0) & self.chi_enabled & (self.lr > 0)
        ratio = inherited.abs() / (inherited.abs() + fresh.abs()).clamp_min(torch.finfo(g.dtype).tiny)
        chi = torch.where(conflict, 1 / (1 + ratio), 1.)
        u = chi * inherited + fresh
        age = old["age"] + active.to(torch.int32)
        correction = -torch.expm1(age.to(parameter.dtype) * math.log(self.beta1))
        delta = -self.lr * u / (correction.clamp_min(torch.finfo(u.dtype).tiny) * denominator)
        values = torch.where(active, parameter.detach() + delta, 0.)
        proposed = {"u": torch.where(active, u, 0.), "v": torch.where(active, v, 0.),
                    "z": torch.where(active, z, 0.),
                    "age": torch.where(active, age, 0),
                    "pending": torch.zeros_like(old["pending"])}
        return values, proposed, conflict, (corrected_v < self.v_min) & active, active, chi

    @torch.no_grad()
    def step(self) -> dict[str, float | int]:
        """Validate every proposed tensor before writing any model/state tensor."""
        diagnostics, flags, names = [], [], []
        channel_updates = {}
        for name, parameter in self.parameters.items():
            if parameter.grad is None:
                continue
            old = self.state[name]
            active = self.masks.get(name)
            age = old["age"] if active is None else old["age"][active]
            overflow = (age >= torch.iinfo(torch.int32).max).any()
            invalid = ((old["age"] < 0).any() | (old["v"] < 0).any()
                       | ((old["z"] < 0) | (old["z"] > 1 + 1e-6)).any())
            proposed = self._proposal(name)
            values, state, conflict, floored, active, chi = proposed
            finite = torch.isfinite(values).all()
            for key in ("u", "v", "z"):
                finite &= torch.isfinite(state[key]).all()
            flags.append(torch.stack((overflow, invalid, ~finite)))
            names.append(name)
            diagnostics.append(torch.stack((active.sum().double(),
                (old["pending"] & active).sum().double(), conflict.sum().double(),
                floored.sum().double(), chi.min().double(),
                (values - parameter).double().square().sum(),
                parameter.double().square().sum(), parameter.new_tensor(parameter.numel(), dtype=torch.float64))))
            if self.track_channel_updates and parameter.ndim == 4:
                if name.endswith('.conv1.weight'):
                    reduction = (1, 2, 3)
                elif name.endswith('.conv2.weight'):
                    reduction = (0, 2, 3)
                else:
                    reduction = None
                if reduction is not None:
                    # values already includes masking and finite-precision
                    # addition, so this is the actual weight change, not the
                    # analytic delta or the difference between two norms.
                    channel_updates[name] = {
                        'update_l2': (values - parameter).square().sum(reduction).sqrt(),
                        'before_l2': (parameter * active).square().sum(reduction).sqrt(),
                        'gradient_l2': (parameter.grad.detach() * active).square().sum(reduction).sqrt(),
                    }
            del proposed, values, state, conflict, floored, active, chi
        # Two host synchronizations for the complete step, not per parameter.
        failures = torch.stack(flags).cpu().tolist() if flags else []
        for name, (overflow, invalid, nonfinite) in zip(names, failures):
            if overflow:
                raise OverflowError(f"Adam coordinate age overflow: {name}")
            if invalid:
                raise ValueError(f"Invalid Adam state invariants: {name}")
            if nonfinite:
                raise FloatingPointError(f"Nonfinite Adam proposal: {name}; no parameters updated")
        if diagnostics:
            rows = torch.stack(diagnostics).cpu().tolist()
            values = [sum(row[i] for row in rows) for i in range(6)]
            values[4] = min(row[4] for row in rows)
        else:
            rows = []
            values = [0, 0, 0, 0, 1., 0.]
        metrics = {"updated_coordinates": int(values[0]), "pending_coordinates": int(values[1]),
                   "chi_attenuated_coordinates": int(values[2]), "floor_coordinates": int(values[3]),
                   "chi_min": values[4], "update_l2": math.sqrt(values[5])}
        # Recompute rather than storing a second full model and Adam state.
        for name, parameter in self.parameters.items():
            proposed = self._proposal(name)
            if proposed is None:
                continue
            values, state = proposed[:2]
            parameter.copy_(values)
            for key in FIELDS:
                self.state[name][key].copy_(state[key])
            del proposed, values, state
        self.last_metrics = metrics
        self.last_channel_updates = channel_updates
        self.last_updates = {name: {"update_norm": math.sqrt(row[5]),
                                   "before_norm": math.sqrt(row[6]), "numel": int(row[7])}
                             for name, row in zip(names, rows)}
        return metrics

    @staticmethod
    def _indices(indices, target: Tensor) -> Tensor:
        indices = torch.as_tensor(indices, device=target.device)
        if indices.dtype == torch.bool:
            if indices.numel() != target.numel():
                raise ValueError("Boolean coordinate mask has wrong size")
            indices = indices.flatten().nonzero().flatten()
        return indices.to(dtype=torch.long).flatten()

    @torch.no_grad()
    def mark_pending(self, name: str, flat_indices) -> None:
        target = self.state[name]["pending"]
        target.flatten()[self._indices(flat_indices, target)] = True

    @torch.no_grad()
    def clear(self, name: str, flat_indices) -> None:
        for target in self.state[name].values():
            target.flatten()[self._indices(flat_indices, target)] = 0

    def snapshot(self, name: str, flat_indices, *, cpu: bool = True) -> dict[str, Tensor]:
        result = {}
        for key, target in self.state[name].items():
            values = target.flatten()[self._indices(flat_indices, target)].detach().clone()
            result[key] = values.cpu() if cpu else values
        return result

    @torch.no_grad()
    def restore(self, name: str, flat_indices, snapshot: Mapping[str, Tensor], *,
                elapsed: int = 0, inherit: bool = True, pending: bool = True) -> None:
        if not inherit:
            self.clear(name, flat_indices)
        else:
            values = aged_state(snapshot, elapsed, self.beta1, self.beta2)
            for key in FIELDS:
                target = self.state[name][key]
                indices = self._indices(flat_indices, target)
                target.flatten()[indices] = values[key].to(target).flatten()
        target = self.state[name]["pending"]
        target.flatten()[self._indices(flat_indices, target)] = bool(pending)

    @torch.no_grad()
    def rebind(self, model: nn.Module, mappings: Mapping[str, Tensor] | None = None,
               reset_masks: Mapping[str, Tensor] | None = None) -> None:
        """Migrate by explicit old-flat-coordinate maps after physical replacement.

        Unchanged parameter objects retain their exact state tensors. A changed
        shape requires a map; silently reshaping Adam state is forbidden.
        """
        mappings, reset_masks = mappings or {}, reset_masks or {}
        parameters, migrated = dict(model.named_parameters()), {}
        for name, parameter in parameters.items():
            old = self.state.get(name)
            mapping = mappings.get(name)
            if old is None:
                migrated[name] = self._empty(parameter)
            elif mapping is None:
                if old["u"].shape != parameter.shape:
                    raise ValueError(f"Missing optimizer migration mapping for {name}")
                migrated[name] = old
            else:
                mapping = mapping.to(parameter.device, dtype=torch.long)
                if mapping.shape != parameter.shape or bool((mapping < -1).any()) or bool((mapping >= old["u"].numel()).any()):
                    raise ValueError(f"Invalid optimizer migration mapping for {name}")
                fresh = self._empty(parameter)
                existing = mapping >= 0
                for key in FIELDS:
                    fresh[key][existing] = old[key].flatten()[mapping[existing]]
                migrated[name] = fresh
            if name in reset_masks:
                mask = reset_masks[name].to(parameter.device, dtype=torch.bool)
                if mask.shape != parameter.shape:
                    raise ValueError(f"Invalid optimizer reset mask for {name}")
                # Never mutate original buffers before the complete rebind has
                # validated, even if the parameter shape itself is unchanged.
                if migrated[name] is old:
                    migrated[name] = {k: v.clone() for k, v in old.items()}
                for target in migrated[name].values():
                    target[mask] = 0
        self.parameters, self.state = parameters, migrated
        self.masks = self._masks(model)
        self.param_groups[0]["params"] = list(parameters.values())

    def state_dict(self) -> dict:
        return {"version": 1, "lr": self.lr, "betas": (self.beta1, self.beta2),
                "eps": self.eps, "v_min": self.v_min, "rho_v": self.rho_v,
                "chi_enabled": self.chi_enabled, "state": self.state}

    @torch.no_grad()
    def load_state_dict(self, payload: Mapping) -> None:
        if payload.get("version") != 1:
            raise ValueError("Unsupported StructuralAdam checkpoint version")
        if set(payload["state"]) != set(self.parameters):
            raise ValueError("Optimizer checkpoint parameter names differ from model")
        loaded = {}
        for name, parameter in self.parameters.items():
            source = payload["state"][name]
            if set(source) != set(FIELDS):
                raise ValueError(f"Optimizer fields missing for {name}")
            target = self._empty(parameter)
            for key in FIELDS:
                if source[key].shape != parameter.shape:
                    raise ValueError(f"Optimizer checkpoint shape mismatch: {name}/{key}")
                target[key].copy_(source[key])
            loaded[name] = target
        self.beta1, self.beta2 = payload["betas"]
        self.eps, self.v_min, self.rho_v = payload["eps"], payload["v_min"], payload["rho_v"]
        self.chi_enabled = payload["chi_enabled"]
        self.lr = payload["lr"]
        self.state = loaded
