"""CIFAR ResNet18 with physical inner-width edits and stable coordinate IDs.

Only the internal feature width of a BasicBlock changes.  Outer residual
interfaces remain fixed, so a local replacement never changes downstream shapes.
"""
from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def configure_execution(module: nn.Module, backend: str = "csr",
                        workspace_bytes: int = 32 << 20) -> None:
    """Execution policy only: masks, weights and optimizer equations stay fixed.

    Fully dense ERK exceptions retain ordinary kernels. Partially masked layers
    never fall back to dense convolution, regardless of their density.
    Derived CSR caches are not checkpoint state and rebuild after mask edits.
    """
    if backend not in ("csr", "dense_reference"):
        raise ValueError("Unknown execution backend")
    if type(workspace_bytes) is not int or workspace_bytes < 1024:
        raise ValueError("Sparse workspace must be an integer >= 1024 bytes")
    for child in module.modules():
        if isinstance(child, (nn.Conv2d, nn.Linear)) and hasattr(child, "mask"):
            child.execution_backend = backend
            child.sparse_workspace_bytes = workspace_bytes
            child._sparse_cache = None
            child._dense_mask_key = None
    # Blocks carry the policy so replacements inherit it before proposal probes.
    module.execution_backend = backend
    module.sparse_workspace_bytes = workspace_bytes
    for child in module.modules():
        if isinstance(child, BasicBlock):
            child.execution_backend = backend
            child.sparse_workspace_bytes = workspace_bytes


def _sparse_enabled(layer: nn.Module) -> bool:
    if getattr(layer, "execution_backend", "dense_reference") == "dense_reference":
        return False
    key = (id(layer.mask), layer.mask._version, layer.mask.device, tuple(layer.mask.shape))
    if getattr(layer, "_dense_mask_key", None) != key:
        layer._dense_mask_value = bool(layer.mask.all())
        layer._dense_mask_key = key
    return not layer._dense_mask_value


def _sparse_call(layer: nn.Module, x: Tensor, *, linear: bool = False) -> Tensor:
    from .sparse_ops import SparseLayoutCache, sparse_conv2d, sparse_linear
    if getattr(layer, "_sparse_cache", None) is None:
        layer._sparse_cache = SparseLayoutCache()
    callback = (layer._save_effective_grad
                if getattr(layer, "capture_effective_grad", False) else None)
    kwargs = dict(workspace_bytes=layer.sparse_workspace_bytes,
                  cache=layer._sparse_cache, candidate_gradient_callback=callback)
    if linear:
        return sparse_linear(x, layer.weight, layer.mask, layer.bias, **kwargs)
    if layer.padding_mode != "zeros":
        raise ValueError("Sparse convolution supports zero padding only")
    return sparse_conv2d(x, layer.weight, layer.mask, layer.bias,
                         layer.stride, layer.padding, layer.dilation, **kwargs)


class _Masked:
    def _init_mask(self, in_channels: int, out_channels: int) -> None:
        self.register_buffer("mask", torch.ones_like(self.weight, dtype=torch.bool))
        self.register_buffer("generation", torch.zeros_like(self.weight, dtype=torch.int32))
        self.register_buffer("protected_until", torch.zeros_like(self.weight, dtype=torch.int32))
        self.register_buffer("input_ids", torch.arange(in_channels, device=self.weight.device))
        self.register_buffer("output_ids", torch.arange(out_channels, device=self.weight.device))
        self.capture_effective_grad = False
        self.effective_grad: Tensor | None = None
        self.input_observer: Callable | None = None

    def clear_effective_grad(self) -> None:
        self.effective_grad = None

    def _save_effective_grad(self, gradient: Tensor) -> None:
        # A detached accumulation supports multiple proposal minibatches without
        # retaining their autograd graphs or erasing the first minibatch.
        if self.effective_grad is None:
            self.effective_grad = gradient.detach().clone()
        else:
            self.effective_grad.add_(gradient.detach())

    def effective_weight(self) -> Tensor:
        weight = self.weight * self.mask
        if self.capture_effective_grad and weight.requires_grad:
            weight.register_hook(self._save_effective_grad)
        return weight


class MaskedConv2d(_Masked, nn.Conv2d):
    def __init__(self, in_channels: int, out_channels: int, kernel_size=3, **kwargs):
        super().__init__(in_channels, out_channels, kernel_size, **kwargs)
        if self.groups != 1:
            raise ValueError("M332 only supports groups=1")
        self._init_mask(in_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        if self.input_observer is not None:
            self.input_observer(self, x.detach())
        if _sparse_enabled(self):
            return _sparse_call(self, x)
        return self._conv_forward(x, self.effective_weight(), self.bias)


class MaskedLinear(_Masked, nn.Linear):
    def __init__(self, in_features: int, out_features: int, **kwargs):
        super().__init__(in_features, out_features, **kwargs)
        self._init_mask(in_features, out_features)

    def forward(self, x: Tensor) -> Tensor:
        if self.input_observer is not None:
            self.input_observer(self, x.detach())
        if _sparse_enabled(self):
            return _sparse_call(self, x, linear=True)
        return F.linear(x, self.effective_weight(), self.bias)


class FixedMaskedConv2d(nn.Conv2d):
    """A fixed ERK support outside TropoNet's candidate-layer registry.

    Ordinary Adam and resource accounting discover the mask through the same
    attribute used by editable layers. No utility history, coordinate IDs or
    effective-gradient capture is allocated for these fixed stem/skip supports.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("mask", torch.ones_like(self.weight, dtype=torch.bool))

    def forward(self, x: Tensor) -> Tensor:
        if _sparse_enabled(self):
            return _sparse_call(self, x)
        return self._conv_forward(x, self.weight * self.mask, self.bias)


@torch.no_grad()
def initialize_masked(layer: _Masked, density: float, generator: torch.Generator) -> None:
    """Constant row quota, with every input channel covered before random fill."""
    if not 0 < density <= 1:
        raise ValueError("density must be in (0, 1]")
    outputs, inputs = layer.weight.shape[:2]
    offsets = layer.weight[0, 0].numel()
    fan_in = inputs * offsets
    quota = math.ceil(density * fan_in)
    if outputs * quota < inputs:
        raise ValueError("Row quota cannot cover every input channel")
    # Initialization happens on CPU with its own RNG, never disturbing the
    # future ordinary minibatch/augmentation random stream.
    mask = torch.zeros((outputs, fan_in), dtype=torch.bool)
    counts = torch.zeros(outputs, dtype=torch.long)
    rows = torch.randperm(outputs, generator=generator)
    channels = torch.randperm(inputs, generator=generator)
    kernel_order = torch.randperm(offsets, generator=generator)
    for i, channel in enumerate(channels.tolist()):
        row = int(rows[i % outputs])
        offset = int(kernel_order[i % offsets])
        mask[row, channel * offsets + offset] = True
        counts[row] += 1
    for row in range(outputs):
        needed = quota - int(counts[row])
        free = (~mask[row]).nonzero().flatten()
        mask[row, free[torch.randperm(free.numel(), generator=generator)[:needed]]] = True
    weight = torch.randn(layer.weight.shape, generator=generator) * math.sqrt(2 / quota)
    layer.mask.copy_(mask.reshape_as(layer.mask))
    layer.weight.copy_(weight.to(layer.weight) * layer.mask)
    if layer.bias is not None:
        layer.bias.zero_()


@torch.no_grad()
def initialize_legacy_v022(model: nn.Module, density: float, seed: int) -> None:
    """Reproduce v022 runtime.initial_state after identical dense construction.

    All Conv/Linear weights participate in ERK, including the stem, projection
    shortcuts and classifier. Even fully dense masks consume the author's
    per-row random permutations. Dense weights and every bias keep their
    constructor values; only sparsity-positive modules receive std=2/fan-in.
    """
    from .srigl import author_sparse_init, constant_fan_mask, erk_sparsities

    modules = [module for module in model.modules()
               if isinstance(module, (nn.Conv2d, nn.Linear))]
    sparsities = erk_sparsities([tuple(module.weight.shape) for module in modules], density)
    mask_rng = torch.Generator().manual_seed(seed + 201)
    weight_rng = torch.Generator().manual_seed(seed + 202)
    for module, sparsity in zip(modules, sparsities):
        if not hasattr(module, "mask"):
            raise ValueError("Legacy initialization requires masks on every Conv/Linear")
        mask = constant_fan_mask(tuple(module.weight.shape), sparsity, mask_rng)
        module.mask.copy_(mask.to(module.mask.device))
        if sparsity > 0:
            author_sparse_init(module.weight, module.mask, weight_rng)


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 inner_channels: int | None = None, *, fixed_shortcut_mask: bool = False,
                 device=None, dtype=None):
        super().__init__()
        inner_channels = out_channels if inner_channels is None else inner_channels
        if min(in_channels, out_channels, inner_channels) <= 0:
            raise ValueError("All channel widths must be positive")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.inner_channels, self.stride = inner_channels, stride
        self.fixed_shortcut_mask = bool(fixed_shortcut_mask)
        kwargs = dict(device=device, dtype=dtype)
        self.conv1 = MaskedConv2d(in_channels, inner_channels, 3, stride=stride,
                                  padding=1, bias=False, **kwargs)
        self.bn1 = nn.BatchNorm2d(inner_channels, **kwargs)
        self.conv2 = MaskedConv2d(inner_channels, out_channels, 3, padding=1,
                                  bias=False, **kwargs)
        self.bn2 = nn.BatchNorm2d(out_channels, **kwargs)
        shortcut_conv = FixedMaskedConv2d if self.fixed_shortcut_mask else nn.Conv2d
        self.shortcut = (nn.Identity() if stride == 1 and in_channels == out_channels else
                         nn.Sequential(shortcut_conv(in_channels, out_channels, 1,
                                                stride=stride, bias=False, **kwargs),
                                       nn.BatchNorm2d(out_channels, **kwargs)))
        self.register_buffer("channel_ids", torch.arange(inner_channels, device=device))
        self.observer: Callable | None = None
        self.gradient_observer: Callable | None = None
        self.tail_observer: Callable | None = None

    def forward(self, x: Tensor) -> Tensor:
        h = F.relu(self.bn1(self.conv1(x)), inplace=False)
        if self.observer is not None:
            self.observer(self, x.detach(), h.detach())
        if self.gradient_observer is not None and h.requires_grad:
            callback, values = self.gradient_observer, h.detach()
            h.register_hook(lambda grad: callback(self, values, grad.detach()))
        u = self.conv2(h)
        if self.tail_observer is not None and u.requires_grad:
            callback = self.tail_observer
            u.register_hook(lambda grad: callback(self, grad.detach()))
        return F.relu(self.bn2(u) + self.shortcut(x), inplace=False)


class Model(nn.Module):
    def __init__(self, widths=(64, 128, 256, 512), seed: int = 2, density: float = .1,
                 initialize_sparse: bool = True, *, inner_widths=None, num_classes=10,
                 initialization: str = "uniform_he", execution_backend: str = "csr",
                 sparse_workspace_bytes: int = 32 << 20):
        super().__init__()
        if len(widths) != 4 or any(int(w) <= 0 for w in widths):
            raise ValueError("widths must contain four positive stage widths")
        if initialization not in ("uniform_he", "legacy_v022"):
            raise ValueError("initialization must be 'uniform_he' or 'legacy_v022'")
        self.initialization = initialization
        self.widths = tuple(map(int, widths))
        self.seed, self.density, self.num_classes = int(seed), float(density), int(num_classes)
        inner_widths = list(inner_widths or [w for w in self.widths for _ in range(2)])
        if len(inner_widths) != 8:
            raise ValueError("ResNet18 requires eight internal widths")
        # Module constructors otherwise consume global CPU RNG even though all
        # parameters are initialized explicitly below.
        with torch.random.fork_rng(devices=[]):
            # This model is constructed on CPU. manual_seed would additionally
            # reset every CUDA stream, which the CPU-only fork does not restore.
            torch.default_generator.manual_seed(seed)
            fixed_masks = initialization == "legacy_v022"
            stem_conv = FixedMaskedConv2d if fixed_masks else nn.Conv2d
            self.stem = nn.Sequential(stem_conv(3, widths[0], 3, padding=1, bias=False),
                                      nn.BatchNorm2d(widths[0]), nn.ReLU())
            stages, in_channels, offset = [], widths[0], 0
            for stage, out_channels in enumerate(widths):
                blocks = []
                for index in range(2):
                    stride = 2 if stage > 0 and index == 0 else 1
                    block = BasicBlock(in_channels, out_channels, stride,
                                       int(inner_widths[2 * stage + index]),
                                       fixed_shortcut_mask=fixed_masks)
                    block.channel_ids.add_(offset)
                    block.conv1.output_ids.copy_(block.channel_ids)
                    block.conv2.input_ids.copy_(block.channel_ids)
                    offset += block.inner_channels
                    blocks.append(block)
                    in_channels = out_channels
                stages.append(nn.ModuleList(blocks))
            self.stages = nn.ModuleList(stages)
            self.linear = MaskedLinear(widths[-1], num_classes)
            self.register_buffer("next_channel_id", torch.tensor(offset, dtype=torch.long))
            if initialization == "legacy_v022":
                if initialize_sparse:
                    initialize_legacy_v022(self, density, self.seed)
            else:
                generator = torch.Generator().manual_seed(seed)
                with torch.no_grad():
                    for module in self.modules():
                        if isinstance(module, (MaskedConv2d, MaskedLinear)):
                            if initialize_sparse:
                                initialize_masked(module, density, generator)
                            else:
                                module.mask.fill_(True)
                                nn.init.kaiming_normal_(module.weight)
                                if module.bias is not None:
                                    module.bias.zero_()
                        elif isinstance(module, nn.Conv2d):
                            nn.init.kaiming_normal_(module.weight)
        configure_execution(self, execution_backend, sparse_workspace_bytes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        for stage in self.stages:
            for block in stage:
                x = block(x)
        # v022 uses avg_pool2d(kernel=4) on CIFAR's final 4x4 map. Use the
        # corresponding full spatial kernel also for small technical inputs.
        pooled = (F.avg_pool2d(x, x.shape[-2:]) if self.initialization == "legacy_v022"
                  else F.adaptive_avg_pool2d(x, 1))
        return self.linear(pooled.flatten(1))

    def masked_layers(self) -> dict[str, _Masked]:
        return {name: module for name, module in self.named_modules()
                if isinstance(module, (MaskedConv2d, MaskedLinear))}

    def blocks(self) -> dict[str, BasicBlock]:
        return {name: module for name, module in self.named_modules()
                if isinstance(module, BasicBlock)}

    def replace_block(self, name: str, block: BasicBlock) -> None:
        old = self.get_submodule(name)
        if not isinstance(old, BasicBlock) or (old.in_channels, old.out_channels, old.stride) != (
                block.in_channels, block.out_channels, block.stride):
            raise ValueError("Replacement must preserve the residual interface")
        parent_name, index = name.rsplit(".", 1)
        self.get_submodule(parent_name)[int(index)] = block

    def allocate_channel_ids(self, count: int) -> Tensor:
        if count <= 0:
            raise ValueError("count must be positive")
        start = int(self.next_channel_id)
        result = torch.arange(start, start + count, device=self.next_channel_id.device)
        self.next_channel_id.add_(count)
        return result

    def architecture(self) -> dict:
        return {"widths": list(self.widths), "inner_widths": [b.inner_channels for b in self.blocks().values()],
                "seed": self.seed, "density": self.density, "num_classes": self.num_classes,
                "initialization": self.initialization,
                "execution_backend": self.execution_backend,
                "sparse_workspace_bytes": self.sparse_workspace_bytes}

    @classmethod
    def from_architecture(cls, architecture: Mapping) -> "Model":
        # State dict supplies all weights/masks/IDs; no sparse initialization is
        # needed, and arbitrary packed widths need not admit the initial quotas.
        return cls(**dict(architecture), initialize_sparse=False)
