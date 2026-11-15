"""Full ResNet forward/Adam/checkpoint stage of the packed-storage integration.

Conversion is an explicit one-time dense boundary. Every partially active Conv
or Linear becomes a packed layer, including fixed ERK stem/shortcut supports.
Unmasked and fully active exceptions remain ordinary dense modules, recorded in
the architecture. No original modules, weights, masks or history are retained.

This module deliberately does not expose legacy weight/mask compatibility
properties. Controller proposals and channel-history migration require their
own packed adapters; the frozen controller cannot operate on this model yet.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .packed_layers import BACKENDS, DEFAULT_WORKSPACE_BYTES, PackedConv2d, PackedLinear


def load_v027_reference():
    """Return the locally packaged initialization recipe and Adam equations."""
    from ..reference import model, optimizer
    return model, optimizer


def _copy_tensor(value, device=None):
    return value.detach().to(device=value.device if device is None else device).clone()


def _copy_modes(source, target):
    target.training = source.training
    for name, parameter in source.named_parameters(recurse=False):
        destination = "values" if name == "weight" and isinstance(target, (PackedConv2d, PackedLinear)) else name
        getattr(target, destination).requires_grad_(parameter.requires_grad)


class PackedBasicBlock(nn.Module):
    """The v027 residual equations with independently owned packed/dense leaves."""

    def __init__(self, attributes, children, channel_ids):
        super().__init__()
        for name in ("in_channels", "out_channels", "inner_channels", "stride", "fixed_shortcut_mask"):
            setattr(self, name, attributes[name])
        for name, child in children.items():
            self.add_module(name, child)
        self.register_buffer("channel_ids", _copy_tensor(channel_ids))
        self.observer = None
        self.gradient_observer = None
        self.tail_observer = None

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)), inplace=False)
        if self.observer is not None:
            self.observer(self, x.detach(), h.detach())
        if self.gradient_observer is not None and h.requires_grad:
            callback, values = self.gradient_observer, h.detach()
            h.register_hook(lambda grad, callback=callback, values=values: callback(self, values, grad.detach()))
        u = self.conv2(h)
        if self.tail_observer is not None and u.requires_grad:
            callback = self.tail_observer
            u.register_hook(lambda grad, callback=callback: callback(self, grad.detach()))
        return F.relu(self.bn2(u) + self.shortcut(x), inplace=False)


def _native_spec(module):
    if isinstance(module, nn.Conv2d):
        if module.groups != 1 or module.padding_mode != "zeros":
            raise ValueError("Packed ResNet supports groups=1 and zero padding only")
        return {"kind": "dense_conv2d", "in_channels": module.in_channels,
                "out_channels": module.out_channels, "kernel_size": module.kernel_size,
                "stride": module.stride, "padding": module.padding, "dilation": module.dilation,
                "bias": module.bias is not None}
    if isinstance(module, nn.Linear):
        return {"kind": "dense_linear", "in_features": module.in_features,
                "out_features": module.out_features, "bias": module.bias is not None}
    if isinstance(module, nn.BatchNorm2d):
        return {"kind": "batch_norm2d", "num_features": module.num_features,
                "eps": module.eps, "momentum": module.momentum,
                "affine": module.affine, "track_running_stats": module.track_running_stats}
    if isinstance(module, nn.ReLU):
        return {"kind": "relu", "inplace": module.inplace}
    if isinstance(module, nn.Identity):
        return {"kind": "identity"}
    raise TypeError(f"Unsupported ResNet leaf: {type(module).__name__}")


def _native_from_spec(spec, tensors, device=None):
    """Meta construction allocates no random/full weights before checkpoint copy."""
    kind = spec["kind"]
    options = {k: v for k, v in spec.items() if k not in
               ("kind", "training", "requires_grad", "exception_reason", "source_editable", "coordinate_metadata",
                "backend", "workspace_bytes")}
    factories = {"dense_conv2d": nn.Conv2d, "dense_linear": nn.Linear,
                 "batch_norm2d": nn.BatchNorm2d, "relu": nn.ReLU, "identity": nn.Identity}
    if kind not in factories:
        raise ValueError("Unsupported native layer kind")
    if kind in ("dense_conv2d", "dense_linear", "batch_norm2d"):
        module = factories[kind](**options, device="meta")
        # Replacing registered tensors avoids initialization/RNG consumption and
        # owns storage independently of both the source model and checkpoint.
        for name, parameter in list(module.named_parameters(recurse=False)):
            module._parameters[name] = nn.Parameter(_copy_tensor(tensors[name], device))
        for name, buffer in list(module.named_buffers(recurse=False)):
            module._buffers[name] = _copy_tensor(tensors[name], device)
    else:
        module = factories[kind](**options)
    return module


def _metadata_from_source(source, target):
    from .packed_state import PackedCoordinateMetadata
    options = {}
    for name in ("input_ids", "output_ids"):
        if hasattr(source, name):
            options[name] = getattr(source, name)
    for name in ("generation", "protected_until"):
        if hasattr(source, name):
            flat = getattr(source, name).reshape(-1)
            options[name] = (flat.index_select(0, target._get_layout().flat_indices)
                             if isinstance(target, (PackedConv2d, PackedLinear)) else flat)
    if hasattr(source, "generation"):
        # Inactive coordinates can still own archived identities. Seed the new
        # scalar allocator above their generations too; promote before adding
        # so the frozen source's int32 counter cannot overflow at conversion.
        maximum = source.generation.amax().to(dtype=torch.long)
        if bool(maximum == torch.iinfo(torch.long).max):
            raise OverflowError("Source generation allocator exhausted")
        options["next_generation"] = maximum + 1
    return PackedCoordinateMetadata.from_layer(target, **options)


def _convert(source, *, backend, workspace):
    if isinstance(source, (nn.Conv2d, nn.Linear)):
        spec = _native_spec(source)  # Validate even when this leaf becomes packed.
        masked = hasattr(source, "mask")
        partial = masked and not bool(source.mask.all())
        if partial:
            cls = PackedConv2d if isinstance(source, nn.Conv2d) else PackedLinear
            options = ({name: getattr(source, name) for name in ("stride", "padding", "dilation")}
                       if cls is PackedConv2d else {})
            target = cls.from_dense(source.weight, source.mask, source.bias,
                                    backend=backend, workspace_bytes=workspace, **options)
            target.add_module("coordinate_metadata", _metadata_from_source(source, target))
        else:
            target = _native_from_spec(spec, source.state_dict())
            target.exception_reason = "mask_all_active" if masked else "unmasked"
            # A dense exception can later acquire partial support. Preserve the
            # requested sparse execution policy even before it owns CSR values.
            target.backend = backend
            target.workspace_bytes = workspace
        target.source_editable = hasattr(source, "generation")
        if not partial and target.source_editable:
            target.add_module("coordinate_metadata", _metadata_from_source(source, target))
    elif isinstance(source, (nn.Sequential, nn.ModuleList)):
        children = OrderedDict((name, _convert(child, backend=backend, workspace=workspace))
                               for name, child in source.named_children())
        target = nn.Sequential(children) if isinstance(source, nn.Sequential) else nn.ModuleList(children.values())
    elif all(hasattr(source, key) for key in ("conv1", "conv2", "bn1", "bn2", "shortcut", "channel_ids")):
        attrs = {key: getattr(source, key) for key in
                 ("in_channels", "out_channels", "inner_channels", "stride", "fixed_shortcut_mask")}
        children = {name: _convert(child, backend=backend, workspace=workspace)
                    for name, child in source.named_children()}
        target = PackedBasicBlock(attrs, children, source.channel_ids)
    else:
        target = _native_from_spec(_native_spec(source), source.state_dict())
    _copy_modes(source, target)
    return target


def _describe(module):
    if isinstance(module, (PackedConv2d, PackedLinear)):
        result = {"kind": "packed_conv2d" if isinstance(module, PackedConv2d) else "packed_linear",
                  "geometry": copy.deepcopy(module.get_extra_state()),
                  "coordinate_metadata": hasattr(module, "coordinate_metadata")}
    elif isinstance(module, PackedBasicBlock):
        result = {"kind": "block", **{name: getattr(module, name) for name in
                  ("in_channels", "out_channels", "inner_channels", "stride", "fixed_shortcut_mask")},
                  "children": {name: _describe(child) for name, child in module.named_children()}}
    elif isinstance(module, (nn.Sequential, nn.ModuleList)):
        result = {"kind": "sequential" if isinstance(module, nn.Sequential) else "module_list",
                  "children": {name: _describe(child) for name, child in module.named_children()}}
    else:
        result = _native_spec(module)
        if hasattr(module, "coordinate_metadata"):
            result["coordinate_metadata"] = True
    result["training"] = module.training
    result["requires_grad"] = {name: p.requires_grad for name, p in module.named_parameters(recurse=False)}
    for key in ("source_editable", "exception_reason"):
        if hasattr(module, key):
            result[key] = getattr(module, key)
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        for key in ("backend", "workspace_bytes"):
            if hasattr(module, key):
                result[key] = getattr(module, key)
    return result


def _restore_leaf_metadata(module, state, prefix):
    from .packed_state import PackedCoordinateMetadata
    values = {name[len(prefix):]: value for name, value in state.items() if name.startswith(prefix)}
    module.add_module("coordinate_metadata", PackedCoordinateMetadata.from_state_dict(module, values))


def _build(spec, state, prefix, device):
    kind = spec["kind"]
    if kind in ("packed_conv2d", "packed_linear"):
        cls = PackedConv2d if kind == "packed_conv2d" else PackedLinear
        leaf = {name[len(prefix):]: value for name, value in state.items()
                if name.startswith(prefix) and "." not in name[len(prefix):]}
        module = cls.from_state_dict(leaf, device=device)
        if spec["coordinate_metadata"]:
            _restore_leaf_metadata(module, state, prefix + "coordinate_metadata.")
    elif kind in ("block", "sequential", "module_list"):
        children = OrderedDict((name, _build(child, state, prefix + name + ".", device))
                               for name, child in spec["children"].items())
        if kind == "block":
            module = PackedBasicBlock(spec, children, _copy_tensor(state[prefix + "channel_ids"], device))
        else:
            module = nn.Sequential(children) if kind == "sequential" else nn.ModuleList(children.values())
    else:
        leaf = {name[len(prefix):]: value for name, value in state.items()
                if name.startswith(prefix) and "." not in name[len(prefix):]}
        module = _native_from_spec(spec, leaf, device)
        if spec.get("coordinate_metadata", False):
            _restore_leaf_metadata(module, state, prefix + "coordinate_metadata.")
    _apply_flags(module, spec)
    return module


def _apply_flags(module, spec):
    module.training = bool(spec["training"])
    for name, flag in spec["requires_grad"].items():
        getattr(module, name).requires_grad_(flag)
    for key in ("source_editable", "exception_reason"):
        if key in spec:
            setattr(module, key, spec[key])
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        if "backend" in spec:
            if spec["backend"] not in BACKENDS:
                raise ValueError("Invalid dense-exception sparse backend policy")
            module.backend = spec["backend"]
        if "workspace_bytes" in spec:
            workspace = spec["workspace_bytes"]
            if isinstance(workspace, bool) or not isinstance(workspace, int) or workspace <= 0:
                raise ValueError("Invalid dense-exception sparse workspace policy")
            module.workspace_bytes = workspace
    for name, child in spec.get("children", {}).items():
        _apply_flags(module.get_submodule(name), child)


def _structural(spec):
    if isinstance(spec, dict):
        return {key: _structural(value) for key, value in spec.items()
                if key not in ("training", "requires_grad", "workspace_bytes", "backend")}
    if isinstance(spec, (tuple, list)):
        return [_structural(value) for value in spec]
    return spec


class PackedModel(nn.Module):
    FORMAT_VERSION = 1

    def __init__(self, architecture, children, next_channel_id):
        super().__init__()
        for name in ("widths", "seed", "density", "num_classes", "initialization"):
            setattr(self, name, copy.deepcopy(architecture[name]))
        self.widths = tuple(self.widths)
        for name, child in children.items():
            self.add_module(name, child)
        self.register_buffer("next_channel_id", _copy_tensor(next_channel_id))

    @classmethod
    def from_dense(cls, model, *, backend="torch_sparse", workspace_bytes=None):
        """Copy one v027 Model; no source parameter/buffer storage is retained."""
        if backend not in BACKENDS:
            raise ValueError(f"Unknown packed backend: {backend!r}")
        reference, _ = load_v027_reference()
        if not isinstance(model, reference.Model):
            # Other explicitly imported copies of this frozen package are valid;
            # unrelated architectures are rejected by geometry and leaf checks.
            required = ("stem", "stages", "linear", "next_channel_id", "architecture")
            if not all(hasattr(model, name) for name in required):
                raise TypeError("Conversion requires a v027 ResNet Model")
        workspace = (getattr(model, "sparse_workspace_bytes", DEFAULT_WORKSPACE_BYTES)
                     if workspace_bytes is None else workspace_bytes)
        if isinstance(workspace, bool) or not isinstance(workspace, int) or workspace <= 0:
            raise ValueError("workspace_bytes must be a positive integer")
        children = {name: _convert(getattr(model, name), backend=backend, workspace=workspace)
                    for name in ("stem", "stages", "linear")}
        result = cls(model.architecture(), children, model.next_channel_id)
        result.training = model.training
        return result

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            for block in stage:
                x = block(x)
        pooled = (F.avg_pool2d(x, x.shape[-2:]) if self.initialization == "legacy_v022"
                  else F.adaptive_avg_pool2d(x, 1))
        return self.linear(pooled.flatten(1))

    def packed_layers(self):
        return {name: module for name, module in self.named_modules()
                if isinstance(module, (PackedConv2d, PackedLinear))}

    def dense_layers(self):
        return {name: module for name, module in self.named_modules()
                if isinstance(module, (nn.Conv2d, nn.Linear))}

    def editable_packed_layers(self):
        """Partial supports belonging to the original editable-layer registry."""
        return {name: module for name, module in self.packed_layers().items() if module.source_editable}

    def editable_dense_layers(self):
        """Explicit all-active exceptions whose history owns E=P coordinates."""
        return {name: module for name, module in self.dense_layers().items() if module.source_editable}

    def coordinate_metadata(self):
        return {name: module.coordinate_metadata for name, module in self.named_modules()
                if hasattr(module, "coordinate_metadata") and name}

    def blocks(self):
        return {name: module for name, module in self.named_modules() if isinstance(module, PackedBasicBlock)}

    def replace_block(self, name, block):
        old = self.get_submodule(name)
        if not isinstance(old, PackedBasicBlock) or not isinstance(block, PackedBasicBlock) or (
                old.in_channels, old.out_channels, old.stride) != (block.in_channels, block.out_channels, block.stride):
            raise ValueError("Replacement must preserve the residual interface")
        parent_name, index = name.rsplit(".", 1)
        self.get_submodule(parent_name)[int(index)] = block

    @torch.no_grad()
    def allocate_channel_ids(self, count):
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("count must be a positive integer")
        start = int(self.next_channel_id)
        if start > torch.iinfo(torch.long).max - count:
            raise OverflowError("Channel ID allocator exhausted")
        result = torch.arange(start, start + count, device=self.next_channel_id.device)
        self.next_channel_id.add_(count)
        return result

    def architecture(self):
        return {"format_version": self.FORMAT_VERSION, "kind": "packed_resnet_v027",
                "widths": list(self.widths), "seed": self.seed, "density": self.density,
                "num_classes": self.num_classes, "initialization": self.initialization,
                "inner_widths": [block.inner_channels for block in self.blocks().values()],
                "training": self.training,
                "children": {name: _describe(getattr(self, name)) for name in ("stem", "stages", "linear")}}

    def get_extra_state(self):
        return self.architecture()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        for name, metadata in self.coordinate_metadata().items():
            metadata.validate_layer(self.get_submodule(name))
        return result

    def set_extra_state(self, state):
        self._validate_architecture(state)
        if _structural(state) != _structural(self.architecture()):
            raise ValueError("Model geometry changed; reconstruct with PackedModel.from_state_dict")
        self.training = bool(state["training"])
        for name, spec in state["children"].items():
            _apply_flags(getattr(self, name), spec)

    @classmethod
    def _validate_architecture(cls, state):
        if not isinstance(state, Mapping) or state.get("format_version") != cls.FORMAT_VERSION or state.get("kind") != "packed_resnet_v027":
            raise ValueError("Unsupported packed-model checkpoint")
        if set(state.get("children", {})) != {"stem", "stages", "linear"}:
            raise ValueError("Packed ResNet checkpoint has invalid root modules")

    @classmethod
    def from_state_dict(cls, state_dict, *, device=None):
        """Restore CSR geometry directly; never construct a dense sparse weight."""
        architecture = state_dict.get("_extra_state")
        cls._validate_architecture(architecture)
        children = {name: _build(spec, state_dict, name + ".", device)
                    for name, spec in architecture["children"].items()}
        result = cls(architecture, children, _copy_tensor(state_dict["next_channel_id"], device))
        result.load_state_dict(state_dict)
        return result
