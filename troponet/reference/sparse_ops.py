"""Sparse arithmetic for masked Conv2d/Linear, with active-only weight gradients.

Parameters and their returned gradients use dense storage for optimizer compatibility.
Ordinary multiplication uses CSR SpMM, or batch-one COO bmm when CUDA deterministic
algorithms are enabled; dW uses CSR sampled_addmm on mask entries,
including active entries whose value is zero. Only an explicit candidate callback
requests the separately computed dense hypothetical dW used by sparse rewiring.

The workspace limit bounds patch/product matrix tiles, not total activation memory,
CSR/COO metadata, convolution input/gradient crops, output tensors, or the optional dense
candidate gradient. Patches are recomputed in backward, never saved from forward.
No dense convolution/linear fallback exists. Float32/float64 and first derivatives
are supported; grouped convolution, autocast and higher derivatives are not.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import weakref

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.autograd.function import once_differentiable


DEFAULT_WORKSPACE_BYTES = 32 << 20


@dataclass
class _Layout:
    rows: int
    columns: int
    flat_indices: Tensor
    crow: Tensor
    col: Tensor
    transpose_order: Tensor
    transpose_crow: Tensor
    transpose_col: Tensor
    coo_indices: Tensor | None = None
    transpose_coo_indices: Tensor | None = None

    def matrix(self, values: Tensor, *, transpose: bool = False) -> Tensor:
        if transpose:
            return torch.sparse_csr_tensor(
                self.transpose_crow, self.transpose_col,
                values.index_select(0, self.transpose_order),
                size=(self.columns, self.rows), device=values.device,
                dtype=values.dtype)
        return torch.sparse_csr_tensor(self.crow, self.col, values,
                                       size=(self.rows, self.columns),
                                       device=values.device, dtype=values.dtype)

    def coo_matrix(self, values: Tensor, *, transpose: bool = False) -> Tensor:
        # Masks provide unique row-major entries; the cached transpose permutation
        # provides the same ordering for the transposed support. Zero values stay.
        if transpose:
            if self.transpose_coo_indices is None:
                self.transpose_coo_indices = torch.stack((
                    torch.zeros_like(self.transpose_col),
                    self.col.index_select(0, self.transpose_order), self.transpose_col))
            coordinates = self.transpose_coo_indices
            values = values.index_select(0, self.transpose_order)
            shape = (1, self.columns, self.rows)
        else:
            if self.coo_indices is None:
                self.coo_indices = torch.stack((torch.zeros_like(self.col),
                                               self.flat_indices // self.columns, self.col))
            coordinates = self.coo_indices
            shape = (1, self.rows, self.columns)
        return torch.sparse_coo_tensor(coordinates, values, shape, device=values.device,
                                       dtype=values.dtype, is_coalesced=True)

    def spmm_matrix(self, values: Tensor, *, transpose: bool = False) -> Tensor:
        if values.is_cuda and torch.are_deterministic_algorithms_enabled():
            # PyTorch 2.10 SparseCUDATensorMath.cu:bmm_out_sparse_cuda selects
            # CUSPARSE_SPMM_COO_ALG2 under this flag. Its CSR SpMM path always
            # uses CSR_ALG2, which does not provide the same determinism contract.
            return self.coo_matrix(values, transpose=transpose)
        return self.matrix(values, transpose=transpose)


class SparseLayoutCache:
    """Bounded weak-identity/version cache; in-place mask edits rebuild metadata.

    Assign a cache to each module, or use the bounded shared default. Mutating a
    mask through .data is unsupported because it bypasses Tensor version tracking.
    Cached objects contain indices only, never weight values or dense derivatives.
    """

    def __init__(self, max_entries: int = 64):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = max_entries
        self._entries = OrderedDict()
        self.builds = 0
        self.hits = 0
        self.reset_stats()

    def reset_stats(self):
        self.stats = {name: 0 for name in (
            "forward_sparse_mm_calls", "backward_sparse_mm_calls",
            "csr_mm_calls", "deterministic_coo_bmm_calls",
            "sampled_addmm_calls", "active_weight_gradient_entries",
            "candidate_gradient_calls", "candidate_gradient_products",
            "max_tile_columns", "max_product_workspace_bytes")}

    def record_tile(self, columns, layout, element_size):
        self.stats["max_tile_columns"] = max(self.stats["max_tile_columns"], columns)
        estimate = columns * 2 * (layout.columns + layout.rows) * element_size
        self.stats["max_product_workspace_bytes"] = max(
            self.stats["max_product_workspace_bytes"], estimate)

    def clear(self):
        self._entries.clear()

    def get(self, mask: Tensor) -> _Layout:
        key = id(mask)
        stamp = (mask._version, tuple(mask.shape), mask.device, mask.dtype)
        previous = self._entries.get(key)
        if previous is not None and previous[0]() is mask and previous[1] == stamp:
            self.hits += 1
            self._entries.move_to_end(key)
            return previous[2]
        rows = mask.shape[0]
        columns = mask.numel() // rows
        coordinates = mask.reshape(rows, columns).nonzero(as_tuple=False)
        row, col = coordinates[:, 0], coordinates[:, 1]
        crow = torch.cat((row.new_zeros(1), torch.bincount(row, minlength=rows).cumsum(0)))
        order = torch.argsort(col * rows + row, stable=True)
        trow = col.index_select(0, order)
        tcol = row.index_select(0, order)
        tcrow = torch.cat((row.new_zeros(1), torch.bincount(trow, minlength=columns).cumsum(0)))
        layout = _Layout(rows, columns, row * columns + col, crow, col, order, tcrow, tcol)
        self._entries[key] = (weakref.ref(mask), stamp, layout)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        self.builds += 1
        return layout


_DEFAULT_CACHE = SparseLayoutCache()


def shared_cache_stats(*, reset: bool = False) -> dict[str, int]:
    """Snapshot counters for direct function calls without a module-owned cache."""
    result = dict(_DEFAULT_CACHE.stats, cache_builds=_DEFAULT_CACHE.builds,
                  cache_hits=_DEFAULT_CACHE.hits)
    if reset:
        _DEFAULT_CACHE.reset_stats()
        _DEFAULT_CACHE.builds = _DEFAULT_CACHE.hits = 0
    return result


def _pair(value, name, minimum):
    if isinstance(value, int) and not isinstance(value, bool):
        result = (value, value)
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        result = tuple(value)
    else:
        raise ValueError(name + " must be an integer or pair")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < minimum for v in result):
        raise ValueError("Invalid " + name)
    return result


def _validate(x, weight, mask, bias, workspace_bytes, callback, cache):
    if x.layout != torch.strided or weight.layout != torch.strided or mask.layout != torch.strided:
        raise ValueError("Inputs must use strided storage; arithmetic is converted to CSR internally")
    if x.device.type not in ("cpu", "cuda"):
        raise ValueError("Sparse backend supports CPU/CUDA only")
    if x.dtype not in (torch.float32, torch.float64) or weight.dtype != x.dtype:
        raise ValueError("Sparse backend requires matching float32/float64 inputs and weights")
    if x.device != weight.device or mask.device != weight.device:
        raise ValueError("Inputs, weights and masks must share a device")
    if mask.dtype != torch.bool or mask.shape != weight.shape:
        raise ValueError("Mask must be boolean with the weight shape")
    if any(size <= 0 for size in weight.shape):
        raise ValueError("Weight dimensions must be nonempty")
    if bias is not None and (bias.shape != (weight.shape[0],) or bias.device != x.device or bias.dtype != x.dtype):
        raise ValueError("Bias shape/device/dtype differs from the output channels")
    if isinstance(workspace_bytes, bool) or not isinstance(workspace_bytes, int) or workspace_bytes <= 0:
        raise ValueError("workspace_bytes must be a positive integer")
    if callback is not None and not callable(callback):
        raise ValueError("candidate_gradient_callback must be callable")
    if cache is not None and not isinstance(cache, SparseLayoutCache):
        raise ValueError("cache must be a SparseLayoutCache")
    if torch.is_autocast_enabled(x.device.type):
        raise ValueError("Sparse backend does not support autocast")


def _tile_capacity(x, layout, workspace_bytes):
    # Both patch and input-gradient products may coexist with output/gradient.
    per_column = x.element_size() * 2 * (layout.columns + layout.rows)
    capacity = workspace_bytes // per_column
    if capacity < 1:
        raise ValueError("workspace_bytes is too small for one sparse product column")
    return capacity


def _tiles(batch, height, width, capacity):
    area = height * width
    if capacity >= area:
        chunk = max(1, capacity // area)
        for b0 in range(0, batch, chunk):
            yield b0, min(batch, b0 + chunk), 0, height, 0, width
    elif capacity >= width:
        rows = max(1, capacity // width)
        for b0 in range(batch):
            for y0 in range(0, height, rows):
                yield b0, b0 + 1, y0, min(height, y0 + rows), 0, width
    else:
        for b0 in range(batch):
            for y0 in range(height):
                for x0 in range(0, width, capacity):
                    yield b0, b0 + 1, y0, y0 + 1, x0, min(width, x0 + capacity)


def _crop(x, tile, kernel, stride, padding, dilation):
    b0, b1, y0, y1, x0, x1 = tile
    top, left = y0 * stride[0] - padding[0], x0 * stride[1] - padding[1]
    bottom = (y1 - 1) * stride[0] - padding[0] + dilation[0] * (kernel[0] - 1) + 1
    right = (x1 - 1) * stride[1] - padding[1] + dilation[1] * (kernel[1] - 1) + 1
    height, width = x.shape[-2:]
    sy0, sy1 = max(0, min(height, top)), max(0, min(height, bottom))
    sx0, sx1 = max(0, min(width, left)), max(0, min(width, right))
    requested = (bottom - top, right - left)
    if sy1 <= sy0 or sx1 <= sx0:
        crop = x.new_zeros((b1 - b0, x.shape[1], *requested))
    else:
        crop = x[b0:b1, :, sy0:sy1, sx0:sx1]
        pads = (sx0 - left, right - sx1, sy0 - top, bottom - sy1)
        if any(pads):
            crop = F.pad(crop, pads)
    return crop, (sy0, sy1, sx0, sx1, sy0 - top, sx0 - left), requested


def _columns(patches):
    return patches.permute(1, 0, 2).reshape(patches.shape[1], -1).contiguous()


def _sampled_gradient(pattern, upstream, patches):
    # CSR structure, not numerical nonzeros, defines the requested coordinates.
    return torch.sparse.sampled_addmm(pattern, upstream.contiguous(),
                                     patches.T.contiguous(), beta=0., alpha=1.).values()


def _spmm(matrix, dense, cache):
    if matrix.layout == torch.sparse_coo:
        cache.stats["deterministic_coo_bmm_calls"] += 1
        return torch.bmm(matrix, dense.unsqueeze(0)).squeeze(0)
    cache.stats["csr_mm_calls"] += 1
    return torch.sparse.mm(matrix, dense)


class _SparseConv2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mask, bias, stride, padding, dilation, workspace_bytes, callback, cache):
        layout = cache.get(mask)
        kernel = tuple(weight.shape[-2:])
        hout = (x.shape[-2] + 2 * padding[0] - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1
        wout = (x.shape[-1] + 2 * padding[1] - dilation[1] * (kernel[1] - 1) - 1) // stride[1] + 1
        if min(hout, wout) < 1:
            raise ValueError("Kernel is larger than the padded input")
        capacity = _tile_capacity(x, layout, workspace_bytes)
        values = weight.reshape(-1).index_select(0, layout.flat_indices)
        matrix = layout.spmm_matrix(values)
        output = x.new_zeros((x.shape[0], layout.rows, hout, wout))
        if values.numel():
            for tile in _tiles(x.shape[0], hout, wout, capacity):
                b0, b1, y0, y1, x0, x1 = tile
                cropped, _, _ = _crop(x, tile, kernel, stride, padding, dilation)
                patches = _columns(F.unfold(cropped, kernel, dilation=dilation, stride=stride))
                cache.record_tile(patches.shape[1], layout, x.element_size())
                product = _spmm(matrix, patches, cache)
                cache.stats["forward_sparse_mm_calls"] += 1
                output[b0:b1, :, y0:y1, x0:x1] = product.reshape(
                    layout.rows, b1 - b0, y1 - y0, x1 - x0).permute(1, 0, 2, 3)
                del patches, product, cropped
        if bias is not None:
            output.add_(bias[None, :, None, None])
        ctx.save_for_backward(x, weight, mask)
        ctx.options = (layout, kernel, stride, padding, dilation, capacity, callback, cache)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, weight, mask = ctx.saved_tensors
        layout, kernel, stride, padding, dilation, capacity, callback, cache = ctx.options
        need_x, need_w, _, need_b = ctx.needs_input_grad[:4]
        grad_x = torch.zeros_like(x) if need_x else None
        grad_w = weight.new_zeros(weight.shape) if need_w else None
        grad_bias = grad_output.sum((0, 2, 3)) if need_b else None
        candidate = weight.new_zeros(weight.shape) if callback is not None else None
        values = weight.reshape(-1).index_select(0, layout.flat_indices)
        transposed = layout.spmm_matrix(values, transpose=True) if need_x and values.numel() else None
        active_gradient = torch.zeros_like(values) if need_w else None
        pattern = layout.matrix(torch.ones_like(values)) if need_w and values.numel() else None
        for tile in _tiles(x.shape[0], grad_output.shape[-2], grad_output.shape[-1], capacity):
            b0, b1, y0, y1, x0, x1 = tile
            cropped, bounds, requested = _crop(x, tile, kernel, stride, padding, dilation)
            upstream = _columns(grad_output[b0:b1, :, y0:y1, x0:x1].reshape(b1-b0, layout.rows, -1))
            cache.record_tile(upstream.shape[1], layout, x.element_size())
            if (need_w and values.numel()) or candidate is not None:
                patches = _columns(F.unfold(cropped, kernel, dilation=dilation, stride=stride))
                if pattern is not None:
                    active_gradient.add_(_sampled_gradient(pattern, upstream, patches))
                    cache.stats["sampled_addmm_calls"] += 1
                    cache.stats["active_weight_gradient_entries"] += values.numel()
                if candidate is not None:
                    candidate.reshape(layout.rows, layout.columns).addmm_(upstream, patches.T)
                    cache.stats["candidate_gradient_products"] += 1
                del patches
            if transposed is not None:
                product = _spmm(transposed, upstream, cache)
                cache.stats["backward_sparse_mm_calls"] += 1
                patch_gradient = product.reshape(layout.columns, b1-b0, -1).permute(1, 0, 2).contiguous()
                local = F.fold(patch_gradient, requested, kernel, dilation=dilation, stride=stride)
                sy0, sy1, sx0, sx1, oy, ox = bounds
                if sy1 > sy0 and sx1 > sx0:
                    grad_x[b0:b1, :, sy0:sy1, sx0:sx1].add_(
                        local[:, :, oy:oy+sy1-sy0, ox:ox+sx1-sx0])
                del product, patch_gradient, local
            del cropped, upstream
        if grad_w is not None:
            grad_w.reshape(-1).index_copy_(0, layout.flat_indices, active_gradient)
        if callback is not None:
            cache.stats["candidate_gradient_calls"] += 1
            callback(candidate.detach())
        return grad_x, grad_w, None, grad_bias, None, None, None, None, None, None


class _SparseLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mask, bias, workspace_bytes, callback, cache):
        layout = cache.get(mask)
        capacity = _tile_capacity(x, layout, workspace_bytes)
        flat_x = x.reshape(-1, layout.columns)
        values = weight.reshape(-1).index_select(0, layout.flat_indices)
        matrix = layout.spmm_matrix(values)
        output = x.new_zeros((flat_x.shape[0], layout.rows))
        if values.numel():
            for start in range(0, flat_x.shape[0], capacity):
                stop = min(start + capacity, flat_x.shape[0])
                cache.record_tile(stop - start, layout, x.element_size())
                output[start:stop] = _spmm(matrix, flat_x[start:stop].T.contiguous(), cache).T
                cache.stats["forward_sparse_mm_calls"] += 1
        if bias is not None:
            output.add_(bias)
        ctx.save_for_backward(x, weight, mask)
        ctx.options = (layout, capacity, callback, cache)
        return output.reshape(*x.shape[:-1], layout.rows)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, weight, mask = ctx.saved_tensors
        layout, capacity, callback, cache = ctx.options
        need_x, need_w, _, need_b = ctx.needs_input_grad[:4]
        flat_x = x.reshape(-1, layout.columns)
        upstream_all = grad_output.reshape(-1, layout.rows)
        grad_x = x.new_zeros(flat_x.shape) if need_x else None
        grad_w = weight.new_zeros(weight.shape) if need_w else None
        grad_bias = upstream_all.sum(0) if need_b else None
        candidate = weight.new_zeros(weight.shape) if callback is not None else None
        values = weight.reshape(-1).index_select(0, layout.flat_indices)
        transposed = layout.spmm_matrix(values, transpose=True) if need_x and values.numel() else None
        active_gradient = torch.zeros_like(values) if need_w else None
        pattern = layout.matrix(torch.ones_like(values)) if need_w and values.numel() else None
        for start in range(0, flat_x.shape[0], capacity):
            stop = min(start + capacity, flat_x.shape[0])
            upstream = upstream_all[start:stop].T.contiguous()
            patches = flat_x[start:stop].T.contiguous()
            cache.record_tile(stop - start, layout, x.element_size())
            if pattern is not None:
                active_gradient.add_(_sampled_gradient(pattern, upstream, patches))
                cache.stats["sampled_addmm_calls"] += 1
                cache.stats["active_weight_gradient_entries"] += values.numel()
            if candidate is not None:
                candidate.addmm_(upstream, patches.T)
                cache.stats["candidate_gradient_products"] += 1
            if transposed is not None:
                grad_x[start:stop] = _spmm(transposed, upstream, cache).T
                cache.stats["backward_sparse_mm_calls"] += 1
            del upstream, patches
        if grad_w is not None:
            grad_w.reshape(-1).index_copy_(0, layout.flat_indices, active_gradient)
        if callback is not None:
            cache.stats["candidate_gradient_calls"] += 1
            callback(candidate.detach())
        return grad_x.reshape_as(x) if need_x else None, grad_w, None, grad_bias, None, None, None


def sparse_conv2d(x: Tensor, weight: Tensor, mask: Tensor, bias: Tensor | None = None,
                  stride=1, padding=0, dilation=1, *, workspace_bytes=DEFAULT_WORKSPACE_BYTES,
                  candidate_gradient_callback=None, cache: SparseLayoutCache | None = None) -> Tensor:
    """Un-grouped zero-padded Conv2d with sparse arithmetic and active-only dW.

    A candidate callback explicitly requests one full hypothetical dW per backward;
    it never changes the returned mask-restricted parameter gradient.
    """
    _validate(x, weight, mask, bias, workspace_bytes, candidate_gradient_callback, cache)
    if x.ndim != 4 or weight.ndim != 4 or x.shape[1] != weight.shape[1]:
        raise ValueError("Expected NCHW input and OIHW weight with matching input channels")
    return _SparseConv2d.apply(x, weight, mask, bias, _pair(stride, "stride", 1),
                               _pair(padding, "padding", 0), _pair(dilation, "dilation", 1),
                               workspace_bytes, candidate_gradient_callback,
                               _DEFAULT_CACHE if cache is None else cache)


def sparse_linear(x: Tensor, weight: Tensor, mask: Tensor, bias: Tensor | None = None, *,
                  workspace_bytes=DEFAULT_WORKSPACE_BYTES, candidate_gradient_callback=None,
                  cache: SparseLayoutCache | None = None) -> Tensor:
    """Linear on the last axis with the same sparse-gradient/callback contract."""
    _validate(x, weight, mask, bias, workspace_bytes, candidate_gradient_callback, cache)
    if x.ndim < 1 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("Expected (..., in_features) input and (out_features, in_features) weight")
    return _SparseLinear.apply(x, weight, mask, bias, workspace_bytes,
                               candidate_gradient_callback, _DEFAULT_CACHE if cache is None else cache)
