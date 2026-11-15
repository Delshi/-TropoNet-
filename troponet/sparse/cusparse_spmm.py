"""Experimental Windows cuSPARSE 12.8 CSR_ALG3 primitive, without autograd.

``spmm(A, B)`` consumes an unbatched, canonical PyTorch CUDA CSR tensor and a
contiguous row-major dense tensor. Sparse weights remain packed throughout.
Use inside a custom autograd Function; ordinary autograd inputs are rejected.
The caller must provide valid CSR indices (unique columns within each row) and
establish dependencies when tensors were produced on another CUDA stream.

The public C signatures/enums were checked against CUDA 12.8's cusparse.h and
library_types.h and NVIDIA's CUDA 12.8.1 API reference:
https://docs.nvidia.com/cuda/archive/12.8.1/cusparse/index.html#cusparsespmm
Only the bundled cuSPARSE 12.5.7/12.5.8 versions are accepted. Importing this
module does not load cuSPARSE or initialize CUDA. No compiler is needed.

CSR_ALG3 guarantees repeatability for the same operation/environment, not
across drivers, cuSPARSE releases, devices, or changed memory alignment.
This prototype does not provide CUDA graph capture or torch.compile support.
Call ``close_handles()`` in the finally block of each worker thread to release
its cached handles; OS process teardown otherwise reclaims them.
"""

from __future__ import annotations

import ctypes as ct
from pathlib import Path
import os
import sys
import threading

import torch

__all__ = ["spmm", "close_handles", "library_info"]

_NON_TRANSPOSE = 0
_POINTER_MODE_HOST = 0
_INDEX_BASE_ZERO = 0
_ORDER_ROW = 2
_CSR_ALG3 = 12
_INDEX_TYPES = {torch.int32: 2, torch.int64: 3}
_VALUE_TYPES = {torch.float32: (0, ct.c_float), torch.float64: (1, ct.c_double)}
_SUPPORTED_VERSIONS = {(12, 5, 7), (12, 5, 8)}
_LIBRARY_LOCK = threading.Lock()
_LIBRARY = None
_THREAD = threading.local()


class _Library:
    def __init__(self):
        if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8:
            raise RuntimeError("This prototype requires 64-bit Windows.")
        if torch.version.cuda != "12.8":
            raise RuntimeError("This binding was verified for PyTorch CUDA 12.8 only.")
        directory = Path(torch.__file__).resolve().parent / "lib"
        self.path = directory / "cusparse64_12.dll"
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        # Keep the dependent-DLL directory registered as long as the library.
        self.dll_directory = os.add_dll_directory(str(directory))
        self.dll = ct.WinDLL(str(self.path))  # CUSPARSEAPI is __stdcall on Windows.
        ptr = ct.c_void_p
        enum = ct.c_int
        i64 = ct.c_int64
        self._bind("cusparseGetErrorName", [enum], ct.c_char_p)
        self._bind("cusparseGetErrorString", [enum], ct.c_char_p)
        self._bind("cusparseGetProperty", [enum, ct.POINTER(enum)])
        self._bind("cusparseCreate", [ct.POINTER(ptr)])
        self._bind("cusparseDestroy", [ptr])
        self._bind("cusparseSetStream", [ptr, ptr])
        self._bind("cusparseSetPointerMode", [ptr, enum])
        self._bind("cusparseCreateCsr", [
            ct.POINTER(ptr), i64, i64, i64, ptr, ptr, ptr,
            enum, enum, enum, enum,
        ])
        self._bind("cusparseDestroySpMat", [ptr])
        self._bind("cusparseCreateDnMat", [
            ct.POINTER(ptr), i64, i64, i64, ptr, enum, enum,
        ])
        self._bind("cusparseDestroyDnMat", [ptr])
        common = [ptr, enum, enum, ptr, ptr, ptr, ptr, ptr, enum, enum]
        self._bind("cusparseSpMM_bufferSize", common + [ct.POINTER(ct.c_size_t)])
        self._bind("cusparseSpMM", common + [ptr])
        version = []
        for property_id in (0, 1, 2):  # MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL
            value = enum()
            self.call("cusparseGetProperty", property_id, ct.byref(value))
            version.append(value.value)
        self.version = tuple(version)
        if self.version not in _SUPPORTED_VERSIONS:
            raise RuntimeError(f"Unverified cuSPARSE version {self.version}: {self.path}")

    def _bind(self, name, arguments, result=ct.c_int):
        function = getattr(self.dll, name)
        function.argtypes = arguments
        function.restype = result

    def call(self, name, *arguments):
        status = getattr(self.dll, name)(*arguments)
        if status:
            error = self.dll.cusparseGetErrorName(status)
            detail = self.dll.cusparseGetErrorString(status)
            error = error.decode("utf-8", "replace") if error else str(status)
            detail = detail.decode("utf-8", "replace") if detail else ""
            raise RuntimeError(f"{name}: {error} ({status}): {detail}")


def _library():
    global _LIBRARY
    if _LIBRARY is None:
        with _LIBRARY_LOCK:
            if _LIBRARY is None:
                _LIBRARY = _Library()
    return _LIBRARY


def library_info():
    """Read the bundled DLL version through its host-only property API."""
    library = _library()
    return {"path": str(library.path), "version": library.version, "algorithm": "CSR_ALG3"}


def _handle(library, device):
    handles = getattr(_THREAD, "handles", None)
    if handles is None:
        handles = _THREAD.handles = {}
    if device not in handles:
        handle = ct.c_void_p()
        library.call("cusparseCreate", ct.byref(handle))
        try:
            library.call("cusparseSetPointerMode", handle, _POINTER_MODE_HOST)
        except BaseException:
            library.call("cusparseDestroy", handle)
            raise
        handles[device] = handle
    return handles[device]


def close_handles():
    """Destroy this thread's handles outside the measured execution path.

    Each worker must call this for its own handles. Destruction can synchronize
    CUDA work; this function is deliberately not called after every multiply.
    No CUDA calls are made when this thread has not created a handle.
    """
    handles = getattr(_THREAD, "handles", {})
    errors = []
    for device, handle in list(handles.items()):
        try:
            with torch.cuda.device(device):
                _library().call("cusparseDestroy", handle)
            del handles[device]
        except Exception as error:
            errors.append(error)
    if errors:
        raise RuntimeError("Failed to close cuSPARSE handles: " + "; ".join(map(str, errors)))


def _release_descriptors(library, descriptors):
    original_error = sys.exc_info()[1]
    errors = []
    for destroy, descriptor in reversed(descriptors):
        try:
            library.call(destroy, descriptor)
        except Exception as error:
            errors.append(str(error))
    if errors:
        message = "cuSPARSE descriptor cleanup: " + "; ".join(errors)
        if original_error is not None:
            original_error.add_note(message)
        else:
            raise RuntimeError(message)


def _validate(csr, dense):
    if not isinstance(csr, torch.Tensor) or not isinstance(dense, torch.Tensor):
        raise TypeError("Expected two torch.Tensor arguments.")
    if csr.layout != torch.sparse_csr or csr.ndim != 2 or csr.dense_dim() != 0:
        raise ValueError("A must be an unbatched two-dimensional CSR tensor.")
    if dense.layout != torch.strided or dense.ndim != 2 or not dense.is_contiguous():
        raise ValueError("B must be a contiguous row-major two-dimensional tensor.")
    if not csr.is_cuda or not dense.is_cuda or csr.device != dense.device:
        raise ValueError("A and B must be CUDA tensors on the same device.")
    if csr.dtype not in _VALUE_TYPES or csr.dtype != dense.dtype:
        raise TypeError("A and B must have the same float32 or float64 dtype.")
    if csr.shape[1] != dense.shape[0]:
        raise ValueError(f"Incompatible matrix shapes: {tuple(csr.shape)}, {tuple(dense.shape)}")
    if torch.is_grad_enabled() and (csr.requires_grad or dense.requires_grad):
        raise RuntimeError("spmm has no autograd registration; use a custom autograd Function.")
    crow, col, values = csr.crow_indices(), csr.col_indices(), csr.values()
    if any(t.device != csr.device for t in (crow, col, values)):
        raise ValueError("All CSR buffers must be on the matrix's CUDA device.")
    if crow.dtype not in _INDEX_TYPES or col.dtype != crow.dtype:
        raise TypeError("CSR offsets and columns must share int32 or int64 dtype.")
    if any(t.ndim != 1 or not t.is_contiguous() for t in (crow, col, values)):
        raise ValueError("CSR offsets, columns, and values must be contiguous vectors.")
    if crow.numel() != csr.shape[0] + 1 or col.numel() != values.numel():
        raise ValueError("Inconsistent CSR buffer sizes.")
    if dense.is_neg() or values.is_neg():
        raise ValueError("Resolve lazy negative tensor views before calling spmm.")
    return crow, col, values


def spmm(csr_tensor: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
    """Return A @ B using explicit CSR_ALG3 on PyTorch's current CUDA stream.

    There is no dense weight, mask, COO conversion, host index read, or dense
    multiplication fallback. Inputs must contain valid canonical CSR indices;
    index contents are not copied to the CPU or validated on every call.
    Both operands use NON_TRANSPOSE; explicitly construct transposed CSR for
    dX. Input/workspace storage is recorded on the current stream before launch.

    A one-column B is padded to two columns to prevent cuSPARSE's documented
    n=1 SpMV substitution, then its first output column is returned contiguous.
    Empty products return zeros directly. Preprocessing is omitted because
    this primitive creates fresh descriptors per call; it is optional for ALG3.
    """
    crow, col, values = _validate(csr_tensor, dense)
    rows, inner = csr_tensor.shape
    columns = dense.shape[1]
    with torch.cuda.device(dense.device):
        if rows == 0 or columns == 0 or inner == 0 or values.numel() == 0:
            return torch.zeros((rows, columns), dtype=dense.dtype, device=dense.device)
        if columns == 1:
            dense.record_stream(torch.cuda.current_stream(dense.device))
            expanded = torch.empty((inner, 2), dtype=dense.dtype, device=dense.device)
            expanded[:, :1].copy_(dense)
            expanded[:, 1].zero_()
            return spmm(csr_tensor, expanded)[:, :1].contiguous()

        library = _library()
        handle = _handle(library, dense.device.index)
        stream = torch.cuda.current_stream(dense.device)
        library.call("cusparseSetStream", handle, ct.c_void_p(stream.cuda_stream))
        result = torch.empty((rows, columns), dtype=dense.dtype, device=dense.device)
        for tensor in (crow, col, values, dense, result):
            tensor.record_stream(stream)
        value_type, scalar = _VALUE_TYPES[dense.dtype]
        index_type = _INDEX_TYPES[crow.dtype]
        descriptors = []
        try:
            mat_a, mat_b, mat_c = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
            library.call("cusparseCreateCsr", ct.byref(mat_a), rows, inner, values.numel(),
                         crow.data_ptr(), col.data_ptr(), values.data_ptr(),
                         index_type, index_type, _INDEX_BASE_ZERO, value_type)
            descriptors.append(("cusparseDestroySpMat", mat_a))
            for descriptor, tensor, nrows in ((mat_b, dense, inner), (mat_c, result, rows)):
                library.call("cusparseCreateDnMat", ct.byref(descriptor), nrows, columns,
                             columns, tensor.data_ptr(), value_type, _ORDER_ROW)
                descriptors.append(("cusparseDestroyDnMat", descriptor))
            alpha, beta = scalar(1), scalar(0)
            arguments = (handle, _NON_TRANSPOSE, _NON_TRANSPOSE, ct.byref(alpha),
                         mat_a, mat_b, ct.byref(beta), mat_c, value_type, _CSR_ALG3)
            buffer_size = ct.c_size_t()
            library.call("cusparseSpMM_bufferSize", *arguments, ct.byref(buffer_size))
            workspace = torch.empty(max(1, buffer_size.value), dtype=torch.uint8, device=dense.device)
            workspace.record_stream(stream)
            library.call("cusparseSpMM", *arguments, workspace.data_ptr())
        finally:
            _release_descriptors(library, descriptors)
        return result
