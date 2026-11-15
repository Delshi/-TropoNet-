"""Windows loader for the frozen numerical engine and the existing cu130 wheel.

Coverage is deliberately explicit: 64-bit Windows, Torch 2.11.0+cu130,
CUDA runtime 13.0, cuSPARSE 12.6.2/12.6.3. CUDA and cuSPARSE have independent
version numbers; CUDA 13.0 still distributes ``cusparse64_12.dll``.

The generic C API signatures below follow NVIDIA's CUDA 13.0 documentation:
https://docs.nvidia.com/cuda/archive/13.0.2/cusparse/index.html
The component versions are recorded in the CUDA 13.0/13.0.1 release notes:
https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html
https://docs.nvidia.com/cuda/archive/13.0.1/cuda-toolkit-release-notes/index.html
CUDA 13.0 release notes list CSR_ALG3 non-determinism as a known issue. This
adapter preserves that algorithm and does not promise bitwise reproducibility.
Numerical CUDA validation remains required on the target machine.

Import is standard-library-only. Only loader/ABI plumbing changes; descriptors,
arithmetic, sparse gradients and optimizer code remain in the frozen engine.
No system Toolkit, compiler, DLL override, or arbitrary PATH search is used.
"""
from __future__ import annotations

import ctypes as ct
from importlib import import_module
import os
from pathlib import Path
import sys


ENGINE = Path(__file__).resolve().parents[1]
TORCH_VERSION = "2.11.0+cu130"
CUDA_VERSION = "13.0"
SUPPORTED_VERSIONS = frozenset({(12, 6, 2), (12, 6, 3)})
ADAPTER_ID = "windows_cu130_generic_c_api_v1"
ABI_SOURCE = "https://docs.nvidia.com/cuda/archive/13.0.2/cusparse/index.html"
VERSION_SOURCES = [
    "https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html",
    "https://docs.nvidia.com/cuda/archive/13.0.1/cuda-toolkit-release-notes/index.html",
]


def discover_windows_library(torch_file):
    """Select only the DLL bundled beside this interpreter's imported Torch."""
    directory = Path(torch_file).resolve().parent / "lib"
    candidate = directory / "cusparse64_12.dll"
    if not candidate.is_file():
        raise FileNotFoundError(f"The existing PyTorch cu130 wheel has no {candidate}. "
                                "Do not substitute a DLL from a system CUDA Toolkit.")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(directory.resolve()):
        raise RuntimeError("The bundled cuSPARSE DLL resolves outside torch/lib.")
    return resolved


def _loaded_module_path(dll):
    """Detect Windows reusing a different, already-loaded DLL with this name."""
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleFileNameW.argtypes = [ct.c_void_p, ct.c_wchar_p, ct.c_uint32]
    kernel.GetModuleFileNameW.restype = ct.c_uint32
    buffer = ct.create_unicode_buffer(32768)
    length = kernel.GetModuleFileNameW(ct.c_void_p(dll._handle), buffer, len(buffer))
    if not length or length >= len(buffer):
        raise RuntimeError("Cannot verify the loaded cuSPARSE module path.")
    return Path(buffer.value).resolve()


def _signatures():
    ptr, enum, i64 = ct.c_void_p, ct.c_int, ct.c_int64
    common = [ptr, enum, enum, ptr, ptr, ptr, ptr, ptr, enum, enum]
    return {
        "cusparseGetErrorName": ([enum], ct.c_char_p),
        "cusparseGetErrorString": ([enum], ct.c_char_p),
        "cusparseGetProperty": ([enum, ct.POINTER(enum)], enum),
        "cusparseCreate": ([ct.POINTER(ptr)], enum),
        "cusparseDestroy": ([ptr], enum),
        "cusparseSetStream": ([ptr, ptr], enum),
        "cusparseSetPointerMode": ([ptr, enum], enum),
        "cusparseCreateCsr": ([ct.POINTER(ptr), i64, i64, i64, ptr, ptr, ptr,
                                enum, enum, enum, enum], enum),
        "cusparseDestroySpMat": ([ptr], enum),
        "cusparseCreateDnMat": ([ct.POINTER(ptr), i64, i64, i64, ptr, enum, enum], enum),
        "cusparseDestroyDnMat": ([ptr], enum),
        "cusparseSpMM_bufferSize": (common + [ct.POINTER(ct.c_size_t)], enum),
        "cusparseSpMM": (common + [ptr], enum),
    }


def _check_runtime(native):
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("This validated adapter targets 64-bit Windows only.")
    if str(native.torch.__version__) != TORCH_VERSION or native.torch.version.cuda != CUDA_VERSION:
        raise RuntimeError(f"This adapter requires Torch {TORCH_VERSION} / CUDA {CUDA_VERSION}; "
                           f"found {native.torch.__version__} / {native.torch.version.cuda}.")


def _check_contract(native):
    expected = {"_NON_TRANSPOSE": 0, "_POINTER_MODE_HOST": 0, "_INDEX_BASE_ZERO": 0,
                "_ORDER_ROW": 2, "_CSR_ALG3": 12}
    if (any(getattr(native, key, None) != value for key, value in expected.items())
            or native._SUPPORTED_VERSIONS != {(12, 5, 7), (12, 5, 8)}
            or native._INDEX_TYPES != {native.torch.int32: 2, native.torch.int64: 3}
            or native._VALUE_TYPES != {native.torch.float32: (0, ct.c_float),
                                      native.torch.float64: (1, ct.c_double)}):
        raise RuntimeError("The frozen cuSPARSE enum/type contract does not match this adapter.")


def _windows_library_class(native):
    class WindowsCuda13Library(native._Library):
        _tropo_windows_adapter = ADAPTER_ID

        def __init__(self):
            _check_runtime(native)
            self.path = discover_windows_library(native.torch.__file__)
            self.dll_directory = os.add_dll_directory(str(self.path.parent))
            try:
                # Restrict dependency lookup to the DLL's directory, registered
                # package directories and System32; never the current directory.
                self.dll = ct.WinDLL(str(self.path), winmode=0x100 | 0x1000)
                actual_path = _loaded_module_path(self.dll)
                if actual_path != self.path:
                    raise RuntimeError(f"Windows loaded {actual_path}, expected {self.path}. "
                                       "Use a fresh process without foreign CUDA DLLs.")
                for name, (arguments, result) in _signatures().items():
                    self._bind(name, arguments, result)
                values = []
                for property_id in (0, 1, 2):
                    value = ct.c_int()
                    self.call("cusparseGetProperty", property_id, ct.byref(value))
                    values.append(value.value)
                self.version = tuple(values)
                if self.version not in SUPPORTED_VERSIONS:
                    raise RuntimeError(f"Unsupported cuSPARSE version {self.version}: {self.path}. "
                                       "Covered CUDA13.0 libraries are 12.6.2 and 12.6.3.")
            except (OSError, AttributeError) as error:
                self.dll_directory.close()
                raise RuntimeError("The bundled cuSPARSE CUDA13 DLL or required generic C API "
                                   "could not be loaded; inspect the wheel and its dependencies.") from error
            except Exception:
                self.dll_directory.close()
                raise

    return WindowsCuda13Library


def install():
    """Install once before native use, without loading a DLL or running a kernel."""
    if sys.platform != "win32":
        raise RuntimeError("The validated native backend supports Windows only.")
    # Prevent accidental imports from the outer research repository.
    for name in ("troponet", "troponet.sparse", "troponet.sparse.cusparse_spmm"):
        module = sys.modules.get(name)
        paths = ([module.__file__] if getattr(module, "__file__", None)
                 else list(getattr(module, "__path__", [])))
        if any(not Path(path).resolve().is_relative_to(ENGINE.resolve()) for path in paths):
            raise RuntimeError("An external research module was imported; start a fresh packaged worker.")
    native = import_module("troponet.sparse.cusparse_spmm")
    if not Path(native.__file__).resolve().is_relative_to(ENGINE.resolve()):
        raise RuntimeError("The native numerical engine is outside this standalone package.")
    _check_runtime(native)
    _check_contract(native)
    with native._LIBRARY_LOCK:
        installed = getattr(native._Library, "_tropo_windows_adapter", None) == ADAPTER_ID
        if native._LIBRARY is not None and not installed:
            raise RuntimeError("Install the CUDA13 adapter before native library initialization.")
        if not installed:
            native._Library = _windows_library_class(native)
    return {"platform": "win32", "installed": True, "adapter": ADAPTER_ID,
            "loader": "WinDLL_torch_bundled_only", "torch_cuda": CUDA_VERSION,
            "torch_version": TORCH_VERSION, "supported_versions": [list(v) for v in sorted(SUPPORTED_VERSIONS)],
            "algorithm": "CSR_ALG3", "numerical_engine_unchanged": True,
            "abi_source": ABI_SOURCE, "version_sources": VERSION_SOURCES,
            "csr_alg3_bitwise_determinism_guaranteed": False,
            "known_issue": "NVIDIA CUDA13.0 release notes list CSR_ALG3 non-determinism.",
            "backend_execution_tested": False}
