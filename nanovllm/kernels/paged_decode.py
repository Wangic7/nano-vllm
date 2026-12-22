"""Single-token paged GQA attention, compiled on first use by NVRTC.

No nvcc, host C++ compiler or PyTorch C++ ABI dependency. Only the CUDA
driver and the matching NVRTC library (bundled in CUDA PyTorch wheels)
are needed. Warm up each device/dtype before timing or graph capture.
"""

import ctypes as ct
from functools import cache
from importlib.util import find_spec
from math import isfinite
from pathlib import Path

import torch


def _nvrtc():
    major = torch.version.cuda.split(".")[0]
    soname = f"libnvrtc.so.{major}"
    try:
        return ct.CDLL(soname)
    except OSError:
        # pip may install CUDA shared objects outside the linker search path.
        try:
            spec = find_spec("nvidia.cuda_nvrtc")
        except ModuleNotFoundError:
            spec = None
        if spec:
            for root in spec.submodule_search_locations or ():
                path = Path(root) / "lib" / soname
                if path.exists():
                    return ct.CDLL(str(path))
        raise RuntimeError(f"Cannot load {soname}. Install the NVRTC library for CUDA {major}.") from None


def _check(code, operation):
    if code != 0:
        raise RuntimeError(f"{operation} failed with CUDA error {code}")


def _compile(arch, bf16):
    rtc = _nvrtc()
    source = Path(__file__).with_suffix(".cu").read_bytes()
    program = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(program), source, b"paged_decode.cu", 0, None, None),
           "nvrtcCreateProgram")
    try:
        options = (ct.c_char_p * 3)(
            b"--std=c++17", f"--gpu-architecture=sm_{arch}".encode(),
            f"-DUSE_BF16={int(bf16)}".encode(),
        )
        size = ct.c_size_t()
        status = rtc.nvrtcCompileProgram(program, len(options), options)
        if status:
            _check(rtc.nvrtcGetProgramLogSize(program, ct.byref(size)), "nvrtcGetProgramLogSize")
            log = ct.create_string_buffer(size.value)
            _check(rtc.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
            raise RuntimeError(f"NVRTC error {status}: {log.value.decode(errors='replace')}")
        _check(rtc.nvrtcGetCUBINSize(program, ct.byref(size)), "nvrtcGetCUBINSize")
        binary = ct.create_string_buffer(size.value)
        _check(rtc.nvrtcGetCUBIN(program, binary), "nvrtcGetCUBIN")
        return binary
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(program))


@cache
def _kernels(device, dtype):
    major, minor = torch.cuda.get_device_capability(device)
    arch = major * 10 + minor
    bf16 = dtype == torch.bfloat16
    if arch < 75 or (bf16 and arch < 80):
        raise ValueError("paged_decode requires sm75+ for FP16 and sm80+ for BF16")
    driver = ct.CDLL("libcuda.so.1")
    module = ct.c_void_p()
    _check(driver.cuModuleLoadData(ct.byref(module), _compile(arch, bf16)), "cuModuleLoadData")

    def resolve(name):
        func = ct.c_void_p()
        _check(driver.cuModuleGetFunction(ct.byref(func), module, name), "cuModuleGetFunction")
        return func

    return driver, (resolve(b"paged_gqa"), resolve(b"paged_gqa_pair")), resolve(b"merge_splits")


def _launch(driver, func, rows, splits, threads, stream, *args):
    params = (ct.c_void_p * len(args))(*(ct.addressof(x) for x in args))
    _check(driver.cuLaunchKernel(func, rows, splits, 1, threads, 1, 1, 0,
                                ct.c_void_p(stream), params, None), "cuLaunchKernel")


def paged_decode(q, k_cache, v_cache, context_lens, block_tables, scale, splits=1, *, q_per_cta=1):
    """Decode q[B,Hq,128] over KV pages [blocks,256,Hkv,128] on the current stream.

    q_per_cta=2 shares K/V loads across adjacent Q heads in the same KV group.
    Each length includes the current token, already stored in the cache.
    Empty rows return zero. Padding beyond the active length is ignored.
    Invalid active page IDs or lengths produce NaN rows without a CPU sync.
    This forward-only inference operation returns the same shape/dtype as q.
    """
    tensors = (q, k_cache, v_cache, context_lens, block_tables)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("q, KV caches, lengths and block tables must be tensors")
    if not q.is_cuda or any(t.device != q.device for t in tensors[1:]):
        raise ValueError("all inputs must be on the same CUDA device")
    if not all(t.is_contiguous() for t in tensors):
        raise ValueError("all inputs must be contiguous")
    if q.dtype not in (torch.float16, torch.bfloat16) or k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise TypeError("q, k_cache and v_cache must all have the same FP16 or BF16 dtype")
    if context_lens.dtype != torch.int32 or block_tables.dtype != torch.int32:
        raise TypeError("context_lens and block_tables must have dtype int32")
    if q.ndim != 3 or q.shape[2] != 128 or k_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        raise ValueError("expected q[B,Hq,128] and matching rank-4 KV caches")
    batch, heads, _ = q.shape
    blocks, page_size, kv_heads, dim = k_cache.shape
    if page_size != 256 or dim != 128 or min(batch, heads, blocks, kv_heads) < 1 or heads % kv_heads:
        raise ValueError("expected nonempty [blocks,256,Hkv,128] caches and Hq divisible by Hkv")
    if context_lens.shape != (batch,) or block_tables.ndim != 2 or block_tables.shape[0] != batch:
        raise ValueError("expected context_lens[B] and block_tables[B,max_pages]")
    width = block_tables.shape[1]
    if not width or max(width, blocks, batch * heads) >= 2**31:
        raise ValueError("invalid grid or page table dimensions")
    if type(q_per_cta) is not int or q_per_cta not in (1, 2) or (heads // kv_heads) % q_per_cta:
        raise ValueError("q_per_cta must be 1 or 2 and divide the number of Q heads per KV head")
    if type(splits) is not int or splits not in (1, 2, 4, 8):
        raise ValueError("splits must be one of 1, 2, 4, 8")
    if type(scale) not in (int, float) or not 0 < scale or not isfinite(ct.c_float(scale).value):
        raise ValueError("scale must be a positive finite float32 number")
    if any(t.data_ptr() % 16 for t in tensors[:3]):
        raise ValueError("q and KV cache storage must be 16-byte aligned")

    with torch.cuda.device(q.device):
        driver, decode, merge = _kernels(q.device, q.dtype)
        stream = torch.cuda.current_stream().cuda_stream
        out = torch.empty_like(q)
        rows = batch * heads
        # FP32 (max, exp sum, 128 weighted values) per partition.
        partial = torch.empty((rows, splits, 130), device=q.device, dtype=torch.float32) if splits > 1 else None
        state = ct.c_void_p(partial.data_ptr() if partial is not None else 0)
        result = ct.c_void_p(out.data_ptr())
        _launch(driver, decode[q_per_cta - 1], rows // q_per_cta, splits, 256, stream,
                *(ct.c_void_p(t.data_ptr()) for t in tensors), result, state,
                ct.c_int(heads), ct.c_int(kv_heads), ct.c_int(blocks), ct.c_int(width), ct.c_float(scale))
        if splits > 1:
            _launch(driver, merge, rows, 1, 128, stream, state, result, ct.c_int(splits))
        return out
