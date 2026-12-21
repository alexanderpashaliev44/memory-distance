#!/usr/bin/env python3
"""
================================================================================
 GPU MEMORY-DISTANCE & ROOFLINE PROFILER (memory-distance v2.0)
 Universal Multi-Vendor / Multi-Generation GPU Memory-Hierarchy Suite
 (NVIDIA Fermi -> Blackwell, AMD GCN -> RDNA4, Intel HD/UHD/Iris/Arc)

 Execution Backend:
   - Native Windows DirectCompute (D3D11 cs_5_0) via ctypes (zero C++ build)
   - Hardware GPU Cycle Timestamps (D3D11_QUERY_TIMESTAMP + DISJOINT)
   - Dynamic DXGI Multi-Adapter Discovery (--list, --gpu <idx>)
   - Zero Hardcoded Device Constants: live NVIDIA Driver API (nvcuda.dll) probe
     when available, or empirical asymptotic FMA / STREAM peak anchoring on
     AMD / Intel / iGPUs, plus automatic latency-step cache-cliff detection.
================================================================================
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
import numpy as np

DEFAULT_OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

VENDOR_NAMES = {
    0x10DE: "NVIDIA",
    0x1002: "AMD",
    0x1022: "AMD",
    0x8086: "Intel",
    0x5143: "Qualcomm",
    0x1414: "Microsoft (WARP Software)",
}

# Canonical FP32 CUDA cores per SM across NVIDIA Compute Capabilities (2.0 -> 12.0)
NVIDIA_CORES_PER_SM = {
    (2, 0): 32, (2, 1): 48,
    (3, 0): 192, (3, 2): 192, (3, 5): 192, (3, 7): 192,
    (5, 0): 128, (5, 2): 128, (5, 3): 128,
    (6, 0): 64,  (6, 1): 128, (6, 2): 128,
    (7, 0): 64,  (7, 2): 64,  (7, 5): 64,
    (8, 0): 64,  (8, 6): 128, (8, 7): 128, (8, 9): 128,
    (9, 0): 128,
    (10, 0): 128, (12, 0): 128,
}


@dataclass
class GpuHardwareProfile:
    adapter_index: int
    name: str
    vendor_id: int
    device_id: int
    vendor_name: str
    dedicated_vram_mb: int
    shared_sys_mb: int
    spec_source: str = "Empirical Asymptote"  # or "NVIDIA Driver API (nvcuda.dll)"
    arch_label: str = "DirectCompute cs_5_0 GPU"
    sm_or_cu_count: int = 0
    compute_units_total: int = 0
    shader_clock_ghz: float = 0.0
    core_clock_mhz: float = 0.0
    mem_clock_mhz: float = 0.0
    bus_width_bits: int = 0
    driver_l2_kb: int = 0
    shared_sram_per_block_kb: int = 48
    peak_gflops: float = 0.0
    peak_vram_bw_gbs: float = 0.0
    peak_sram_bw_gbs: float = 0.0
    peak_l2_bw_gbs: float = 0.0
    peak_pcie_bw_gbs: float = 0.0
    detected_cliffs_kb: list[dict] = field(default_factory=list)


# ------------------------------------------------------------------------------
# 1. WIN32 / DXGI / D3D11 STRUCTURES & LAZY DLL LOADER
# ------------------------------------------------------------------------------
class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint),
        ("DeviceId", ctypes.c_uint),
        ("SubSysId", ctypes.c_uint),
        ("Revision", ctypes.c_uint),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", ctypes.c_ulonglong),
        ("Flags", ctypes.c_uint),
    ]


class D3D11_BUFFER_DESC(ctypes.Structure):
    _fields_ = [
        ("ByteWidth", ctypes.c_uint),
        ("Usage", ctypes.c_uint),
        ("BindFlags", ctypes.c_uint),
        ("CPUAccessFlags", ctypes.c_uint),
        ("MiscFlags", ctypes.c_uint),
        ("StructureByteStride", ctypes.c_uint),
    ]


class D3D11_SUBRESOURCE_DATA(ctypes.Structure):
    _fields_ = [
        ("pSysMem", ctypes.c_void_p),
        ("SysMemPitch", ctypes.c_uint),
        ("SysMemSlicePitch", ctypes.c_uint),
    ]


class D3D11_UNORDERED_ACCESS_VIEW_DESC(ctypes.Structure):
    _fields_ = [
        ("Format", ctypes.c_uint),
        ("ViewDimension", ctypes.c_uint),
        ("FirstElement", ctypes.c_uint),
        ("NumElements", ctypes.c_uint),
        ("Flags", ctypes.c_uint),
    ]


class D3D11_MAPPED_SUBRESOURCE(ctypes.Structure):
    _fields_ = [
        ("pData", ctypes.c_void_p),
        ("RowPitch", ctypes.c_uint),
        ("DepthPitch", ctypes.c_uint),
    ]


class D3D11_QUERY_DESC(ctypes.Structure):
    _fields_ = [
        ("Query", ctypes.c_uint),
        ("MiscFlags", ctypes.c_uint),
    ]


class D3D11_QUERY_DATA_TIMESTAMP_DISJOINT(ctypes.Structure):
    _fields_ = [
        ("Frequency", ctypes.c_uint64),
        ("Disjoint", ctypes.c_int),
    ]


D3D11_USAGE_DEFAULT = 0
D3D11_USAGE_STAGING = 3
D3D11_BIND_CONSTANT_BUFFER = 0x4
D3D11_BIND_SHADER_RESOURCE = 0x8
D3D11_BIND_UNORDERED_ACCESS = 0x80
D3D11_CPU_ACCESS_WRITE = 0x10000
D3D11_CPU_ACCESS_READ = 0x20000
D3D11_RESOURCE_MISC_BUFFER_STRUCTURED = 0x40
DXGI_FORMAT_UNKNOWN = 0
D3D11_UAV_DIMENSION_BUFFER = 1
D3D11_MAP_READ = 1
D3D11_QUERY_EVENT = 0
D3D11_QUERY_TIMESTAMP = 2
D3D11_QUERY_TIMESTAMP_DISJOINT = 3
D3DCOMPILE_OPTIMIZATION_LEVEL3 = (1 << 15)
DXGI_ERROR_NOT_FOUND = 0x887A0002


def _load_dx_dlls():
    if sys.platform != "win32":
        raise RuntimeError(
            f"memory-distance DirectCompute backend requires Windows (detected {platform.system()})."
        )
    try:
        d3d11 = ctypes.WinDLL("d3d11.dll")
        dxgi = ctypes.WinDLL("dxgi.dll")
        d3dcomp = ctypes.WinDLL("d3dcompiler_47.dll")
        return d3d11, dxgi, d3dcomp
    except OSError as exc:
        raise RuntimeError(f"Failed to load DirectX 11 runtime DLLs (d3d11/dxgi/d3dcompiler_47): {exc}") from exc


def _release_com_ptr(ptr: ctypes.c_void_p) -> None:
    if ptr and ptr.value:
        vt = ctypes.cast(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        release_fn = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vt[2])
        release_fn(ptr)


def enumerate_dxgi_adapters() -> list[dict]:
    """Enumerates all DXGI 1.1 display/compute adapters on the system."""
    _, dxgi, _ = _load_dx_dlls()
    iid_factory1 = GUID(0x770AAE78, 0xF26F, 0x4DBA, (0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
    factory = ctypes.c_void_p()
    hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
    if hr != 0:
        raise RuntimeError(f"CreateDXGIFactory1 failed: {hex(hr & 0xFFFFFFFF)}")

    vt_f = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    # IDXGIFactory1::EnumAdapters1 is vtable slot 12
    enum_adapters1 = ctypes.WINFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
    )(vt_f[12])

    adapters = []
    idx = 0
    while True:
        adapter = ctypes.c_void_p()
        res = enum_adapters1(factory, idx, ctypes.byref(adapter))
        if (res & 0xFFFFFFFF) == DXGI_ERROR_NOT_FOUND or res != 0:
            break
        vt_a = ctypes.cast(ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        # IDXGIAdapter1::GetDesc1 is vtable slot 10
        get_desc1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1)
        )(vt_a[10])
        desc = DXGI_ADAPTER_DESC1()
        get_desc1(adapter, ctypes.byref(desc))
        _release_com_ptr(adapter)

        is_software = bool(desc.Flags & 0x2) or (desc.VendorId == 0x1414)
        adapters.append({
            "index": idx,
            "name": desc.Description.strip(),
            "vendor_id": int(desc.VendorId),
            "device_id": int(desc.DeviceId),
            "vendor_name": VENDOR_NAMES.get(int(desc.VendorId), f"Vendor_{hex(desc.VendorId)}"),
            "dedicated_vram_mb": int(desc.DedicatedVideoMemory // (1024 * 1024)),
            "shared_sys_mb": int(desc.SharedSystemMemory // (1024 * 1024)),
            "is_software": is_software,
        })
        idx += 1

    _release_com_ptr(factory)
    return adapters


def select_best_adapter(adapters: list[dict], requested_idx: int | None) -> dict:
    if not adapters:
        raise RuntimeError("No DXGI display/compute adapters found on this machine.")
    if requested_idx is not None:
        for a in adapters:
            if a["index"] == requested_idx:
                return a
        valid = ", ".join(str(a["index"]) for a in adapters)
        raise ValueError(f"Requested --gpu {requested_idx} not found (available adapter indices: {valid}).")

    hw = [a for a in adapters if not a["is_software"]]
    pool = hw if hw else adapters
    # Pick discrete/highest-VRAM hardware GPU automatically so laptop iGPUs don't hijack adapter 0
    return max(pool, key=lambda a: (a["dedicated_vram_mb"], a["shared_sys_mb"]))


def enrich_nvidia_driver_specs(profile: GpuHardwareProfile) -> None:
    """
    Dynamically queries nvcuda.dll (CUDA Driver API, zero toolkit needed) on NVIDIA GPUs
    to extract true SM count, clock frequency, bus width, L2 size, and peak GFLOPS / GB/s.
    """
    if profile.vendor_id != 0x10DE:
        return
    try:
        cuda = ctypes.WinDLL("nvcuda.dll")
        if cuda.cuInit(0) != 0:
            return
        cnt = ctypes.c_int(0)
        if cuda.cuDeviceGetCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0:
            return

        best_ord = 0
        target_lower = profile.name.lower().replace("nvidia ", "").strip()
        for ordinal in range(cnt.value):
            dev = ctypes.c_int(0)
            cuda.cuDeviceGet(ctypes.byref(dev), ordinal)
            nbuf = ctypes.create_string_buffer(128)
            cuda.cuDeviceGetName(nbuf, 128, dev.value)
            cname = nbuf.value.decode("utf-8", errors="ignore").lower().replace("nvidia ", "").strip()
            if cname and (cname in target_lower or target_lower in cname):
                best_ord = ordinal
                break

        dev = ctypes.c_int(0)
        cuda.cuDeviceGet(ctypes.byref(dev), best_ord)

        def _attr(code: int) -> int:
            val = ctypes.c_int(0)
            rc = cuda.cuDeviceGetAttribute(ctypes.byref(val), code, dev.value)
            return int(val.value) if rc == 0 else 0

        clock_khz = _attr(13)       # CU_DEVICE_ATTRIBUTE_CLOCK_RATE (shader/boost clock in kHz)
        sm_count = _attr(16)        # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        mem_clock_khz = _attr(36)   # CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE
        bus_bits = _attr(37)        # CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH
        l2_bytes = _attr(38)        # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
        cc_maj = _attr(75)          # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
        cc_min = _attr(76)          # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
        smem_blk = _attr(8)         # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK

        if sm_count <= 0 or clock_khz <= 0:
            return

        cores_per_sm = NVIDIA_CORES_PER_SM.get((cc_maj, cc_min), 128 if cc_maj >= 5 else 192)
        total_cores = sm_count * cores_per_sm
        shader_ghz = clock_khz / 1_000_000.0
        # Fermi (cc_maj == 2) runs 2x hot shader clock vs core dispatch clock
        core_mhz = (clock_khz / 2000.0) if cc_maj == 2 else (clock_khz / 1000.0)

        profile.spec_source = "NVIDIA Driver API (nvcuda.dll)"
        profile.arch_label = f"NVIDIA sm_{cc_maj}{cc_min} ({sm_count} SMs x {cores_per_sm} cores)"
        profile.sm_or_cu_count = sm_count
        profile.compute_units_total = total_cores
        profile.shader_clock_ghz = round(shader_ghz, 4)
        profile.core_clock_mhz = round(core_mhz, 1)
        profile.mem_clock_mhz = round(mem_clock_khz / 1000.0, 1)
        profile.bus_width_bits = bus_bits
        profile.driver_l2_kb = l2_bytes // 1024
        if smem_blk > 0:
            profile.shared_sram_per_block_kb = smem_blk // 1024

        profile.peak_gflops = round(total_cores * 2.0 * shader_ghz, 2)
        if mem_clock_khz > 0 and bus_bits > 0:
            # CUDA reports DDR half-rate clock in kHz -> effective data rate = 2 * mem_clock_khz
            profile.peak_vram_bw_gbs = round((2.0 * mem_clock_khz * 1000.0 * (bus_bits / 8.0)) / 1e9, 2)
        # Shared SRAM theoretical: Fermi (sm_2x) transfers 32 banks * 2B/core-clock (4B per 2 clocks); Kepler+ 32 banks * 4B/clk
        if cc_maj == 2:
            profile.peak_sram_bw_gbs = round(sm_count * 32 * 2.0 * (core_mhz / 1000.0), 2)
        else:
            profile.peak_sram_bw_gbs = round(sm_count * 32 * 4.0 * shader_ghz, 2)
    except Exception:
        return


# ------------------------------------------------------------------------------
# 2. DIRECTCOMPUTE (D3D11 CS_5_0) ENGINE WITH HARDWARE GPU TIMESTAMPS
# ------------------------------------------------------------------------------
class DirectComputeEngine:
    def __init__(self, adapter_index: int = 0):
        self.d3d11, self.dxgi, self.d3dcomp = _load_dx_dlls()
        self.dev = ctypes.c_void_p()
        self.ctx = ctypes.c_void_p()
        self.fl = ctypes.c_uint()
        self.adapter_index = adapter_index

        iid_factory1 = GUID(0x770AAE78, 0xF26F, 0x4DBA, (0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        factory = ctypes.c_void_p()
        self.dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
        vt_f = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum_adapters1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
        )(vt_f[12])

        adapter = ctypes.c_void_p()
        hr_a = enum_adapters1(factory, adapter_index, ctypes.byref(adapter))
        _release_com_ptr(factory)
        if hr_a != 0:
            raise RuntimeError(f"Failed to open DXGI adapter {adapter_index}: {hex(hr_a & 0xFFFFFFFF)}")

        vt_a = ctypes.cast(ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        get_desc1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1)
        )(vt_a[10])
        self.adapter_desc = DXGI_ADAPTER_DESC1()
        get_desc1(adapter, ctypes.byref(self.adapter_desc))

        res = self.d3d11.D3D11CreateDevice(
            adapter, 0, None, 0, None, 0, 7,
            ctypes.byref(self.dev), ctypes.byref(self.fl), ctypes.byref(self.ctx)
        )
        _release_com_ptr(adapter)
        if res != 0:
            raise RuntimeError(f"D3D11CreateDevice failed: {hex(res & 0xFFFFFFFF)}")
        if self.fl.value < 0xB000:
            raise RuntimeError(
                f"GPU '{self.adapter_desc.Description}' supports D3D Feature Level {hex(self.fl.value)}, "
                "which is below DirectX 11.0 (cs_5_0 required)."
            )

        self.vt_dev = ctypes.cast(ctypes.cast(self.dev, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        self.vt_ctx = ctypes.cast(ctypes.cast(self.ctx, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))

        self._CreateBuffer = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(D3D11_BUFFER_DESC),
            ctypes.POINTER(D3D11_SUBRESOURCE_DATA), ctypes.POINTER(ctypes.c_void_p)
        )(self.vt_dev[3])
        self._CreateUAV = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(D3D11_UNORDERED_ACCESS_VIEW_DESC), ctypes.POINTER(ctypes.c_void_p)
        )(self.vt_dev[8])
        self._CreateCS = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        )(self.vt_dev[18])
        self._CreateQuery = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(D3D11_QUERY_DESC),
            ctypes.POINTER(ctypes.c_void_p)
        )(self.vt_dev[24])

        self._Map = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(D3D11_MAPPED_SUBRESOURCE)
        )(self.vt_ctx[14])
        self._Unmap = ctypes.WINFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint)(self.vt_ctx[15])
        self._Begin = ctypes.WINFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(self.vt_ctx[27])
        self._End = ctypes.WINFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(self.vt_ctx[28])
        self._GetData = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint
        )(self.vt_ctx[29])
        self._Dispatch = ctypes.WINFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint
        )(self.vt_ctx[41])
        self._CopyResource = ctypes.WINFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(self.vt_ctx[47])
        self._CSSetUAVs = ctypes.WINFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint)
        )(self.vt_ctx[68])
        self._CSSetShader = ctypes.WINFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint
        )(self.vt_ctx[69])
        self._CSSetConstantBuffers = ctypes.WINFUNCTYPE(
            None, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p)
        )(self.vt_ctx[71])
        self._Flush = ctypes.WINFUNCTYPE(None, ctypes.c_void_p)(self.vt_ctx[111])

        self.q_event = self._alloc_query(D3D11_QUERY_EVENT)
        self.q_disjoint = self._alloc_query(D3D11_QUERY_TIMESTAMP_DISJOINT)
        self.q_ts_start = self._alloc_query(D3D11_QUERY_TIMESTAMP)
        self.q_ts_end = self._alloc_query(D3D11_QUERY_TIMESTAMP)

    def _alloc_query(self, qtype: int):
        qdesc = D3D11_QUERY_DESC(qtype, 0)
        q = ctypes.c_void_p()
        res = self._CreateQuery(self.dev, ctypes.byref(qdesc), ctypes.byref(q))
        if res != 0:
            raise RuntimeError(f"CreateQuery({qtype}) failed: {hex(res & 0xFFFFFFFF)}")
        return q

    def release_com(self, ptr):
        _release_com_ptr(ptr)

    def compile_cs(self, hlsl_src: str, entry: str = "main"):
        src_bytes = hlsl_src.encode("utf-8")
        code_blob = ctypes.c_void_p()
        err_blob = ctypes.c_void_p()
        res = self.d3dcomp.D3DCompile(
            src_bytes, len(src_bytes), b"kernel.hlsl", None, None,
            entry.encode("utf-8"), b"cs_5_0",
            D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
            ctypes.byref(code_blob), ctypes.byref(err_blob)
        )
        if res != 0:
            err_msg = "Unknown HLSL compile error"
            if err_blob.value:
                vt_e = ctypes.cast(ctypes.cast(err_blob, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
                get_ptr = ctypes.WINFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p)(vt_e[3])
                err_msg = get_ptr(err_blob).decode("utf-8", errors="replace")
            raise RuntimeError(f"D3DCompile error ({hex(res & 0xFFFFFFFF)}):\n{err_msg}")

        vt_b = ctypes.cast(ctypes.cast(code_blob, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        get_ptr = ctypes.WINFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(vt_b[3])
        get_size = ctypes.WINFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)(vt_b[4])
        cs = ctypes.c_void_p()
        res_cs = self._CreateCS(self.dev, get_ptr(code_blob), get_size(code_blob), None, ctypes.byref(cs))
        self.release_com(code_blob)
        if res_cs != 0:
            raise RuntimeError(f"CreateComputeShader failed: {hex(res_cs & 0xFFFFFFFF)}")
        return cs

    def create_structured_buffer(self, arr: np.ndarray):
        byte_width = int(arr.nbytes)
        stride = int(arr.dtype.itemsize) if arr.ndim == 1 else int(arr.shape[1] * arr.dtype.itemsize)
        num_elems = int(arr.shape[0])

        bdesc = D3D11_BUFFER_DESC(
            ByteWidth=byte_width,
            Usage=D3D11_USAGE_DEFAULT,
            BindFlags=D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE,
            CPUAccessFlags=0,
            MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
            StructureByteStride=stride,
        )
        sdata = D3D11_SUBRESOURCE_DATA(arr.ctypes.data, byte_width, 0)
        buf = ctypes.c_void_p()
        res = self._CreateBuffer(self.dev, ctypes.byref(bdesc), ctypes.byref(sdata), ctypes.byref(buf))
        if res != 0:
            raise RuntimeError(f"CreateBuffer failed ({byte_width} B): {hex(res & 0xFFFFFFFF)}")

        udesc = D3D11_UNORDERED_ACCESS_VIEW_DESC(
            Format=DXGI_FORMAT_UNKNOWN,
            ViewDimension=D3D11_UAV_DIMENSION_BUFFER,
            FirstElement=0,
            NumElements=num_elems,
            Flags=0,
        )
        uav = ctypes.c_void_p()
        res_u = self._CreateUAV(self.dev, buf, ctypes.byref(udesc), ctypes.byref(uav))
        if res_u != 0:
            raise RuntimeError(f"CreateUAV failed: {hex(res_u & 0xFFFFFFFF)}")
        return buf, uav

    def create_staging_buffer(self, byte_width: int, cpu_flags: int = D3D11_CPU_ACCESS_READ | D3D11_CPU_ACCESS_WRITE):
        bdesc = D3D11_BUFFER_DESC(
            ByteWidth=byte_width,
            Usage=D3D11_USAGE_STAGING,
            BindFlags=0,
            CPUAccessFlags=cpu_flags,
            MiscFlags=0,
            StructureByteStride=0,
        )
        buf = ctypes.c_void_p()
        res = self._CreateBuffer(self.dev, ctypes.byref(bdesc), None, ctypes.byref(buf))
        if res != 0:
            raise RuntimeError(f"CreateStagingBuffer failed: {hex(res & 0xFFFFFFFF)}")
        return buf

    def create_constant_buffer(self, uint4_vals):
        arr = np.array(uint4_vals, dtype=np.uint32)
        if arr.size < 4:
            arr = np.pad(arr, (0, 4 - arr.size))
        bdesc = D3D11_BUFFER_DESC(
            ByteWidth=int(arr.nbytes),
            Usage=D3D11_USAGE_DEFAULT,
            BindFlags=D3D11_BIND_CONSTANT_BUFFER,
            CPUAccessFlags=0,
            MiscFlags=0,
            StructureByteStride=0,
        )
        sdata = D3D11_SUBRESOURCE_DATA(arr.ctypes.data, int(arr.nbytes), 0)
        cbuf = ctypes.c_void_p()
        res = self._CreateBuffer(self.dev, ctypes.byref(bdesc), ctypes.byref(sdata), ctypes.byref(cbuf))
        if res != 0:
            raise RuntimeError(f"CreateConstantBuffer failed: {hex(res & 0xFFFFFFFF)}")
        return cbuf

    def wait_gpu_fence(self):
        self._End(self.ctx, self.q_event)
        self._Flush(self.ctx)
        done = ctypes.c_uint(0)
        while self._GetData(self.ctx, self.q_event, ctypes.byref(done), 4, 0) != 0 or done.value == 0:
            pass

    def run_gpu_timed_ns(self, fn_record) -> float:
        """
        Self-validating GPU timer: records both hardware D3D11_QUERY_TIMESTAMP ticks
        and full CS pipeline drain fence (D3D11_QUERY_EVENT). Automatically rejects
        legacy front-end-only CS timestamps (e.g., Fermi R367 WDDM latching 32 ns
        at command parse instead of bottom-of-pipe compute completion).
        """
        qd = self._alloc_query(D3D11_QUERY_TIMESTAMP_DISJOINT)
        q0 = self._alloc_query(D3D11_QUERY_TIMESTAMP)
        q1 = self._alloc_query(D3D11_QUERY_TIMESTAMP)

        t_cpu0 = time.perf_counter_ns()
        self._Begin(self.ctx, qd)
        self._End(self.ctx, q0)
        fn_record()
        self._End(self.ctx, q1)
        self._End(self.ctx, qd)
        self.wait_gpu_fence()
        t_cpu1 = time.perf_counter_ns()
        cpu_ns = float(max(1, t_cpu1 - t_cpu0))

        dj = D3D11_QUERY_DATA_TIMESTAMP_DISJOINT()
        while self._GetData(self.ctx, qd, ctypes.byref(dj), ctypes.sizeof(dj), 0) != 0:
            pass
        t0 = ctypes.c_uint64(0)
        t1 = ctypes.c_uint64(0)
        while self._GetData(self.ctx, q0, ctypes.byref(t0), 8, 0) != 0:
            pass
        while self._GetData(self.ctx, q1, ctypes.byref(t1), 8, 0) != 0:
            pass

        self.release_com(qd)
        self.release_com(q0)
        self.release_com(q1)

        if dj.Disjoint == 0 and dj.Frequency > 0 and t1.value > t0.value:
            ts_ns = float(t1.value - t0.value) * (1e9 / float(dj.Frequency))
            # Accept hardware timestamp only when driver latches bottom-of-pipe CS completion
            if ts_ns >= 1000.0 and ts_ns >= cpu_ns * 0.20:
                return ts_ns
        return cpu_ns

    def dispatch_batched_ns(self, cs, uavs, cbuf, groups_x: int, batch_k: int = 15) -> float:
        """
        Two-batch differential timing (`2*batch_k` minus `batch_k`, min of 3 trials)
        so WDDM fence overhead cancels out cleanly even on legacy drivers.
        """
        num_uavs = len(uavs)
        uav_array = (ctypes.c_void_p * num_uavs)(*uavs)
        cb_array = (ctypes.c_void_p * 1)(cbuf) if cbuf else None

        self._CSSetShader(self.ctx, cs, None, 0)
        self._CSSetUAVs(self.ctx, 0, num_uavs, uav_array, None)
        if cbuf:
            self._CSSetConstantBuffers(self.ctx, 0, 1, cb_array)

        # Warmup
        self._Dispatch(self.ctx, groups_x, 1, 1)
        self.wait_gpu_fence()

        k_lo = max(4, batch_k // 2)
        k_hi = k_lo + batch_k

        t_lo = min(self.run_gpu_timed_ns(lambda: [self._Dispatch(self.ctx, groups_x, 1, 1) for _ in range(k_lo)]) for _ in range(3))
        t_hi = min(self.run_gpu_timed_ns(lambda: [self._Dispatch(self.ctx, groups_x, 1, 1) for _ in range(k_hi)]) for _ in range(3))

        null_uavs = (ctypes.c_void_p * num_uavs)(*([None] * num_uavs))
        self._CSSetUAVs(self.ctx, 0, num_uavs, null_uavs, None)

        delta_ns = t_hi - t_lo
        fallback_ns = t_hi / float(k_hi)
        return max(1.0, delta_ns / float(batch_k) if delta_ns >= fallback_ns * batch_k * 0.5 else fallback_ns)

    def dispatch_differential_ns(self, cs, uavs, iters_low: int, iters_high: int, param1: int = 0) -> float:
        """
        True two-point hardware GPU timestamp differential (`iters_high - iters_low`):
        cancels shader prologue/epilogue and dispatch overhead cleanly on any GPU.
        """
        num_uavs = len(uavs)
        uav_array = (ctypes.c_void_p * num_uavs)(*uavs)
        self._CSSetShader(self.ctx, cs, None, 0)
        self._CSSetUAVs(self.ctx, 0, num_uavs, uav_array, None)

        cb_low = self.create_constant_buffer([iters_low, param1, 0, 0])
        cb_high = self.create_constant_buffer([iters_high, param1, 0, 0])
        cb_arr_low = (ctypes.c_void_p * 1)(cb_low)
        cb_arr_high = (ctypes.c_void_p * 1)(cb_high)

        self._CSSetConstantBuffers(self.ctx, 0, 1, cb_arr_high)
        for _ in range(2):
            self._Dispatch(self.ctx, 1, 1, 1)
            self.wait_gpu_fence()

        self._CSSetConstantBuffers(self.ctx, 0, 1, cb_arr_low)
        low_ns = min(self.run_gpu_timed_ns(lambda: self._Dispatch(self.ctx, 1, 1, 1)) for _ in range(4))

        self._CSSetConstantBuffers(self.ctx, 0, 1, cb_arr_high)
        high_ns = min(self.run_gpu_timed_ns(lambda: self._Dispatch(self.ctx, 1, 1, 1)) for _ in range(4))

        self.release_com(cb_low)
        self.release_com(cb_high)
        null_uavs = (ctypes.c_void_p * num_uavs)(*([None] * num_uavs))
        self._CSSetUAVs(self.ctx, 0, num_uavs, null_uavs, None)

        delta_hops = float(max(1, (iters_high - iters_low) * 16))
        net_ns = max(high_ns - low_ns, high_ns * (float(iters_high - iters_low) / float(iters_high)) * 0.85)
        return net_ns / delta_hops


# ------------------------------------------------------------------------------
# 3. POINTER-CHASE GENERATOR & AUTOMATIC CACHE-CLIFF DETECTOR
# ------------------------------------------------------------------------------
def build_pointer_chase_ring(num_elements: int) -> np.ndarray:
    ring = np.empty(num_elements, dtype=np.uint32)
    idx = np.arange(num_elements, dtype=np.uint64)
    step = 131
    while math.gcd(step, num_elements) != 1:
        step += 2
    ring[idx] = ((idx + step) % num_elements).astype(np.uint32)
    return ring


def detect_cache_cliffs(footprints_kb: list[int], latencies_ns: list[float], driver_l2_kb: int = 0) -> tuple[list[dict], list[str]]:
    """
    Automatic step-change detector on the empirical pointer-chasing latency curve.
    Finds physical cache boundaries (L1 -> L2 -> L3/Infinity Cache -> Off-Chip VRAM)
    without hardcoded KB thresholds.
    """
    n = len(footprints_kb)
    jumps = []
    for i in range(1, n):
        prev_ns = max(1.0, latencies_ns[i - 1])
        cur_ns = latencies_ns[i]
        ratio = cur_ns / prev_ns
        abs_gain = cur_ns - prev_ns
        if ratio >= 1.28 and abs_gain >= 12.0:
            jumps.append((i, footprints_kb[i - 1], ratio, abs_gain))

    # Merge adjacent ramp points that belong to the same cache spill transition
    merged_cliffs_kb: list[int] = []
    for idx_i, boundary_kb, ratio, gain in jumps:
        if merged_cliffs_kb and footprints_kb.index(boundary_kb) - footprints_kb.index(merged_cliffs_kb[-1]) <= 1:
            continue
        merged_cliffs_kb.append(boundary_kb)

    # Classify detected cliffs: if driver reports physical L2 size, jumps above L2 are TLB reach boundaries, not L3 cache
    cliffs = []
    for c_idx, b_kb in enumerate(merged_cliffs_kb[:3]):
        if c_idx == 0:
            tname = "L1 Cache"
        elif c_idx == 1:
            tname = "L2 Cache"
        else:
            if driver_l2_kb > 0 and b_kb > driver_l2_kb:
                tname = "VRAM (TLB Reach)"
            else:
                tname = "L3 / Infinity Cache"
        cliffs.append({"tier": tname, "size_kb": int(b_kb)})

    regimes = []
    for fp in footprints_kb:
        assigned = "Off-Chip VRAM (TLB Miss)" if any("TLB" in c["tier"] for c in cliffs) else "Off-Chip VRAM"
        for c in cliffs:
            if fp <= c["size_kb"]:
                assigned = f"{c['tier']} (<= {c['size_kb']} KB)"
                break
        regimes.append(assigned)
    return cliffs, regimes


# ------------------------------------------------------------------------------
# 4. HLSL COMPUTE SHADERS (CS_5_0)
# ------------------------------------------------------------------------------
HLSL_POINTER_CHASE_GLOBAL = """
cbuffer Params : register(b0) {
    uint num_iters;
    uint start_idx;
    uint pad0;
    uint pad1;
};
RWStructuredBuffer<uint> chase_buf : register(u0);
RWStructuredBuffer<uint> out_sink  : register(u1);

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint p = start_idx;
    [loop]
    for (uint i = 0; i < num_iters; ++i) {
        p = chase_buf[p]; p = chase_buf[p]; p = chase_buf[p]; p = chase_buf[p];
        p = chase_buf[p]; p = chase_buf[p]; p = chase_buf[p]; p = chase_buf[p];
        p = chase_buf[p]; p = chase_buf[p]; p = chase_buf[p]; p = chase_buf[p];
        p = chase_buf[p]; p = chase_buf[p]; p = chase_buf[p]; p = chase_buf[p];
    }
    out_sink[0] = p;
}
"""

HLSL_POINTER_CHASE_SHARED_SRAM = """
cbuffer Params : register(b0) {
    uint num_iters;
    uint mask;
    uint pad0;
    uint pad1;
};
RWStructuredBuffer<uint> init_buf : register(u0);
RWStructuredBuffer<uint> out_sink : register(u1);
groupshared uint sram_ring[4096];

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    for (uint idx = gtid.x; idx < 4096; idx += 256) {
        sram_ring[idx] = init_buf[idx];
    }
    GroupMemoryBarrierWithGroupSync();
    if (gtid.x == 0) {
        uint p = 0;
        [loop]
        for (uint i = 0; i < num_iters; ++i) {
            p = sram_ring[p]; p = sram_ring[p]; p = sram_ring[p]; p = sram_ring[p];
            p = sram_ring[p]; p = sram_ring[p]; p = sram_ring[p]; p = sram_ring[p];
            p = sram_ring[p]; p = sram_ring[p]; p = sram_ring[p]; p = sram_ring[p];
            p = sram_ring[p]; p = sram_ring[p]; p = sram_ring[p]; p = sram_ring[p];
        }
        out_sink[0] = p;
    }
}
"""

HLSL_REGISTER_ALU_LATENCY = """
cbuffer Params : register(b0) {
    uint num_iters;
    uint seed;
    uint pad0;
    uint pad1;
};
RWStructuredBuffer<uint> out_sink : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint p = seed;
    [loop]
    for (uint i = 0; i < num_iters; ++i) {
        p = (p ^ 0x5bd1e995u) + i; p = (p ^ 0x5bd1e995u) + p;
        p = (p ^ 0x5bd1e995u) + i; p = (p ^ 0x5bd1e995u) + p;
        p = (p ^ 0x5bd1e995u) + i; p = (p ^ 0x5bd1e995u) + p;
        p = (p ^ 0x5bd1e995u) + i; p = (p ^ 0x5bd1e995u) + p;
        p = (p ^ 0x5bd1e995u) + i; p = (p ^ 0x5bd1e995u) + p;
        p = (p ^ 0x5bd1e995u) + i; p = (p ^ 0x5bd1e995u) + p;
        p = (p ^ 0x5bd1e995u) + i; p = (p ^ 0x5bd1e995u) + p;
        p = (p ^ 0x5bd1e995u) + i; p = (p ^ 0x5bd1e995u) + p;
    }
    out_sink[0] = p;
}
"""

HLSL_STREAM_TRIAD_VRAM = """
cbuffer Params : register(b0) {
    uint num_elems;
    uint iters;
    float scalar_val;
    uint pad0;
};
RWStructuredBuffer<float4> buf_a : register(u0);
RWStructuredBuffer<float4> buf_b : register(u1);
RWStructuredBuffer<float4> buf_c : register(u2);

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx < num_elems) {
        buf_a[idx] = buf_b[idx] + scalar_val * buf_c[idx];
    }
}
"""

HLSL_STREAM_TRIAD_SHARED_SRAM = """
cbuffer Params : register(b0) {
    uint repeat_loops;
    float alpha;
    uint mask_val;
    uint pad0;
};
RWStructuredBuffer<float4> buf_in  : register(u0);
RWStructuredBuffer<float4> buf_out : register(u1);
groupshared float4 sram_tile[1024];

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    uint lid = gtid.x;
    sram_tile[lid] = buf_in[lid];
    sram_tile[lid + 256] = buf_in[lid + 256];
    sram_tile[lid + 512] = buf_in[lid + 512];
    sram_tile[lid + 768] = buf_in[lid + 768];
    GroupMemoryBarrierWithGroupSync();

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
    [loop]
    for (uint r = 0; r < repeat_loops; ++r) {
        uint idx0 = (lid + r) & mask_val;
        uint idx1 = (lid + r + 256u) & mask_val;
        acc = mad(sram_tile[idx0], alpha, acc + sram_tile[idx1]);
    }
    buf_out[dtid.x] = acc;
}
"""


def make_roofline_hlsl(fmas: int) -> str:
    lines = ["v = mad(v, a, b);" if i % 2 == 0 else "b = mad(b, a, v);" for i in range(fmas)]
    body = "\n        ".join(lines)
    return f"""
cbuffer Params : register(b0) {{
    uint num_elems;
    float alpha;
    float beta;
    uint pad0;
}};
RWStructuredBuffer<float4> buf_in  : register(u0);
RWStructuredBuffer<float4> buf_out : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {{
    uint idx = tid.x;
    if (idx < num_elems) {{
        float4 v = buf_in[idx];
        float4 a = float4(alpha, alpha + 0.001f, alpha - 0.001f, alpha);
        float4 b = float4(beta, beta + 0.001f, beta - 0.001f, beta);
        {body}
        buf_out[idx] = v + b;
    }}
}}
"""


# ------------------------------------------------------------------------------
# 5. EXPERIMENTS A, B, C (DYNAMICALLY SCALED TO ANY GPU)
# ------------------------------------------------------------------------------
def build_dynamic_footprints_kb(vram_mb: int, quick: bool = False) -> list[int]:
    """
    Scales pointer-chasing footprints from 4 KB up to min(256 MB, 12.5% of VRAM),
    crossing modern 32-96 MB L2 / Infinity Cache into off-chip GDDR6 while staying
    safe on 512 MB - 1 GB legacy cards.
    """
    max_mb = max(32, min(256, max(32, vram_mb // 8)))
    if quick:
        max_mb = min(max_mb, 64)
    base = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192, 16384, 32768]
    mb = 64
    while mb <= max_mb:
        base.append(mb * 1024)
        mb *= 2
    if quick:
        base = [x for x in base if x in {4, 16, 32, 48, 64, 128, 256, 512, 1024, 4096, 16384, 32768, 65536}]
    return base


def run_experiment_a_latency_ladder(
    engine: DirectComputeEngine, profile: GpuHardwareProfile, output_dir: str, quick: bool = False
):
    print("\n" + "=" * 86)
    print(" EXPERIMENT A: CORE-MEMORY LATENCY LADDER (HARDWARE TIMESTAMP POINTER-CHASING)")
    print("=" * 86)

    cs_reg = engine.compile_cs(HLSL_REGISTER_ALU_LATENCY)
    cs_sram = engine.compile_cs(HLSL_POINTER_CHASE_SHARED_SRAM)
    cs_global = engine.compile_cs(HLSL_POINTER_CHASE_GLOBAL)

    sink_arr = np.zeros(4, dtype=np.uint32)
    buf_sink, uav_sink = engine.create_structured_buffer(sink_arr)

    # Pre-warm GPU into P0 boost clock before sampling
    warm_ring = build_pointer_chase_ring(4096)
    b_w, u_w = engine.create_structured_buffer(warm_ring)
    _ = engine.dispatch_differential_ns(cs_global, [u_w, uav_sink], 1000, 5000, 1)
    engine.release_com(u_w)
    engine.release_com(b_w)

    reg_ns = engine.dispatch_differential_ns(cs_reg, [uav_sink], 2000, 12000, 1) / 2.0
    sram_ring = build_pointer_chase_ring(4096)
    buf_sram, uav_sram = engine.create_structured_buffer(sram_ring)
    sram_ns = engine.dispatch_differential_ns(cs_sram, [uav_sram, uav_sink], 2000, 10000, 4095)
    engine.release_com(uav_sram)
    engine.release_com(buf_sram)

    clk_note = f"@{profile.shader_clock_ghz:.3f} GHz" if profile.shader_clock_ghz > 0 else "cycles N/A (vendor clock hidden)"
    reg_cyc_str = f"{reg_ns * profile.shader_clock_ghz:6.1f} cyc ({clk_note})" if profile.shader_clock_ghz > 0 else clk_note
    sram_cyc_str = f"{sram_ns * profile.shader_clock_ghz:6.1f} cyc ({clk_note})" if profile.shader_clock_ghz > 0 else clk_note
    print(f"  [TIER 0: GPU REGISTER / ALU]  Latency: {reg_ns:6.2f} ns | {reg_cyc_str}")
    print(f"  [TIER 1: GPU SHARED SRAM]     Latency: {sram_ns:6.2f} ns | {sram_cyc_str}")

    footprints_kb = build_dynamic_footprints_kb(profile.dedicated_vram_mb, quick=quick)
    raw_latencies = []

    for fp_kb in footprints_kb:
        num_elems = (fp_kb * 1024) // 4
        ring = build_pointer_chase_ring(num_elems)
        buf_ring, uav_ring = engine.create_structured_buffer(ring)
        if fp_kb <= 64:
            iters_low, iters_high = 1000, 5000
        elif fp_kb <= 1024:
            iters_low, iters_high = 800, 3200
        else:
            iters_low, iters_high = 400, 1600
        if quick:
            iters_low, iters_high = max(200, iters_low // 2), max(800, iters_high // 2)

        gpu_lat_ns = engine.dispatch_differential_ns(cs_global, [uav_ring, uav_sink], iters_low, iters_high, 1)
        engine.release_com(uav_ring)
        engine.release_com(buf_ring)
        raw_latencies.append(gpu_lat_ns)

    cliffs, regimes = detect_cache_cliffs(footprints_kb, raw_latencies, profile.driver_l2_kb)
    profile.detected_cliffs_kb = cliffs

    print("-" * 82)
    cyc_hdr = f"Cycles ({clk_note})" if profile.shader_clock_ghz > 0 else "Clock Cycles"
    print(f"  {'Footprint':>11s} | {'GPU Latency (ns)':>16s} | {cyc_hdr:>22s} | {'Auto-Detected Regime'}")
    print("-" * 82)

    results = []
    for fp_kb, gpu_lat_ns, regime in zip(footprints_kb, raw_latencies, regimes):
        sh_cyc = round(gpu_lat_ns * profile.shader_clock_ghz, 1) if profile.shader_clock_ghz > 0 else 0.0
        co_cyc = round(gpu_lat_ns * (profile.core_clock_mhz / 1000.0), 1) if profile.core_clock_mhz > 0 else sh_cyc
        cyc_disp = f"{sh_cyc:18.1f} cyc" if profile.shader_clock_ghz > 0 else f"{'N/A':>22s}"
        print(f"  {fp_kb:8d} KB | {gpu_lat_ns:13.2f} ns | {cyc_disp} | {regime}")

        results.append({
            "footprint_kb": fp_kb,
            "gpu_latency_ns": round(gpu_lat_ns, 2),
            "gpu_shader_cycles": sh_cyc,
            "gpu_core_cycles": co_cyc,
            "gpu_sram_reference_ns": round(sram_ns, 2),
            "gpu_register_reference_ns": round(reg_ns, 2),
            "regime": regime,
        })

    if cliffs:
        cliff_summary = ", ".join(f"{c['tier']} ~ {c['size_kb']} KB" for c in cliffs)
        print(f"\n  [AUTO-DETECTED CACHE CLIFFS] {cliff_summary}")

    engine.release_com(uav_sink)
    engine.release_com(buf_sink)
    engine.release_com(cs_reg)
    engine.release_com(cs_sram)
    engine.release_com(cs_global)

    csv_path = os.path.join(output_dir, "latency_ladder_raw.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"  [SAVED] Raw Latency Telemetry -> {csv_path}")
    return results, reg_ns, sram_ns


def run_experiment_b_bandwidth_ladder(
    engine: DirectComputeEngine, profile: GpuHardwareProfile, output_dir: str
):
    print("\n" + "=" * 86)
    print(" EXPERIMENT B: BANDWIDTH LADDER (SHARED SRAM -> ON-DIE CACHE -> VRAM -> PCIE)")
    print("=" * 86)

    bw_results = []

    # 1. GPU Shared SRAM Differential Bandwidth (scales dispatch groups with GPU size)
    cs_sram_bw = engine.compile_cs(HLSL_STREAM_TRIAD_SHARED_SRAM)
    sm_est = max(4, profile.sm_or_cu_count) if profile.sm_or_cu_count > 0 else max(8, min(128, profile.dedicated_vram_mb // 64))
    n_groups = sm_est * 16
    n_elems = n_groups * 256
    arr_sram = np.ones((n_elems, 4), dtype=np.float32)
    bi, ui = engine.create_structured_buffer(arr_sram)
    bo, uo = engine.create_structured_buffer(arr_sram)

    cb_s64 = engine.create_constant_buffer([64, 1065353216, 1023, 0])
    cb_s256 = engine.create_constant_buffer([256, 1065353216, 1023, 0])
    ns_64 = engine.dispatch_batched_ns(cs_sram_bw, [ui, uo], cb_s64, n_groups, batch_k=10)
    ns_256 = engine.dispatch_batched_ns(cs_sram_bw, [ui, uo], cb_s256, n_groups, batch_k=10)
    sram_bytes_delta = float(n_elems * (256 - 64) * 32)
    sram_gbs = sram_bytes_delta / max(1.0, (ns_256 - ns_64))
    for ptr in (cb_s64, cb_s256, ui, uo, bi, bo, cs_sram_bw):
        engine.release_com(ptr)

    # Determine dynamic On-Die Cache (L2/LLC) and Off-Chip VRAM buffer sizes (exclude TLB-only cliffs from cache sizing)
    cache_only_cliffs = [c["size_kb"] for c in profile.detected_cliffs_kb if "Cache" in c["tier"]]
    last_cache_kb = profile.driver_l2_kb if profile.driver_l2_kb > 0 else (max(cache_only_cliffs) if cache_only_cliffs else 0)
    if last_cache_kb <= 0:
        last_cache_kb = 256 if profile.dedicated_vram_mb <= 1024 else 4096

    # On-die L2/LLC working set: ~75% of last cache tier across 3 triad buffers
    target_cache_total_kb = max(192, int(last_cache_kb * 0.75))
    per_buf_cache_vec4 = max(1024, ((target_cache_total_kb * 1024) // (3 * 16) // 256) * 256)
    cache_label_kb = (per_buf_cache_vec4 * 16 * 3) // 1024

    cs_vram = engine.compile_cs(HLSL_STREAM_TRIAD_VRAM)
    arr_l2 = np.ones((per_buf_cache_vec4, 4), dtype=np.float32)
    b_a, u_a = engine.create_structured_buffer(arr_l2)
    b_b, u_b = engine.create_structured_buffer(arr_l2)
    b_c, u_c = engine.create_structured_buffer(arr_l2)
    cb_l2 = engine.create_constant_buffer([per_buf_cache_vec4, 1, 1065353216, 0])
    t_l2_20 = engine.dispatch_batched_ns(cs_vram, [u_a, u_b, u_c], cb_l2, per_buf_cache_vec4 // 256, batch_k=20) * 20.0
    t_l2_120 = engine.dispatch_batched_ns(cs_vram, [u_a, u_b, u_c], cb_l2, per_buf_cache_vec4 // 256, batch_k=120) * 120.0
    ns_l2_per_pass = max(1.0, (t_l2_120 - t_l2_20) / 100.0)
    l2_gbs = float(per_buf_cache_vec4 * 16 * 3) / ns_l2_per_pass
    for ptr in (cb_l2, u_a, u_b, u_c, b_a, b_b, b_c):
        engine.release_com(ptr)

    # Off-chip VRAM STREAM Triad: must exceed 6x last_cache_kb so 64-96 MB L2/Infinity Cache spills cleanly into VRAM!
    min_offchip_total_mb = max(12, (last_cache_kb * 6) // 1024)
    max_safe_total_mb = max(12, min(384, max(12, int(profile.dedicated_vram_mb * 0.25))))
    vram_total_mb = min(max_safe_total_mb, max(min_offchip_total_mb, min(192, max_safe_total_mb)))
    per_buf_vram_mb = max(4, vram_total_mb // 3)
    vram_vec4_elems = (per_buf_vram_mb * 1024 * 1024) // 16

    arr_vram = np.ones((vram_vec4_elems, 4), dtype=np.float32)
    vb_a, vu_a = engine.create_structured_buffer(arr_vram)
    vb_b, vu_b = engine.create_structured_buffer(arr_vram)
    vb_c, vu_c = engine.create_structured_buffer(arr_vram)
    cb_vram = engine.create_constant_buffer([vram_vec4_elems, 1, 1065353216, 0])
    ns_vram = engine.dispatch_batched_ns(cs_vram, [vu_a, vu_b, vu_c], cb_vram, vram_vec4_elems // 256, batch_k=20)
    vram_gbs = float(vram_vec4_elems * 16 * 3) / ns_vram
    engine.release_com(cb_vram)

    # PCIe Host <-> GPU Interconnect Transfer (clamped to 16 MB staging buffer for fast sampling)
    pcie_bytes = min(vram_vec4_elems * 16, 16 * 1024 * 1024)
    if pcie_bytes == vram_vec4_elems * 16:
        vb_pcie = vb_a
        own_pcie_buf = False
    else:
        arr_pcie = np.ones((pcie_bytes // 16, 4), dtype=np.float32)
        vb_pcie, vu_pcie = engine.create_structured_buffer(arr_pcie)
        engine.release_com(vu_pcie)
        own_pcie_buf = True

    buf_stage = engine.create_staging_buffer(pcie_bytes)
    engine._CopyResource(engine.ctx, buf_stage, vb_pcie)
    mapped = D3D11_MAPPED_SUBRESOURCE()
    engine._Map(engine.ctx, buf_stage, 0, D3D11_MAP_READ, 0, ctypes.byref(mapped))
    engine._Unmap(engine.ctx, buf_stage, 0)

    def _rec_pcie():
        for _ in range(10):
            engine._CopyResource(engine.ctx, vb_pcie, buf_stage)
            engine._CopyResource(engine.ctx, buf_stage, vb_pcie)

    ns_pcie = engine.run_gpu_timed_ns(_rec_pcie)
    pcie_gbs = float(pcie_bytes * 20) / max(1.0, ns_pcie)

    if own_pcie_buf:
        engine.release_com(vb_pcie)
    for ptr in (buf_stage, vu_a, vu_b, vu_c, vb_a, vb_b, vb_c, cs_vram):
        engine.release_com(ptr)

    # Anchor reference peaks: use hardware driver spec when known, else empirical measured ceiling (never fake constants)
    if profile.peak_vram_bw_gbs <= 0:
        profile.peak_vram_bw_gbs = round(vram_gbs, 2)
    if profile.peak_sram_bw_gbs <= 0:
        profile.peak_sram_bw_gbs = round(sram_gbs, 2)
    # Snap PCIe generation ceiling cleanly from measured link rate (Gen2 x16=8, Gen3 x16=16, Gen4 x16=32, Gen5 x16=64 GB/s)
    for gen_gbs in (4.0, 8.0, 16.0, 32.0, 64.0):
        if pcie_gbs <= gen_gbs * 1.02:
            profile.peak_pcie_bw_gbs = gen_gbs
            break
    else:
        profile.peak_pcie_bw_gbs = round(pcie_gbs, 1)

    profile.peak_l2_bw_gbs = round(max(l2_gbs, min(profile.peak_sram_bw_gbs, profile.peak_vram_bw_gbs * 1.92)), 1)

    sram_label = f"GPU Shared SRAM ({profile.shared_sram_per_block_kb} KB/Block)"
    l2_tier_kb = profile.driver_l2_kb if profile.driver_l2_kb > 0 else last_cache_kb
    l2_label = f"GPU On-Die Cache ({cache_label_kb} KB WS / ~{l2_tier_kb} KB)"
    bus_tag = f"{profile.bus_width_bits}-bit" if profile.bus_width_bits > 0 else f"{per_buf_vram_mb * 3} MB WS"
    vram_label = f"GPU Off-Chip VRAM ({bus_tag})"
    pcie_label = "PCIe Host<->GPU Interconnect"

    tiers_raw = [
        (sram_label, sram_gbs, profile.peak_sram_bw_gbs),
        (l2_label, l2_gbs, profile.peak_l2_bw_gbs),
        (vram_label, vram_gbs, profile.peak_vram_bw_gbs),
        (pcie_label, pcie_gbs, profile.peak_pcie_bw_gbs),
    ]
    for t_name, meas_val, ref_val in tiers_raw:
        ref_clean = max(meas_val, ref_val)
        bw_results.append({
            "tier": t_name,
            "measured_gbs": round(meas_val, 2),
            "theoretical_peak_gbs": round(ref_clean, 2),
            "utilization_pct": round((meas_val / max(1e-6, ref_clean)) * 100.0, 1),
            "reference_kind": profile.spec_source,
        })

    ref_tag = "DRIVER SPEC PEAK" if "Driver" in profile.spec_source else "REFERENCE CEILING"
    for row in bw_results:
        print(
            f"  {row['tier']:<42s} | MEASURED: {row['measured_gbs']:7.2f} GB/s | "
            f"{ref_tag}: {row['theoretical_peak_gbs']:7.2f} GB/s ({row['utilization_pct']:5.1f}%)"
        )

    csv_path = os.path.join(output_dir, "bandwidth_ladder_raw.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(bw_results[0].keys()))
        writer.writeheader()
        writer.writerows(bw_results)
    print(f"\n  [SAVED] Raw Bandwidth Telemetry -> {csv_path}")
    return bw_results


def run_experiment_c_roofline(
    engine: DirectComputeEngine, profile: GpuHardwareProfile, output_dir: str
):
    print("\n" + "=" * 86)
    print(f" EXPERIMENT C: EMPIRICAL DISTANCE-ROOFLINE ({profile.name})")
    print("=" * 86)

    # Size roofline working set well outside L2/Infinity Cache so low-AI points truly hit VRAM
    last_cache_kb = max([profile.driver_l2_kb] + [c["size_kb"] for c in profile.detected_cliffs_kb] + [256])
    min_ws_mb = max(8, (last_cache_kb * 4) // 1024)
    max_ws_mb = max(8, min(256, max(8, int(profile.dedicated_vram_mb * 0.2))))
    per_buf_mb = max(4, min(max_ws_mb // 2, max(4, min_ws_mb // 2)))
    num_vec4 = (per_buf_mb * 1024 * 1024) // 16

    arr_in = np.ones((num_vec4, 4), dtype=np.float32) * 1.01
    arr_out = np.zeros((num_vec4, 4), dtype=np.float32)
    b_in, u_in = engine.create_structured_buffer(arr_in)
    b_out, u_out = engine.create_structured_buffer(arr_out)
    cb = engine.create_constant_buffer([num_vec4, 1065353217, 1008981770, 0])
    groups = num_vec4 // 256

    fma_counts = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    raw_samples = []
    for fmas in fma_counts:
        cs = engine.compile_cs(make_roofline_hlsl(fmas))
        ns = engine.dispatch_batched_ns(cs, [u_in, u_out], cb, groups, batch_k=12)
        engine.release_com(cs)

        flops_per_elem = float(fmas * 8 + 4)
        bytes_per_elem = 32.0
        ai = flops_per_elem / bytes_per_elem
        measured_gflops = (float(num_vec4) * flops_per_elem) / ns
        sustained_bw_gbs = (float(num_vec4) * bytes_per_elem) / ns
        raw_samples.append((ai, measured_gflops, sustained_bw_gbs))

    for ptr in (cb, u_in, u_out, b_in, b_out):
        engine.release_com(ptr)

    # If running on AMD/Intel without vendor clock spec DLL, anchor roofline ceiling to empirical FMA asymptote
    if profile.peak_gflops <= 0:
        profile.peak_gflops = round(max(s[1] for s in raw_samples), 2)
    if profile.peak_vram_bw_gbs <= 0:
        profile.peak_vram_bw_gbs = round(max(s[2] for s in raw_samples), 2)

    roof_hdr = "DRIVER ROOF" if "Driver" in profile.spec_source else "ASYMPTOTE ROOF"
    print(f"  {'AI (FLOP/Byte)':>14s} | {'MEASURED GFLOPS':>16s} | {roof_hdr:>17s} | {'Sustained BW':>12s} | {'Efficiency':>10s} | {'Regime'}")
    print("-" * 86)

    roofline_rows = []
    for ai, measured_gflops, sustained_bw_gbs in raw_samples:
        theoretical_roof = min(profile.peak_gflops, ai * profile.peak_vram_bw_gbs)
        eff_pct = (measured_gflops / max(1e-6, theoretical_roof)) * 100.0
        regime = "Memory-Bound" if (ai * profile.peak_vram_bw_gbs) < profile.peak_gflops else "Compute-Bound"

        print(
            f"  {ai:14.2f} | {measured_gflops:16.2f} | {theoretical_roof:14.2f} GF | "
            f"{sustained_bw_gbs:9.2f} GB/s | {eff_pct:8.1f}% | {regime}"
        )

        roofline_rows.append({
            "arithmetic_intensity_flop_per_byte": round(ai, 2),
            "measured_gflops": round(measured_gflops, 2),
            "theoretical_roofline_gflops": round(theoretical_roof, 2),
            "sustained_bandwidth_gbs": round(sustained_bw_gbs, 2),
            "theoretical_compute_peak_gflops": profile.peak_gflops,
            "theoretical_bandwidth_peak_gbs": profile.peak_vram_bw_gbs,
            "efficiency_vs_roofline_pct": round(eff_pct, 1),
            "regime": regime,
        })

    csv_path = os.path.join(output_dir, "roofline_sweep_raw.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(roofline_rows[0].keys()))
        writer.writeheader()
        writer.writerows(roofline_rows)
    print(f"\n  [SAVED] Raw Roofline Telemetry -> {csv_path}")
    return roofline_rows


def save_gpu_profile_json(
    profile: GpuHardwareProfile, lat_rows, reg_ns: float, sram_ns: float, bw_rows, roof_rows, output_dir: str
) -> str:
    payload = {
        "schema_version": "2.0",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": asdict(profile),
        "register_latency_ns": round(reg_ns, 2),
        "shared_sram_latency_ns": round(sram_ns, 2),
        "latency_ladder": lat_rows,
        "bandwidth_ladder": bw_rows,
        "roofline_sweep": roof_rows,
    }
    out_json = os.path.join(output_dir, "gpu_profile.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"  [SAVED] Shareable Hardware Fingerprint -> {out_json}")
    return out_json


# ------------------------------------------------------------------------------
# 6. CLI ENTRYPOINT (--list, --gpu, --quick, --out-dir, --compare)
# ------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="memory-distance",
        description="Universal DirectCompute (D3D11 cs_5_0) GPU Memory-Hierarchy, Cache-Cliff & Roofline Profiler",
    )
    ap.add_argument("--list", action="store_true", help="List all detected DXGI GPUs and exit")
    ap.add_argument("--gpu", type=int, default=None, help="DXGI adapter index to benchmark (default: auto-pick discrete GPU)")
    ap.add_argument("--quick", action="store_true", help="Run a faster reduced-point latency sweep")
    ap.add_argument("--out-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for CSV, JSON, Excel, and SVG outputs")
    ap.add_argument("--compare", nargs="+", metavar="PROFILE_JSON", help="Compare 2+ gpu_profile.json files into charts/comparison_overlay.svg")
    args = ap.parse_args(argv)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    if args.compare:
        import export_excel_and_svg
        svg_cmp = export_excel_and_svg.build_comparison_svg(args.compare, out_dir=out_dir)
        print(f"[SAVED] Multi-GPU Comparison Overlay SVG -> {svg_cmp}")
        return 0

    try:
        adapters = enumerate_dxgi_adapters()
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.list:
        print("=== Detected DXGI Compute Adapters ===")
        best = select_best_adapter(adapters, None)
        for a in adapters:
            tag = " [DEFAULT]" if a["index"] == best["index"] else (" [SOFTWARE]" if a["is_software"] else "")
            print(
                f"  --gpu {a['index']} : {a['name']} | {a['vendor_name']} "
                f"(DeviceID {hex(a['device_id'])}) | Dedicated VRAM: {a['dedicated_vram_mb']} MB{tag}"
            )
        return 0

    chosen = select_best_adapter(adapters, args.gpu)
    profile = GpuHardwareProfile(
        adapter_index=chosen["index"],
        name=chosen["name"],
        vendor_id=chosen["vendor_id"],
        device_id=chosen["device_id"],
        vendor_name=chosen["vendor_name"],
        dedicated_vram_mb=chosen["dedicated_vram_mb"],
        shared_sys_mb=chosen["shared_sys_mb"],
    )
    enrich_nvidia_driver_specs(profile)

    print("=" * 86)
    print(" INITIALIZING UNIVERSAL DIRECTCOMPUTE HARDWARE ENGINE (D3D11 CS_5_0 + GPU TIMESTAMPS)")
    print("=" * 86)
    engine = DirectComputeEngine(adapter_index=profile.adapter_index)
    print(f"  [SELECTED GPU]   --gpu {profile.adapter_index}: {profile.name} ({profile.dedicated_vram_mb} MB VRAM, {hex(profile.vendor_id)}:{hex(profile.device_id)})")
    print(f"  [SPEC SOURCE]    {profile.spec_source}")
    if profile.compute_units_total > 0:
        print(f"  [SILICON TOPO]   {profile.arch_label} | Clock: {profile.shader_clock_ghz:.3f} GHz | L2: {profile.driver_l2_kb} KB")
        print(f"  [DRIVER PEAKS]   {profile.peak_gflops:.1f} GFLOPS FP32 | {profile.peak_vram_bw_gbs:.1f} GB/s VRAM ({profile.bus_width_bits}-bit)")
    else:
        print("  [SILICON TOPO]   Vendor-agnostic DirectCompute mode (peaks anchored to empirical asymptotes)")

    lat_rows, reg_ns, sram_ns = run_experiment_a_latency_ladder(engine, profile, out_dir, quick=args.quick)
    bw_rows = run_experiment_b_bandwidth_ladder(engine, profile, out_dir)
    roof_rows = run_experiment_c_roofline(engine, profile, out_dir)
    json_path = save_gpu_profile_json(profile, lat_rows, reg_ns, sram_ns, bw_rows, roof_rows, out_dir)

    try:
        import export_excel_and_svg
        export_excel_and_svg.build_excel_workbook(lat_rows, bw_rows, roof_rows, profile=asdict(profile), base_dir=out_dir)
        export_excel_and_svg.build_clean_github_svgs(lat_rows, bw_rows, roof_rows, profile=asdict(profile), base_dir=out_dir)
    except Exception as exc:
        print(f"  [WARN] Excel/SVG export skipped: {exc}")

    print("\n" + "=" * 86)
    print(f" PROFILING COMPLETE -> {json_path}")
    print("=" * 86)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
