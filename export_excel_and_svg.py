#!/usr/bin/env python3
"""
Generates from raw GPU hardware CSV / JSON telemetry:
1. Native Excel Workbook (`memory_distance.xlsx`) with live dynamic formulas,
   conditional formatting data bars, and interactive Excel charts for ANY GPU.
2. Clean IEEE/ACM-style vector `.svg` charts (`charts/*.svg`) with auto-scaled
   axes and auto-detected cache cliff markers.
3. Multi-GPU comparison overlay (`charts/comparison_overlay.svg`) via `--compare`.
"""

from __future__ import annotations

import csv
import json
import os
import openpyxl
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import DataBarRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_csv(filename: str, base_dir: str = DEFAULT_BASE_DIR) -> list[dict]:
    path = os.path.join(base_dir, filename)
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_profile_meta(base_dir: str = DEFAULT_BASE_DIR) -> dict:
    json_path = os.path.join(base_dir, "gpu_profile.json")
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("hardware", {})
    return {}


def _resolve_profile(profile: dict | None, roof_rows: list[dict], bw_rows: list[dict], base_dir: str) -> dict:
    p = dict(profile or load_profile_meta(base_dir) or {})
    p.setdefault("name", "DirectCompute GPU")
    p.setdefault("spec_source", "Empirical Asymptote")
    p.setdefault("shader_clock_ghz", 0.0)
    p.setdefault("core_clock_mhz", 0.0)
    p.setdefault("detected_cliffs_kb", [])
    if not p.get("peak_gflops") and roof_rows:
        p["peak_gflops"] = float(roof_rows[0].get("theoretical_compute_peak_gflops", max(float(r["measured_gflops"]) for r in roof_rows)))
    if not p.get("peak_vram_bw_gbs") and roof_rows:
        p["peak_vram_bw_gbs"] = float(roof_rows[0].get("theoretical_bandwidth_peak_gbs", max(float(r["sustained_bandwidth_gbs"]) for r in roof_rows)))
    return p


def style_range(ws, cell_range, font=None, fill=None, border=None, alignment=None):
    for row in ws[cell_range]:
        for cell in row:
            if font:
                cell.font = font
            if fill:
                cell.fill = fill
            if border:
                cell.border = border
            if alignment:
                cell.alignment = alignment


def auto_fit_columns(ws, min_width=12, max_width=46):
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col:
            val_str = str(cell.value or "")
            if val_str.startswith("="):
                val_str = "123456.78"
            max_len = max(max_len, len(val_str))
        ws.column_dimensions[col_letter].width = max(min_width, min(max_width, max_len + 4))


def build_excel_workbook(
    lat_rows: list[dict],
    bw_rows: list[dict],
    roof_rows: list[dict],
    profile: dict | None = None,
    base_dir: str = DEFAULT_BASE_DIR,
):
    p = _resolve_profile(profile, roof_rows, bw_rows, base_dir)
    gpu_name = p["name"]
    clk_ghz = float(p.get("shader_clock_ghz") or 0.0)
    core_mhz = float(p.get("core_clock_mhz") or 0.0)
    peak_gf = float(p.get("peak_gflops") or 1.0)
    peak_bw = float(p.get("peak_vram_bw_gbs") or 1.0)
    spec_tag = "DRIVER SPEC" if "Driver" in str(p.get("spec_source", "")) else "ASYMPTOTE PEAK"

    wb = openpyxl.Workbook()

    font_title = Font(name="Segoe UI", size=14, bold=True, color="FFFFFF")
    font_subtitle = Font(name="Segoe UI", size=10, italic=True, color="E2E8F0")
    font_sec = Font(name="Segoe UI", size=11, bold=True, color="1E293B")
    font_th = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
    font_td = Font(name="Segoe UI", size=10, bold=False, color="0F172A")
    font_td_bold = Font(name="Segoe UI", size=10, bold=True, color="0F172A")

    fill_navy = PatternFill("solid", fgColor="0F172A")
    fill_slate = PatternFill("solid", fgColor="1E293B")
    fill_th = PatternFill("solid", fgColor="2563EB")
    fill_zebra = PatternFill("solid", fgColor="F8FAFC")
    fill_white = PatternFill("solid", fgColor="FFFFFF")

    thin_side = Side(border_style="thin", color="CBD5E1")
    border_grid = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    align_left = Alignment(horizontal="left", vertical="center", wrap_text=True)
    align_right = Alignment(horizontal="right", vertical="center")
    align_center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # ==========================================================================
    # SHEET 1: OVERVIEW & EXECUTIVE DASHBOARD
    # ==========================================================================
    ws_dash = wb.active
    ws_dash.title = "1_Dashboard"
    ws_dash.views.sheetView[0].showGridLines = True

    ws_dash.merge_cells("A1:H1")
    ws_dash["A1"] = f"GPU MEMORY-DISTANCE & ROOFLINE PROFILE ({gpu_name.upper()})"
    style_range(ws_dash, "A1:H1", font=font_title, fill=fill_navy, alignment=align_left)
    ws_dash.row_dimensions[1].height = 30

    ws_dash.merge_cells("A2:H2")
    ws_dash["A2"] = 'Core Thesis: "Memory proximity buys BANDWIDTH and ENERGY-PER-BIT; parallelism hides LATENCY."'
    style_range(ws_dash, "A2:H2", font=font_subtitle, fill=fill_slate, alignment=align_left)
    ws_dash.row_dimensions[2].height = 22

    clk_str = f"@ {clk_ghz:.3f} GHz" if clk_ghz > 0 else "(Vendor-Agnostic DirectCompute)"
    ws_dash["A4"] = f"EMPIRICAL HARDWARE SUMMARY ({gpu_name} {clk_str} | {peak_gf:.1f} GFLOPS | {peak_bw:.1f} GB/s [{spec_tag}])"
    ws_dash["A4"].font = font_sec

    cyc_col_label = f"Measured Cycles (@{clk_ghz:.2f}G)" if clk_ghz > 0 else "Measured Cycles"
    headers_kpi = [
        "GPU Memory Tier", "Working Set", "Measured Latency (ns)", cyc_col_label,
        "Measured Bandwidth (GB/s)", f"{spec_tag} (GB/s)", "Efficiency (%)", "Architectural Proof",
    ]
    for c_idx, h in enumerate(headers_kpi, 1):
        cell = ws_dash.cell(row=5, column=c_idx, value=h)
        cell.font = font_th
        cell.fill = fill_th
        cell.alignment = align_center
        cell.border = border_grid
    ws_dash.row_dimensions[5].height = 24

    reg_lat = float(lat_rows[0]["gpu_register_reference_ns"])
    sram_lat = float(lat_rows[0]["gpu_sram_reference_ns"])
    vram_lat = float(lat_rows[-1]["gpu_latency_ns"])
    l1_lat = float(lat_rows[min(3, len(lat_rows) - 1)]["gpu_latency_ns"])

    cliffs = p.get("detected_cliffs_kb") or []
    l1_ws = f"<= {cliffs[0]['size_kb']} KB" if len(cliffs) >= 1 else "Small WS"
    l2_ws = f"<= {cliffs[1]['size_kb']} KB" if len(cliffs) >= 2 else "Mid WS"
    l2_probe_kb = cliffs[1]["size_kb"] if len(cliffs) >= 2 else (cliffs[0]["size_kb"] * 2 if cliffs else 128)
    l2_candidates = [float(r["gpu_latency_ns"]) for r in lat_rows if int(r["footprint_kb"]) <= max(128, l2_probe_kb)]
    l2_lat = l2_candidates[-1] if l2_candidates else float(lat_rows[len(lat_rows) // 2]["gpu_latency_ns"])

    sram_bw_row = bw_rows[0]
    cache_bw_row = bw_rows[1] if len(bw_rows) > 1 else bw_rows[0]
    vram_bw_row = bw_rows[2] if len(bw_rows) > 2 else bw_rows[-1]
    pcie_bw_row = bw_rows[3] if len(bw_rows) > 3 else bw_rows[-1]

    sram_bw = float(sram_bw_row["measured_gbs"])
    vram_bw = float(vram_bw_row["measured_gbs"])

    def _cyc(ns_val: float):
        return round(ns_val * clk_ghz, 1) if clk_ghz > 0 else "N/A"

    summary_rows = [
        ["GPU Register / ALU", "Scalar Regs", reg_lat, _cyc(reg_lat), "—", "—", "—", "Core ALU dependency baseline"],
        [sram_bw_row["tier"], "16 KB (groupshared)", sram_lat, _cyc(sram_lat), sram_bw, float(sram_bw_row["theoretical_peak_gbs"]), float(sram_bw_row["utilization_pct"]) / 100.0, f"On-chip scratchpad: {sram_bw / max(0.1, vram_bw):.2f}x BW vs VRAM"],
        ["GPU L1 Cache", l1_ws, l1_lat, _cyc(l1_lat), "—", "—", "—", "Auto-detected inner cache plateau"],
        [cache_bw_row["tier"], l2_ws, l2_lat, _cyc(l2_lat), float(cache_bw_row["measured_gbs"]), float(cache_bw_row["theoretical_peak_gbs"]), float(cache_bw_row["utilization_pct"]) / 100.0, "On-die cache cushion before off-chip cliff"],
        [vram_bw_row["tier"], f"Up to {lat_rows[-1]['footprint_kb']} KB", vram_lat, _cyc(vram_lat), vram_bw, float(vram_bw_row["theoretical_peak_gbs"]), float(vram_bw_row["utilization_pct"]) / 100.0, f"Off-chip VRAM cliff ({vram_lat / max(0.1, sram_lat):.1f}x slower than Shared SRAM)"],
        [pcie_bw_row["tier"], "Host<->GPU Staging", "—", "—", float(pcie_bw_row["measured_gbs"]), float(pcie_bw_row["theoretical_peak_gbs"]), float(pcie_bw_row["utilization_pct"]) / 100.0, "PCIe host-device transfer ceiling"],
    ]

    for r_offset, r_data in enumerate(summary_rows):
        r_num = 6 + r_offset
        ws_dash.row_dimensions[r_num].height = 20
        fill_row = fill_zebra if r_offset % 2 == 1 else fill_white
        for c_idx, val in enumerate(r_data, 1):
            cell = ws_dash.cell(row=r_num, column=c_idx, value=val)
            cell.font = font_td_bold if c_idx == 1 else font_td
            cell.fill = fill_row
            cell.border = border_grid
            if isinstance(val, float):
                cell.number_format = "0.0%" if c_idx == 7 else ("0.00" if c_idx in (3, 5) else "0.0")
                cell.alignment = align_right
            elif c_idx in (1, 2, 8):
                cell.alignment = align_left
            else:
                cell.alignment = align_center

    auto_fit_columns(ws_dash)
    ws_dash.column_dimensions["A"].width = 34
    ws_dash.column_dimensions["H"].width = 48

    # ==========================================================================
    # SHEET 2: LATENCY LADDER
    # ==========================================================================
    ws_lat = wb.create_sheet(title="2_Latency_Ladder")
    ws_lat.views.sheetView[0].showGridLines = True
    ws_lat.merge_cells("A1:G1")
    ws_lat["A1"] = f"POINTER-CHASING LATENCY LADDER — {gpu_name.upper()}"
    style_range(ws_lat, "A1:G1", font=font_title, fill=fill_navy, alignment=align_left)
    ws_lat.row_dimensions[1].height = 28

    lat_headers = [
        "Footprint (KB)",
        "MEASURED GPU Global Latency (ns)",
        "MEASURED GPU Shared SRAM Ref (ns)",
        "MEASURED GPU Register Ref (ns)",
        f"GPU Shader Cycles (@{clk_ghz:.2f} GHz)" if clk_ghz > 0 else "GPU Shader Cycles",
        f"GPU Core Cycles (@{core_mhz:.0f} MHz)" if core_mhz > 0 else "GPU Core Cycles",
        "Auto-Detected Memory Regime",
    ]
    for c_idx, h in enumerate(lat_headers, 1):
        cell = ws_lat.cell(row=3, column=c_idx, value=h)
        cell.font = font_th
        cell.fill = fill_th
        cell.alignment = align_center
        cell.border = border_grid
    ws_lat.row_dimensions[3].height = 24

    max_lat_ns = max(float(r["gpu_latency_ns"]) for r in lat_rows)
    for idx, r in enumerate(lat_rows):
        row_num = 4 + idx
        ws_lat.row_dimensions[row_num].height = 19
        fill_row = fill_zebra if idx % 2 == 1 else fill_white
        sh_c = float(r.get("gpu_shader_cycles", r.get("gpu_shader_cycles_1250mhz", 0.0)))
        co_c = float(r.get("gpu_core_cycles", r.get("gpu_core_cycles_625mhz", 0.0)))
        vals = [
            int(r["footprint_kb"]),
            float(r["gpu_latency_ns"]),
            float(r["gpu_sram_reference_ns"]),
            float(r["gpu_register_reference_ns"]),
            sh_c,
            co_c,
            r["regime"],
        ]
        for c_idx, v in enumerate(vals, 1):
            cell = ws_lat.cell(row=row_num, column=c_idx, value=v)
            cell.font = font_td
            cell.fill = fill_row
            cell.border = border_grid
            if c_idx == 1:
                cell.number_format = "#,##0"; cell.alignment = align_right
            elif c_idx in (2, 3, 4):
                cell.number_format = "0.00"; cell.alignment = align_right
            elif c_idx in (5, 6):
                cell.number_format = "0.0"; cell.alignment = align_right
            else:
                cell.alignment = align_left

    last_lat_row = 3 + len(lat_rows)
    ws_lat.conditional_formatting.add(
        f"B4:B{last_lat_row}",
        DataBarRule(start_type="num", start_value=0, end_type="num", end_value=max(100, int(max_lat_ns * 1.1)), color="3B82F6")
    )
    auto_fit_columns(ws_lat)

    def make_latency_chart():
        chart = LineChart()
        chart.title = f"Pointer-Chasing Latency Ladder ({gpu_name})"
        chart.style = 10
        chart.y_axis.title = "Dependent Access Latency (ns)"
        chart.x_axis.title = "Working Set Footprint (KB)"
        chart.width = 22
        chart.height = 12
        data_ref = Reference(ws_lat, min_col=2, min_row=3, max_col=4, max_row=last_lat_row)
        cats_ref = Reference(ws_lat, min_col=1, min_row=4, max_row=last_lat_row)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        for s in chart.series:
            s.graphicalProperties.line.width = 25000
        return chart

    ws_lat.add_chart(make_latency_chart(), "J3")
    ws_dash.add_chart(make_latency_chart(), "A15")

    # ==========================================================================
    # SHEET 3: BANDWIDTH LADDER
    # ==========================================================================
    ws_bw = wb.create_sheet(title="3_Bandwidth_Ladder")
    ws_bw.views.sheetView[0].showGridLines = True
    ws_bw.merge_cells("A1:D1")
    ws_bw["A1"] = f"MEMORY PROXIMITY BANDWIDTH LADDER — {gpu_name.upper()}"
    style_range(ws_bw, "A1:D1", font=font_title, fill=fill_navy, alignment=align_left)
    ws_bw.row_dimensions[1].height = 28

    bw_headers = ["Memory Tier", "MEASURED Bandwidth (GB/s)", f"{spec_tag} (GB/s)", "Sustained Efficiency (%)"]
    for c_idx, h in enumerate(bw_headers, 1):
        cell = ws_bw.cell(row=3, column=c_idx, value=h)
        cell.font = font_th
        cell.fill = fill_th
        cell.alignment = align_center
        cell.border = border_grid
    ws_bw.row_dimensions[3].height = 24

    max_bw_val = max(float(r["theoretical_peak_gbs"]) for r in bw_rows)
    for idx, r in enumerate(bw_rows):
        row_num = 4 + idx
        ws_bw.row_dimensions[row_num].height = 20
        fill_row = fill_zebra if idx % 2 == 1 else fill_white
        c1 = ws_bw.cell(row=row_num, column=1, value=r["tier"])
        c2 = ws_bw.cell(row=row_num, column=2, value=float(r["measured_gbs"]))
        c3 = ws_bw.cell(row=row_num, column=3, value=float(r["theoretical_peak_gbs"]))
        c4 = ws_bw.cell(row=row_num, column=4, value=f"=B{row_num}/C{row_num}")
        for c in (c1, c2, c3, c4):
            c.font = font_td_bold if c == c1 else font_td
            c.fill = fill_row
            c.border = border_grid
        c1.alignment = align_left
        c2.number_format = "0.00"; c2.alignment = align_right
        c3.number_format = "0.0"; c3.alignment = align_right
        c4.number_format = "0.0%"; c4.alignment = align_right

    last_bw_row = 3 + len(bw_rows)
    ws_bw.conditional_formatting.add(
        f"B4:B{last_bw_row}",
        DataBarRule(start_type="num", start_value=0, end_type="num", end_value=max(50, int(max_bw_val * 1.1)), color="10B981")
    )
    auto_fit_columns(ws_bw)

    def make_bw_chart():
        chart = BarChart()
        chart.type = "col"
        chart.style = 11
        chart.grouping = "clustered"
        chart.overlap = -15
        chart.title = f"Memory Proximity Bandwidth Ladder ({gpu_name})"
        chart.y_axis.title = "Bandwidth (GB/s)"
        chart.x_axis.title = "Memory Hierarchy Tier"
        chart.width = 20
        chart.height = 12
        data_ref = Reference(ws_bw, min_col=2, min_row=3, max_col=3, max_row=last_bw_row)
        cats_ref = Reference(ws_bw, min_col=1, min_row=4, max_row=last_bw_row)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        return chart

    ws_bw.add_chart(make_bw_chart(), "F3")
    ws_dash.add_chart(make_bw_chart(), "F15")

    # ==========================================================================
    # SHEET 4: DISTANCE-ROOFLINE
    # ==========================================================================
    ws_rf = wb.create_sheet(title="4_Distance_Roofline")
    ws_rf.views.sheetView[0].showGridLines = True
    ws_rf.merge_cells("A1:F1")
    ws_rf["A1"] = f"EMPIRICAL DISTANCE-ROOFLINE ({gpu_name.upper()}: {peak_gf:.1f} GFLOPS / {peak_bw:.1f} GB/s)"
    style_range(ws_rf, "A1:F1", font=font_title, fill=fill_navy, alignment=align_left)
    ws_rf.row_dimensions[1].height = 28

    rf_headers = [
        "Arithmetic Intensity (FLOP/Byte)",
        "MEASURED Throughput (GFLOPS)",
        f"{spec_tag} Roofline (GFLOPS)",
        "Sustained VRAM BW (GB/s)",
        "Roofline Efficiency (%)",
        "Bound Regime",
    ]
    for c_idx, h in enumerate(rf_headers, 1):
        cell = ws_rf.cell(row=3, column=c_idx, value=h)
        cell.font = font_th
        cell.fill = fill_th
        cell.alignment = align_center
        cell.border = border_grid
    ws_rf.row_dimensions[3].height = 24

    for idx, r in enumerate(roof_rows):
        row_num = 4 + idx
        ws_rf.row_dimensions[row_num].height = 20
        fill_row = fill_zebra if idx % 2 == 1 else fill_white
        c1 = ws_rf.cell(row=row_num, column=1, value=float(r["arithmetic_intensity_flop_per_byte"]))
        c2 = ws_rf.cell(row=row_num, column=2, value=float(r["measured_gflops"]))
        c3 = ws_rf.cell(row=row_num, column=3, value=f"=MIN({peak_gf:.2f}, A{row_num}*{peak_bw:.2f})")
        c4 = ws_rf.cell(row=row_num, column=4, value=float(r["sustained_bandwidth_gbs"]))
        c5 = ws_rf.cell(row=row_num, column=5, value=f"=B{row_num}/C{row_num}")
        c6 = ws_rf.cell(row=row_num, column=6, value=r["regime"])
        for c in (c1, c2, c3, c4, c5, c6):
            c.font = font_td
            c.fill = fill_row
            c.border = border_grid
        for c in (c1, c2, c3, c4):
            c.number_format = "0.00"; c.alignment = align_right
        c5.number_format = "0.0%"; c5.alignment = align_right
        c6.alignment = align_center

    last_rf_row = 3 + len(roof_rows)
    ws_rf.conditional_formatting.add(
        f"B4:B{last_rf_row}",
        DataBarRule(start_type="num", start_value=0, end_type="num", end_value=max(100, int(peak_gf * 1.05)), color="2563EB")
    )
    auto_fit_columns(ws_rf)

    def make_rf_chart():
        chart = LineChart()
        chart.title = f"Empirical Roofline Model ({gpu_name})"
        chart.style = 12
        chart.y_axis.title = "Throughput (GFLOPS)"
        chart.x_axis.title = "Arithmetic Intensity (FLOP/Byte)"
        chart.width = 22
        chart.height = 12
        data_ref = Reference(ws_rf, min_col=2, min_row=3, max_col=3, max_row=last_rf_row)
        cats_ref = Reference(ws_rf, min_col=1, min_row=4, max_row=last_rf_row)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        for s in chart.series:
            s.graphicalProperties.line.width = 25000
        return chart

    ws_rf.add_chart(make_rf_chart(), "H3")
    ws_dash.add_chart(make_rf_chart(), "A39")

    xlsx_repo_path = os.path.join(base_dir, "memory_distance.xlsx")
    wb.save(xlsx_repo_path)
    print(f"  [SAVED] Native Excel Workbook -> {xlsx_repo_path}")


def build_clean_github_svgs(
    lat_rows: list[dict],
    bw_rows: list[dict],
    roof_rows: list[dict],
    profile: dict | None = None,
    base_dir: str = DEFAULT_BASE_DIR,
):
    p = _resolve_profile(profile, roof_rows, bw_rows, base_dir)
    gpu_name = p["name"]
    peak_gf = float(p.get("peak_gflops") or 1.0)
    peak_bw = float(p.get("peak_vram_bw_gbs") or 1.0)
    ridge_ai = peak_gf / max(1e-6, peak_bw)
    spec_tag = "DRIVER SPEC PEAK" if "Driver" in str(p.get("spec_source", "")) else "ASYMPTOTIC PEAK"
    charts_dir = os.path.join(base_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    plt.style.use("default")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 9.5

    # 1. Latency Ladder SVG (auto-scaled + auto-detected cache cliff lines)
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=120)
    fp = [float(r["footprint_kb"]) for r in lat_rows]
    gpu_ns = [float(r["gpu_latency_ns"]) for r in lat_rows]
    sram_ns = float(lat_rows[0]["gpu_sram_reference_ns"])
    reg_ns = float(lat_rows[0]["gpu_register_reference_ns"])
    y_top = max(gpu_ns) * 1.14

    ax.plot(fp, gpu_ns, "o-", color="#1d4ed8", linewidth=2.2, markersize=4.8, label="MEASURED: GPU Global Hierarchy")
    ax.axhline(sram_ns, color="#059669", linestyle="-.", linewidth=1.9, label=f"MEASURED: GPU Shared SRAM ({sram_ns:.2f} ns)")
    ax.axhline(reg_ns, color="#7c3aed", linestyle="--", linewidth=1.7, label=f"MEASURED: GPU Register / ALU ({reg_ns:.2f} ns)")

    for cliff in (p.get("detected_cliffs_kb") or []):
        ckb = float(cliff["size_kb"])
        label_kb = f"{int(ckb // 1024)} MB" if ckb >= 1024 else f"{int(ckb)} KB"
        ax.axvline(ckb, color="#dc2626", linestyle=":", linewidth=1.3)
        ax.text(ckb * 1.08, y_top * 0.84, f"{label_kb}\n{cliff['tier'].split()[0]}", color="#dc2626", fontsize=8.0, fontweight="bold")

    ax.set_ylim(0, y_top)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Working Set Footprint (KB, Log2 Scale)", fontweight="bold")
    ax.set_ylabel("Dependent Access Latency (ns)", fontweight="bold")
    fig.suptitle(f"Pointer-Chasing Latency Ladder ({gpu_name})", x=0.5, y=0.96, ha="center", fontweight="bold", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.subplots_adjust(left=0.11, right=0.95, top=0.86, bottom=0.14)
    plt.savefig(os.path.join(charts_dir, "latency_ladder.svg"), format="svg")
    plt.close(fig)

    # 2. Bandwidth Ladder SVG (auto-scaled y-axis for any GPU from 30 GB/s to >10,000 GB/s)
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=120)
    tiers = [r["tier"].replace(" (", "\n(") for r in bw_rows]
    meas = [float(r["measured_gbs"]) for r in bw_rows]
    theo = [float(r["theoretical_peak_gbs"]) for r in bw_rows]
    max_bar = max(max(meas), max(theo), 1.0)
    pad = max_bar * 0.025
    x = np.arange(len(tiers))
    w = 0.36

    b1 = ax.bar(x - w / 2, meas, width=w, color="#059669", label="MEASURED Sustained Bandwidth (GB/s)")
    b2 = ax.bar(x + w / 2, theo, width=w, color="#e2e8f0", edgecolor="#475569", hatch="//", label=f"{spec_tag} (GB/s)")
    for bar in b1:
        h_val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h_val + pad, f"{h_val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")
    for bar in b2:
        h_val = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h_val + pad, f"{h_val:.1f}", ha="center", va="bottom", fontsize=8, color="#475569")

    ax.set_xticks(x)
    ax.set_xticklabels(tiers, fontweight="bold", fontsize=8.0)
    ax.set_ylim(0, max_bar * 1.24)
    ax.set_ylabel("Bandwidth (GB/s)", fontweight="bold")
    ax.set_xlabel("Memory Hierarchy Tier", fontweight="bold")
    fig.suptitle(f"Memory Proximity Bandwidth Ladder ({gpu_name})", x=0.5, y=0.96, ha="center", fontweight="bold", fontsize=11)
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.subplots_adjust(left=0.11, right=0.95, top=0.86, bottom=0.17)
    plt.savefig(os.path.join(charts_dir, "bandwidth_ladder.svg"), format="svg")
    plt.close(fig)

    # 3. Roofline Model SVG
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=120)
    ai = [float(r["arithmetic_intensity_flop_per_byte"]) for r in roof_rows]
    m_gf = [float(r["measured_gflops"]) for r in roof_rows]
    t_gf = [float(r["theoretical_roofline_gflops"]) for r in roof_rows]

    ax.plot(ai, t_gf, "--", color="#dc2626", linewidth=2.0, label=f"{spec_tag} Roofline ({peak_gf:.1f} GFLOPS / {peak_bw:.1f} GB/s)")
    ax.plot(ai, m_gf, "o-", color="#1d4ed8", linewidth=2.2, markersize=5, label=f"MEASURED {gpu_name} FP32 Throughput")
    ax.axvline(ridge_ai, color="#d97706", linestyle=":", linewidth=1.4)
    ax.text(ridge_ai * 1.08, min(m_gf) * 1.8, f"Ridge Point\n{ridge_ai:.2f} FLOP/B", color="#b45309", fontsize=8.5, fontweight="bold")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlabel("Arithmetic Intensity (FLOP / Byte, Log2 Scale)", fontweight="bold")
    ax.set_ylabel("FP32 Throughput (GFLOPS, Log10 Scale)", fontweight="bold")
    fig.suptitle(f"Empirical Distance-Roofline ({gpu_name})", x=0.5, y=0.96, ha="center", fontweight="bold", fontsize=11)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.subplots_adjust(left=0.11, right=0.95, top=0.86, bottom=0.14)
    plt.savefig(os.path.join(charts_dir, "roofline_model.svg"), format="svg")
    plt.close(fig)
    print(f"  [SAVED] Clean Vector SVGs -> {charts_dir}")


def build_comparison_svg(json_paths: list[str], out_dir: str = DEFAULT_BASE_DIR) -> str:
    """Overlays 2+ gpu_profile.json fingerprints on a side-by-side Latency & Roofline SVG."""
    profiles = []
    for jp in json_paths:
        with open(jp, "r", encoding="utf-8") as f:
            profiles.append(json.load(f))

    charts_dir = os.path.join(out_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)
    fig, (ax_lat, ax_rf) = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=120)

    palette = ["#1d4ed8", "#059669", "#dc2626", "#7c3aed", "#d97706", "#0891b2"]
    for idx, prof in enumerate(profiles):
        col = palette[idx % len(palette)]
        name = prof.get("hardware", {}).get("name", os.path.basename(json_paths[idx]))
        lat = prof.get("latency_ladder", [])
        rf = prof.get("roofline_sweep", [])
        if lat:
            ax_lat.plot(
                [float(r["footprint_kb"]) for r in lat],
                [float(r["gpu_latency_ns"]) for r in lat],
                "o-", color=col, linewidth=2.0, markersize=4.2, label=name,
            )
        if rf:
            ax_rf.plot(
                [float(r["arithmetic_intensity_flop_per_byte"]) for r in rf],
                [float(r["measured_gflops"]) for r in rf],
                "o-", color=col, linewidth=2.0, markersize=4.2, label=name,
            )

    ax_lat.set_xscale("log", base=2)
    ax_lat.set_xlabel("Working Set Footprint (KB, Log2)", fontweight="bold")
    ax_lat.set_ylabel("Pointer-Chase Latency (ns)", fontweight="bold")
    ax_lat.set_title("Memory Latency Hierarchy Comparison", fontweight="bold")
    ax_lat.grid(True, linestyle="--", alpha=0.5)
    ax_lat.legend(fontsize=8.5)

    ax_rf.set_xscale("log", base=2)
    ax_rf.set_yscale("log", base=10)
    ax_rf.set_xlabel("Arithmetic Intensity (FLOP/Byte)", fontweight="bold")
    ax_rf.set_ylabel("Measured FP32 Throughput (GFLOPS)", fontweight="bold")
    ax_rf.set_title("Empirical Roofline Comparison", fontweight="bold")
    ax_rf.grid(True, which="both", linestyle="--", alpha=0.5)
    ax_rf.legend(fontsize=8.5)

    fig.suptitle("Multi-GPU Memory-Distance & Roofline Overlay", fontweight="bold", fontsize=11.5, y=0.98)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.14, wspace=0.22)
    out_svg = os.path.join(charts_dir, "comparison_overlay.svg")
    plt.savefig(out_svg, format="svg")
    plt.close(fig)
    return out_svg


if __name__ == "__main__":
    lat = load_csv("latency_ladder_raw.csv")
    bw = load_csv("bandwidth_ladder_raw.csv")
    rf = load_csv("roofline_sweep_raw.csv")
    build_excel_workbook(lat, bw, rf)
    build_clean_github_svgs(lat, bw, rf)
