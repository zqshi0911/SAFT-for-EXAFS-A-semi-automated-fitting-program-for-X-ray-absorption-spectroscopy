"""Hybrid Demeter/IFEFFIT + Python Automated EXAFS Fitting Engine.

Workflows supported:
1. Foil S0^2 Calibration (`mode="foil"`):
   - Fixes coordination number N to known crystallographic degeneracy
   - Runs fast Python global pre-search (FEFF6 + complex chi(R) FFT) to prevent phase-slip local minima
   - Refines with exact Demeter/IFEFFIT multi-k-weight fit (100% Artemis-consistent)
   - Saves calibrated S0^2 to CalibrationStore + exports Athena .prj & Artemis .fpj
2. Sample EXAFS Fitting (`mode="sample"`):
   - Loads calibrated S0^2 from Foil calibration (or user-provided S0^2)
   - Fits coordination numbers (CN), bond lengths (R), Debye-Waller factors (sigma^2), and delta_E0
   - Supports single or multi-shell models from built-in crystals, CIF/POSCAR/XYZ, or synthetic pairs (e.g. pair:Ni-N@1.95)
3. Magnitude-Only |chi(R)| Fitting (`mode="rmag"`):
   - Supports Athena-exported multicolumn |chi(R)| files via FEFF6 + IFEFFIT FFT + SciPy global/local optimization
   - Explicitly flags phase-loss and FT-parameter caveats
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import differential_evolution, least_squares

from .config import FitConfig, IFEFFIT_DK, PathSpec, guess_element_and_edge
from .crystal_db import normalize_formula_to_cod_hill, search_cod
from .demeter_bridge import DemeterBridge
from .feff_engine import (
    FeffPathData,
    eval_feff_path_chi,
    preview_feff_paths,
    run_feff6_for_structure,
    xftf_ifeffit,
)
from .parser import ParsedXASData, inspect_xas_file, resolve_column_for_demeter
from .principles import (
    LIGHT_LIGAND_ELEMENTS,
    ModelEvaluation,
    estimate_n_idp,
    evaluate_and_rank_models,
    plan_anti_overfit_constraints,
    rayleigh_resolution,
)
from .structures import BUILTIN_FOILS, get_default_foil_key


# ---------------------------------------------------------------------------
# Calibration Store (Foil S0^2 persistence for downstream Sample fitting)
# ---------------------------------------------------------------------------
class CalibrationStore:
    """JSON-backed registry of Foil S0^2 calibrations keyed by '<Element>_<Edge>' or custom name."""

    def __init__(self, path: str | Path = "calibrations.json"):
        self.path = Path(path)

    def load_all(self) -> Dict[str, Dict[str, Any]]:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def save_calibration(self, key: str, record: Dict[str, Any]) -> None:
        data = self.load_all()
        data[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self.load_all().get(key)

    def lookup_for_edge(self, element: Optional[str], edge: Optional[str]) -> Optional[Dict[str, Any]]:
        if not element or not edge:
            return None
        return self.get(f"{element}_{edge.upper()}")


# ---------------------------------------------------------------------------
# Unified Fit Result Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class PathFitSummary:
    label: str
    reff: float
    cn: float
    cn_err: float
    r_fit: float
    r_err: float
    delr: float
    delr_err: float
    sigma2: float
    sigma2_err: float
    e0_shift: float
    e0_err: float
    s02: float
    s02_err: float
    nleg: int = 2
    cn_is_fixed: bool = False


@dataclass
class DiagnosticItem:
    level: str        # 'PASS' | 'WARN' | 'FAIL'
    metric: str
    message: str


@dataclass
class AutoFitResult:
    fit_name: str
    mode: str                         # 'foil' | 'sample' | 'rmag'
    backend: str                      # 'demeter_ifeffit' | 'python_feff6_rmag'
    data_file: str
    element: Optional[str]
    edge: Optional[str]
    signal_column: Optional[str]
    structure_info: str
    # Window & preprocessing
    e0_data: Optional[float]
    edge_step: Optional[float]
    kmin: float
    kmax: float
    dk: float
    rmin: float
    rmax: float
    kweights: List[int]
    # Fit statistics
    r_factor: float
    chi_square: float
    reduced_chi_square: float
    n_idp: float
    n_varys: int
    s02: float
    s02_err: float
    s02_is_fixed: bool
    e0_shift: float
    e0_shift_err: float
    # Paths & correlations
    paths: List[PathFitSummary]
    gds_table: List[Dict[str, Any]]
    correlations: Dict[str, float]
    # Diagnostics
    diagnostics: List[DiagnosticItem]
    overall_grade: str                # 'EXCELLENT' | 'GOOD' | 'WARNING' | 'POOR'
    # Curves for plotting & CSV export
    curves: Dict[str, Any]
    path_curves: List[Dict[str, Any]]
    # Saved artifacts
    output_files: Dict[str, str] = field(default_factory=dict)
    demeter_log: str = ""
    notes: List[str] = field(default_factory=list)
    constraints_summary: List[str] = field(default_factory=list)
    smart_fit_actions: List[str] = field(default_factory=list)

    def to_summary_dict(self) -> Dict[str, Any]:
        """Serializable summary without bulky curve arrays."""
        return {
            "fit_name": self.fit_name,
            "mode": self.mode,
            "backend": self.backend,
            "data_file": self.data_file,
            "element": self.element,
            "edge": self.edge,
            "signal_column": self.signal_column,
            "structure_info": self.structure_info,
            "e0_data": self.e0_data,
            "edge_step": self.edge_step,
            "kmin": self.kmin,
            "kmax": self.kmax,
            "dk": self.dk,
            "rmin": self.rmin,
            "rmax": self.rmax,
            "kweights": self.kweights,
            "r_factor": self.r_factor,
            "chi_square": self.chi_square,
            "reduced_chi_square": self.reduced_chi_square,
            "n_idp": self.n_idp,
            "n_varys": self.n_varys,
            "s02": self.s02,
            "s02_err": self.s02_err,
            "s02_is_fixed": self.s02_is_fixed,
            "e0_shift": self.e0_shift,
            "e0_shift_err": self.e0_shift_err,
            "paths": [asdict(p) for p in self.paths],
            "gds_table": self.gds_table,
            "correlations": self.correlations,
            "diagnostics": [asdict(d) for d in self.diagnostics],
            "overall_grade": self.overall_grade,
            "output_files": self.output_files,
            "notes": self.notes,
            "constraints_summary": self.constraints_summary,
            "smart_fit_actions": self.smart_fit_actions,
        }


# ---------------------------------------------------------------------------
# Auto Window Selection & Physical Diagnostics
# ---------------------------------------------------------------------------
def auto_select_k_range_explained(
    k: np.ndarray,
    chi: np.ndarray,
    kmax_data: float,
) -> Tuple[float, float, str]:
    """Automatically choose [kmin, kmax] based on data span and high-k oscillation envelope, with Chinese explanation."""
    kmin = 3.0
    kmax_raw = float(kmax_data)
    # Conservative cap: stay at least 1.0 A^-1 inside kmax_data and <= 12.5 A^-1 to avoid high-k noise inflation
    safe_cap = min(12.5, max(8.0, kmax_raw - 1.0))

    # Check high-k noise/glitch spikes in k^2 * chi(k)
    k = np.asarray(k, dtype=float)
    chi = np.asarray(chi, dtype=float)
    valid = (k >= 3.0) & (k <= safe_cap)
    if np.sum(valid) < 20:
        chosen_kmax = round(safe_cap * 2.0) / 2.0
        reason = (
            f"k_min={kmin:.1f} Å⁻¹（避开近边 XANES 及低 k 多重散射区），"
            f"k_max={chosen_kmax:.1f} Å⁻¹（原始数据延伸至 {kmax_raw:.1f} Å⁻¹，有效点数较少，按距末端预留 1.0 Å⁻¹ 的保守上限截断）。"
        )
        return kmin, float(chosen_kmax), reason

    k2chi = (k[valid] ** 2) * chi[valid]
    kv = k[valid]

    # Baseline signal in 4..8 A^-1
    mid_mask = (kv >= 4.0) & (kv <= 8.0)
    mid_rms = float(np.sqrt(np.mean(k2chi[mid_mask] ** 2))) if np.any(mid_mask) else 1.0

    chosen_kmax = safe_cap
    spike_detected = False
    spike_k: Optional[float] = None
    # Walk downward from safe_cap if a late window has extreme unphysical spike (> 6x mid_rms)
    for k_hi in np.arange(safe_cap, 9.0, -0.5):
        w = (kv >= k_hi - 1.0) & (kv <= k_hi)
        if np.sum(w) >= 5:
            win_max = float(np.max(np.abs(k2chi[w])))
            if mid_rms > 1e-6 and win_max > 6.0 * mid_rms:
                chosen_kmax = k_hi - 1.0
                spike_detected = True
                spike_k = float(k_hi)
            else:
                break

    chosen_kmax = max(8.5, min(safe_cap, round(chosen_kmax * 2.0) / 2.0))

    if spike_detected and spike_k is not None:
        kmax_detail = (
            f"原始数据延伸至 {kmax_raw:.1f} Å⁻¹，但在 k≈{spike_k:.1f} Å⁻¹ 附近检测到 k²χ(k) 高 k 噪声/毛刺明显抬升"
            f"（局部幅值超过中段 RMS 的 6 倍），提前截断以防止 k²/k³ 权重放大噪声误差"
        )
    elif kmax_raw - 1.0 > 12.5:
        kmax_detail = (
            f"原始数据延伸至 {kmax_raw:.1f} Å⁻¹，按常规保守上限 12.5 Å⁻¹ 截断以防止高 k 统计噪声在 k²/k³ 权重下放大误差"
            f"（若高 k 振荡信噪比优良，可手动适当放宽至 {min(14.5, round((kmax_raw - 0.5) * 2.0) / 2.0):.1f} Å⁻¹）"
        )
    else:
        kmax_detail = (
            f"原始数据延伸至 {kmax_raw:.1f} Å⁻¹，末端预留约 1.0 Å⁻¹ 汉宁窗衰减余量以避免截断毛刺与边缘失真"
        )

    reason = (
        f"k_min={kmin:.1f} Å⁻¹（避开近边 XANES 及强多重散射区），"
        f"k_max={chosen_kmax:.1f} Å⁻¹（{kmax_detail}）。"
    )
    return kmin, float(chosen_kmax), reason


def auto_select_k_range(k: np.ndarray, chi: np.ndarray, kmax_data: float) -> Tuple[float, float]:
    """Automatically choose [kmin, kmax] based on data span and high-k oscillation envelope."""
    kmin, kmax, _ = auto_select_k_range_explained(k, chi, kmax_data)
    return kmin, kmax


def auto_select_r_window_explained(
    r: np.ndarray,
    chir_mag: np.ndarray,
    rbkg: float = 1.0,
    target_reffs: Optional[List[float]] = None,
) -> Tuple[float, float, str]:
    """Auto-detect [rmin, rmax] framing ALL fitted coordination shell(s) in |chi(R)| with Chinese explanation."""
    r = np.asarray(r, dtype=float)
    mag = np.asarray(chir_mag, dtype=float)

    # Search for main first-shell peak between max(rbkg + 0.15, 1.1) and 3.5 A
    search_lo = max(rbkg + 0.15, 1.1)
    mask = (r >= search_lo) & (r <= 3.5)
    if not np.any(mask):
        return 1.2, 3.0, f"未在 R=[{search_lo:.2f}, 3.50] Å 区间检测到显著 |χ(R)| 主峰，采用默认拟合窗口 R=[1.20, 3.00] Å。"

    sub_r = r[mask]
    sub_m = mag[mask]
    peak_idx = int(np.argmax(sub_m))
    r_peak = float(sub_r[peak_idx])

    # Walk left from main peak to find true valley minimum (handles heavy-atom Ramsauer-Townsend side-lobes like Pt/Au)
    left_lo_r = max(rbkg + 0.05, r_peak - 1.15)
    left_hi_r = max(left_lo_r + 0.1, r_peak - 0.55)
    left_mask = (r >= left_lo_r) & (r <= left_hi_r)
    if np.any(left_mask):
        sub_lr = r[left_mask]
        sub_lm = mag[left_mask]
        rmin = float(sub_lr[int(np.argmin(sub_lm))])
    else:
        rmin = max(rbkg + 0.05, r_peak - 0.75)

    # Walk right from main peak to find true valley minimum
    right_lo_r = r_peak + 0.50
    right_hi_r = min(4.5, r_peak + 1.05)
    right_mask = (r >= right_lo_r) & (r <= right_hi_r)
    if np.any(right_mask):
        sub_rr = r[right_mask]
        sub_rm = mag[right_mask]
        rmax = float(sub_rr[int(np.argmin(sub_rm))])
    else:
        rmax = r_peak + 0.75

    # Path-aware refinement: frame BOTH shortest shell (e.g., weak M-O/M-N) AND outermost fitted shell,
    # while preventing rmax from swallowing an unfitted next-nearest-neighbor peak!
    valid_reffs = [float(x) for x in (target_reffs or []) if x is not None and float(x) > 0]
    dropped_for_short = False
    min_reff: Optional[float] = None
    max_reff: Optional[float] = None

    if valid_reffs:
        min_reff = min(valid_reffs)
        max_reff = max(valid_reffs)

        # 1. Extend rmin downward if the shortest fitted path sits below the dominant peak (e.g., Pt-O @ 2.0 A vs Pt-Pt @ 2.7 A)
        if min_reff < (r_peak + 0.10):
            short_lo = max(rbkg + 0.05, min_reff - 1.00)
            short_hi = max(short_lo + 0.10, min_reff - 0.65)
            smask = (r >= short_lo) & (r <= short_hi)
            if np.any(smask):
                rmin_short = float(r[smask][int(np.argmin(mag[smask]))])
            else:
                rmin_short = max(rbkg + 0.10, min_reff - 0.85)
            if rmin_short < rmin - 1e-4:
                rmin = rmin_short
                dropped_for_short = True

        # 2. Anchor rmax to the valley right above max_reff (avoiding unfitted outer shells!)
        outer_lo = max(r_peak + 0.40, max_reff + 0.15)
        outer_hi = min(5.5, max_reff + 0.60)
        omask = (r >= outer_lo) & (r <= outer_hi)
        if np.any(omask):
            rmax = float(r[omask][int(np.argmin(mag[omask]))])
        else:
            rmax = min(5.5, max_reff + 0.45)

    rmin = round(max(1.0, rmin), 2)
    rmax = round(min(6.0, max(rmin + 1.40, rmax)), 2)

    peak_desc = f"实验 |χ(R)| 主峰位于 R={r_peak:.2f} Å（未相位校正，对应实际键长约 {r_peak + 0.38:.2f} Å）"
    if valid_reffs and min_reff is not None and max_reff is not None:
        if dropped_for_short:
            rmin_desc = (
                f"r_min={rmin:.2f} Å（所选最短拟合壳层 min Reff={min_reff:.2f} Å，表观峰约 {max(0.8, min_reff - 0.38):.2f} Å，"
                f"自动下探至其左侧谷底并高于 Rbkg={rbkg:.2f} Å，以完整包络轻配体/短键壳层）"
            )
        else:
            rmin_desc = (
                f"r_min={rmin:.2f} Å（定位至主峰左侧谷底，避开 R<{rbkg:.2f} Å 低 R 背景残余并兼容重原子旁瓣，"
                f"可完整覆盖最短拟合壳层 min Reff={min_reff:.2f} Å）"
            )
        rmax_desc = (
            f"r_max={rmax:.2f} Å（锚定在最外层拟合壳层 max Reff={max_reff:.2f} Å 右侧谷底，"
            f"确保完整覆盖全部 {len(valid_reffs)} 条目标路径，同时避免吞入未拟合的高 R 外层散射峰）"
        )
        reason = f"{peak_desc}；{rmin_desc}；{rmax_desc}。"
    else:
        reason = (
            f"{peak_desc}；r_min={rmin:.2f} Å（取主峰左侧谷底，避开 R<{rbkg:.2f} Å 低 R 背景残余并兼容重原子拉姆绍尔-汤森德旁瓣）；"
            f"r_max={rmax:.2f} Å（取主峰右侧谷底以聚焦主配位壳层，避免包含未拟合外层峰；选定散射路径后将按路径 Reff 范围自动微调）。"
        )
    return rmin, rmax, reason


def auto_select_r_window(
    r: np.ndarray,
    chir_mag: np.ndarray,
    rbkg: float = 1.0,
    target_reffs: Optional[List[float]] = None,
) -> Tuple[float, float]:
    """Auto-detect [rmin, rmax] framing ALL fitted coordination shell(s) in |chi(R)| without swallowing unfitted outer shells."""
    rmin, rmax, _ = auto_select_r_window_explained(r, chir_mag, rbkg=rbkg, target_reffs=target_reffs)
    return rmin, rmax


def _detect_ft_peaks(
    r: np.ndarray,
    chir_mag: np.ndarray,
    r_lo: float = 1.0,
    r_hi: float = 5.0,
    max_peaks: int = 6,
) -> List[Dict[str, float]]:
    """Detect top local maxima of |chi(R)| in R in [r_lo, r_hi], sorted by height descending."""
    r_a = np.asarray(r, dtype=float)
    m_a = np.asarray(chir_mag, dtype=float)
    if len(r_a) < 5:
        return []
    in_win = (r_a >= r_lo) & (r_a <= r_hi)
    if not np.any(in_win):
        return []
    max_m = float(np.max(m_a[in_win]))
    if max_m <= 1e-12:
        return []

    raw_peaks: List[Tuple[float, float]] = []
    for i in range(1, len(r_a) - 1):
        if r_a[i] < r_lo or r_a[i] > r_hi:
            continue
        if m_a[i] >= m_a[i - 1] and m_a[i] > m_a[i + 1] and m_a[i] >= 0.12 * max_m:
            raw_peaks.append((float(r_a[i]), float(m_a[i])))

    raw_peaks.sort(key=lambda x: x[1], reverse=True)
    filtered: List[Tuple[float, float]] = []
    for rp, mp in raw_peaks:
        if all(abs(rp - fp_r) >= 0.25 for fp_r, _ in filtered):
            filtered.append((rp, mp))
        if len(filtered) >= max_peaks:
            break
    return [{"r": round(rp, 3), "mag": round(mp, 4)} for rp, mp in filtered]


def evaluate_fit_diagnostics(
    mode: str,
    r_factor: float,
    n_idp: float,
    n_varys: int,
    s02: float,
    e0_shift: float,
    paths: List[PathFitSummary],
    correlations: Dict[str, float],
) -> Tuple[List[DiagnosticItem], str]:
    """Run automated physical & statistical quality checks on an EXAFS fit."""
    diags: List[DiagnosticItem] = []

    # 1. R-factor
    if r_factor < 0.02:
        diags.append(DiagnosticItem("PASS", "R-factor", f"R-factor = {r_factor:.4f} (< 0.02, publication-grade fit)."))
    elif r_factor < 0.05:
        diags.append(DiagnosticItem("WARN", "R-factor", f"R-factor = {r_factor:.4f} (0.02-0.05, acceptable but inspect residuals)."))
    else:
        diags.append(DiagnosticItem("FAIL", "R-factor", f"R-factor = {r_factor:.4f} (> 0.05, poor fit; check model/paths/windows)."))

    # 2. Degrees of freedom (Nyquist-Stern)
    if n_idp > 0:
        ratio = n_varys / n_idp
        if ratio <= 0.75:
            diags.append(DiagnosticItem("PASS", "Degrees of Freedom", f"N_varys={n_varys} / N_idp={n_idp:.1f} ({ratio:.0%}, well-constrained)."))
        elif ratio <= 1.0:
            diags.append(DiagnosticItem("WARN", "Degrees of Freedom", f"N_varys={n_varys} / N_idp={n_idp:.1f} ({ratio:.0%}, close to Nyquist limit)."))
        else:
            diags.append(DiagnosticItem("FAIL", "Degrees of Freedom", f"N_varys={n_varys} exceeds N_idp={n_idp:.1f} (overparameterized!)."))

    # 3. S0^2 check
    if 0.65 <= s02 <= 1.08:
        diags.append(DiagnosticItem("PASS", "S0^2", f"S0^2 = {s02:.3f} (within physical range 0.65-1.08)."))
    elif 0.50 <= s02 <= 1.25:
        diags.append(DiagnosticItem("WARN", "S0^2", f"S0^2 = {s02:.3f} (slightly outside typical 0.70-1.05 range)."))
    else:
        diags.append(DiagnosticItem("FAIL", "S0^2", f"S0^2 = {s02:.3f} (unphysical; check normalization/self-absorption/CN)."))

    # 4. delta_E0 check
    if abs(e0_shift) <= 10.0:
        diags.append(DiagnosticItem("PASS", "Delta E0", f"Delta E0 = {e0_shift:+.2f} eV (within +/-10 eV)."))
    elif abs(e0_shift) <= 15.0:
        diags.append(DiagnosticItem("WARN", "Delta E0", f"Delta E0 = {e0_shift:+.2f} eV (large shift; verify E0 edge alignment)."))
    else:
        diags.append(DiagnosticItem("FAIL", "Delta E0", f"Delta E0 = {e0_shift:+.2f} eV (> 15 eV; possible phase slip or wrong scatterer)."))

    # 5. Per-path sigma^2, delR, and CN checks
    for p in paths:
        if 0.001 <= p.sigma2 <= 0.025:
            diags.append(DiagnosticItem("PASS", f"{p.label} sigma^2", f"sigma^2 = {p.sigma2:.5f} A^2 (physically reasonable)."))
        elif p.sigma2 <= 0.0:
            diags.append(DiagnosticItem("FAIL", f"{p.label} sigma^2", f"sigma^2 = {p.sigma2:.5f} A^2 (negative/zero is unphysical!)."))
        else:
            diags.append(DiagnosticItem("WARN", f"{p.label} sigma^2", f"sigma^2 = {p.sigma2:.5f} A^2 (outside typical 0.001-0.025 A^2)."))

        if abs(p.delr) > 0.25:
            diags.append(DiagnosticItem("WARN", f"{p.label} Delta R", f"Delta R = {p.delr:+.3f} A is large (>0.25 A from Reff={p.reff:.3f} A)."))
        if p.cn <= 0.0:
            diags.append(DiagnosticItem("FAIL", f"{p.label} CN", f"CN = {p.cn:.2f} (non-positive coordination number!)."))
        elif not p.cn_is_fixed and p.cn_err > 0 and (p.cn / p.cn_err) < 1.5:
            diags.append(
                DiagnosticItem(
                    "WARN",
                    f"{p.label} Significance",
                    f"CN = {p.cn:.2f} +/- {p.cn_err:.2f} (< 1.5 sigma significance; possible overfitting — consider removing or constraining path).",
                )
            )

    # 6. High correlations
    high_corr = [(k, v) for k, v in correlations.items() if abs(v) > 0.92]
    if high_corr:
        pairs_str = ", ".join(f"{k} ({v:+.2f})" for k, v in high_corr[:4])
        diags.append(DiagnosticItem("WARN", "Correlations", f"Strong parameter correlation(s): {pairs_str}."))

    # Overall grade
    n_fail = sum(1 for d in diags if d.level == "FAIL")
    n_warn = sum(1 for d in diags if d.level == "WARN")
    if n_fail > 0:
        grade = "POOR"
    elif r_factor < 0.015 and n_warn == 0:
        grade = "EXCELLENT"
    elif r_factor < 0.03 and n_warn <= 2:
        grade = "GOOD"
    else:
        grade = "WARNING"

    return diags, grade


# ---------------------------------------------------------------------------
# Smart Fit Divergence Detector & Human-Readable Constraints Reporter
# ---------------------------------------------------------------------------
def _assess_fit_health(
    paths: List[PathFitSummary],
    r_factor: float,
    e0_shift: float,
    s02: float,
    s02_is_fixed: bool,
) -> Dict[str, Any]:
    """Detect classic EXAFS fit divergence signatures (drifting R, blowing up sigma^2/CN, negative CN)."""
    reasons: List[str] = []
    drift_indices: List[int] = []
    ss_bad_indices: List[int] = []
    cn_bad_indices: List[int] = []

    if not s02_is_fixed and not (0.50 <= s02 <= 1.25):
        reasons.append(f"S0^2={s02:.3f} 超出物理范围")
    if abs(e0_shift) > 14.0:
        reasons.append(f"|ΔE0|={abs(e0_shift):.1f} eV 过大")
    if r_factor > 0.05:
        reasons.append(f"R-factor={r_factor:.4f} (> 0.05)")

    for i, p in enumerate(paths):
        if abs(p.delr) > 0.28:
            drift_indices.append(i)
            reasons.append(f"{p.label} 键长漂移 ΔR={p.delr:+.3f} Å (R={p.r_fit:.3f} Å)")
        if p.sigma2 < 0.0008 or p.sigma2 > 0.025:
            ss_bad_indices.append(i)
            reasons.append(f"{p.label} σ²={p.sigma2*1e3:.2f}×10⁻³ Å² 越界")
        elif (p.sigma2 > 0.016 and p.sigma2_err > 0.5 * p.sigma2) or (
            p.sigma2_err > 1.0 * max(p.sigma2, 1e-4) and p.sigma2_err > 0.005
        ):
            ss_bad_indices.append(i)
            reasons.append(f"{p.label} σ² 误差过大 ({p.sigma2*1e3:.1f}±{p.sigma2_err*1e3:.1f}×10⁻³ Å²)")
        if not p.cn_is_fixed:
            if p.cn <= 0.05 or p.cn > 18.0:
                cn_bad_indices.append(i)
                reasons.append(f"{p.label} 配位数异常 CN={p.cn:.2f}")
            elif p.cn_err > 1.0 * max(p.cn, 0.25) and p.cn_err > 0.45:
                cn_bad_indices.append(i)
                reasons.append(f"{p.label} CN 不确定度过大 ({p.cn:.2f}±{p.cn_err:.2f})")

    n_severe = len(drift_indices) + len(ss_bad_indices) + len(cn_bad_indices) + (1 if abs(e0_shift) > 14.0 else 0)
    healthy = (n_severe == 0 and r_factor <= 0.05)
    # Smaller tuple = better fit
    score = (0 if healthy else 1, n_severe, round(float(r_factor), 6))
    return {
        "healthy": healthy,
        "reasons": reasons,
        "drift_indices": drift_indices,
        "ss_bad_indices": ss_bad_indices,
        "cn_bad_indices": cn_bad_indices,
        "score": score,
    }


def _build_constraints_summary(
    mode: str,
    sig_label: str,
    kmin: float,
    kmax: float,
    rmin: float,
    rmax: float,
    kweights: List[int],
    s02_val: float,
    s02_is_fixed: bool,
    cal_source: str,
    specs: List[PathSpec],
    cn_fixed_list: List[Optional[float]],
    locked_delr_map: Dict[int, float],
    n_varys: int,
    n_idp: float,
    ao_notes: List[str],
    smart_actions: List[str],
    k_reason: Optional[str] = None,
    r_reason: Optional[str] = None,
) -> List[str]:
    """Generate a clear Chinese summary of all fitting parameters, constraints, and smart-fit decisions."""
    lines: List[str] = []
    kw_str = "+".join(f"k^{w}" for w in kweights)
    lines.append(
        f"数据与窗口：通道 [{sig_label}]，k=[{kmin:.1f}, {kmax:.1f}] Å⁻¹ ({kw_str} 联立)，R=[{rmin:.2f}, {rmax:.2f}] Å。"
    )
    if k_reason:
        lines.append(f"自动 k 空间选窗依据：{k_reason}")
    if r_reason:
        lines.append(f"自动 R 空间选窗依据：{r_reason}")
    if s02_is_fixed:
        lines.append(f"振幅因子 S0²：固定为 {s02_val:.4f}（{cal_source}）。")
    else:
        lines.append(f"振幅因子 S0²：标样模式自由拟合（最终 {s02_val:.4f}）。")

    # E0 constraint summary
    e0_groups: Dict[str, List[str]] = {}
    for i, ps in enumerate(specs):
        g = ps.e0_group if ps.share_e0 else f"enot_p{i+1}"
        e0_groups.setdefault(g, []).append(ps.label)
    if len(e0_groups) == 1 and len(specs) > 1:
        gname = next(iter(e0_groups))
        lines.append(f"能移 ΔE₀ 约束：全部 {len(specs)} 条路径共享单一全局能移变量 `{gname}`。")
    elif len(specs) > 1:
        parts = [f"`{g}`({', '.join(lbls)})" for g, lbls in e0_groups.items()]
        lines.append("能移 ΔE₀ 约束：" + "；".join(parts) + "。")

    # sigma^2 constraint summary
    ss_groups: Dict[str, List[str]] = {}
    ss_fixed_parts: List[str] = []
    ss_free_parts: List[str] = []
    for ps in specs:
        if ps.sigma2_fixed is not None:
            ss_fixed_parts.append(f"{ps.label} 固定为 {ps.sigma2_fixed*1e3:.2f}×10⁻³ Å²")
        elif ps.share_sigma2_group:
            ss_groups.setdefault(ps.share_sigma2_group, []).append(ps.label)
        else:
            ss_free_parts.append(ps.label)
    ss_desc: List[str] = []
    for g, lbls in ss_groups.items():
        if len(lbls) >= 2:
            ss_desc.append(f"[{', '.join(lbls)}] 共享 `{g}`")
        else:
            ss_free_parts.extend(lbls)
    ss_desc.extend(ss_fixed_parts)
    if ss_free_parts:
        ss_desc.append(f"[{', '.join(ss_free_parts)}] 独立自由拟合")
    if ss_desc:
        lines.append("德拜-瓦勒因子 σ² 约束：" + "；".join(ss_desc) + "。")

    # CN & delR constraints
    cn_fix_desc = [
        f"{ps.label}={cn_fixed_list[i]:.2f}"
        for i, ps in enumerate(specs)
        if cn_fixed_list[i] is not None
    ]
    if cn_fix_desc:
        lines.append("配位数 CN 约束：固定 " + "，".join(cn_fix_desc) + "；其余路径自由拟合。")
    else:
        lines.append("配位数 CN 约束：全部路径自由拟合（路径 N=1，S0² 栏使用 amp*cn_pX）。")

    dr_desc: List[str] = []
    dr_groups: Dict[str, List[str]] = {}
    for i, ps in enumerate(specs):
        if i in locked_delr_map:
            dr_desc.append(f"{ps.label} 锚定 ΔR={locked_delr_map[i]:+.3f} Å（防止弱壳层漂移）")
        elif ps.share_delr_group:
            dr_groups.setdefault(ps.share_delr_group, []).append(ps.label)
    for g, lbls in dr_groups.items():
        dr_desc.append(f"[{', '.join(lbls)}] 共享 `{g}`")
    if dr_desc:
        lines.append("键长 ΔR 约束：" + "；".join(dr_desc) + "。")

    dof_pct = 100.0 * n_varys / max(n_idp, 1e-6)
    lines.append(f"自由度控制：使用 {n_varys} / {n_idp:.2f} 个独立信息点（占比 {dof_pct:.0f}%，建议 ≤75%）。")

    for n in ao_notes:
        lines.append(f"自动防过拟合触发：{n}")
    for act in smart_actions:
        lines.append(f"智能防发散策略：{act}")
    return lines


# ---------------------------------------------------------------------------
# Fast Python Global Pre-Search (Complex R-space) to avoid IFEFFIT local minima
# ---------------------------------------------------------------------------
def _python_global_presearch_complex_r(
    k_exp: np.ndarray,
    chi_exp: np.ndarray,
    feff_paths: List[FeffPathData],
    mode: str,
    s02_fixed: Optional[float],
    cn_fixed_list: List[Optional[float]],
    kmin: float,
    kmax: float,
    dk: float,
    rmin: float,
    rmax: float,
    kweights: List[int],
    s02_bounds: Tuple[float, float] = (0.55, 1.15),
    e0_bounds: Tuple[float, float] = (-12.0, 12.0),
) -> Dict[str, Any]:
    """Run bounded Differential Evolution on complex chi(R) to find globally optimal initial guesses.

    Parameters vector:
    - Foil mode:   [s02, e0, delr_1, ss_1, delr_2, ss_2, ...]
    - Sample mode: [e0, cn_1, delr_1, ss_1, cn_2, delr_2, ss_2, ...]
    """
    k_uni = np.arange(0, 400) * IFEFFIT_DK
    kw_list = sorted(set(int(w) for w in kweights)) or [2]

    # Precompute target complex chi(R) for each kweight
    targets = []
    for kw in kw_list:
        r_grid, chir_exp = xftf_ifeffit(k_exp, chi_exp, kmin=kmin, kmax=kmax, dk=dk, kweight=kw)
        rmask = (r_grid >= rmin) & (r_grid <= rmax)
        norm_sq = float(np.sum(np.abs(chir_exp[rmask]) ** 2)) + 1e-12
        targets.append((kw, rmask, chir_exp[rmask], norm_sq))

    n_paths = len(feff_paths)
    bounds: List[Tuple[float, float]] = []
    if mode == "foil":
        bounds.append(s02_bounds)
        bounds.append(e0_bounds)
        for _ in range(n_paths):
            bounds.append((-0.20, 0.20))      # delr
            bounds.append((0.0015, 0.020))    # sigma2
    else:
        bounds.append(e0_bounds)
        for i in range(n_paths):
            if cn_fixed_list[i] is None:
                bounds.append((0.3, 14.0))    # CN
            bounds.append((-0.25, 0.25))      # delr
            bounds.append((0.0015, 0.025))    # sigma2

    def unpack(x: np.ndarray) -> Tuple[float, float, List[Tuple[float, float, float]]]:
        idx = 0
        if mode == "foil":
            s02 = float(x[idx]); idx += 1
            e0 = float(x[idx]); idx += 1
            pvals = []
            for i in range(n_paths):
                cn = float(cn_fixed_list[i] if cn_fixed_list[i] is not None else feff_paths[i].degen)
                dr = float(x[idx]); ss = float(x[idx + 1]); idx += 2
                pvals.append((cn, dr, ss))
            return s02, e0, pvals
        else:
            s02 = float(s02_fixed if s02_fixed is not None else 0.85)
            e0 = float(x[idx]); idx += 1
            pvals = []
            for i in range(n_paths):
                if cn_fixed_list[i] is None:
                    cn = float(x[idx]); idx += 1
                else:
                    cn = float(cn_fixed_list[i])
                dr = float(x[idx]); ss = float(x[idx + 1]); idx += 2
                pvals.append((cn, dr, ss))
            return s02, e0, pvals

    def objective(x: np.ndarray) -> float:
        s02, e0, pvals = unpack(x)
        chi_mod = np.zeros_like(k_uni)
        for fp, (cn, dr, ss) in zip(feff_paths, pvals):
            chi_mod += eval_feff_path_chi(fp, k_uni, amp_factor=s02 * cn, e0_shift=e0, delr=dr, sigma2=ss)

        loss = 0.0
        for kw, rmask, chir_t, norm_sq in targets:
            _, chir_m = xftf_ifeffit(k_uni, chi_mod, kmin=kmin, kmax=kmax, dk=dk, kweight=kw)
            diff = chir_m[rmask] - chir_t
            loss += float(np.sum(np.abs(diff) ** 2)) / norm_sq
        return loss / len(targets)

    res = differential_evolution(
        objective,
        bounds=bounds,
        seed=42,
        maxiter=45,
        popsize=10,
        tol=1e-3,
        polish=True,
    )
    s02_opt, e0_opt, pvals_opt = unpack(res.x)
    return {
        "s02": s02_opt,
        "e0": e0_opt,
        "paths": [{"cn": cn, "delr": dr, "sigma2": ss} for cn, dr, ss in pvals_opt],
        "presearch_rfactor": float(res.fun),
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
class AutoEXAFSFitter:
    """High-level automated synchrotron EXAFS fitting engine."""

    def __init__(
        self,
        demeter_base: Optional[str] = None,
        calibration_file: str | Path = "calibrations.json",
    ):
        self.demeter_base = demeter_base
        self._bridge: Optional[DemeterBridge] = None
        try:
            self._bridge = DemeterBridge(demeter_base=demeter_base)
        except FileNotFoundError:
            self._bridge = None
        self.calibrations = CalibrationStore(calibration_file)

    @property
    def bridge(self) -> DemeterBridge:
        if self._bridge is None:
            self._bridge = DemeterBridge(demeter_base=self.demeter_base)
        return self._bridge

    @bridge.setter
    def bridge(self, value: Optional[DemeterBridge]) -> None:
        self._bridge = value

    def set_demeter_base(self, demeter_base: Optional[str]) -> None:
        """Update Demeter base directory at runtime without restarting."""
        self.demeter_base = demeter_base
        if self._bridge is not None and hasattr(self._bridge, "set_demeter_base"):
            self._bridge.set_demeter_base(demeter_base)
        else:
            try:
                self._bridge = DemeterBridge(demeter_base=demeter_base)
            except FileNotFoundError:
                self._bridge = None

    def inspect(self, file_path: str | Path) -> ParsedXASData:
        parsed = inspect_xas_file(file_path)
        if parsed.data_kind == "athena_prj":
            parsed.prj_groups = self.bridge.inspect_prj(file_path)
            if parsed.prj_groups:
                parsed.recommended_signal_col = parsed.prj_groups[0]
        return parsed

    def preview_spectra(
        self,
        file_path: str | Path,
        column_mode: str = "auto",
        signal_column: Optional[str] = None,
        prj_group: Optional[str] = None,
        e0: Optional[float] = None,
        rbkg: float = 1.0,
        kmin: Optional[float] = None,
        kmax: Optional[float] = None,
        dk: float = 1.0,
        kweight: int = 2,
        target_reffs: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Pre-fit k-space & R-space preview with explicit Chinese auto-window explanations."""
        parsed = self.inspect(file_path)
        notes = list(parsed.notes)
        kw = int(kweight) if kweight is not None else 2
        dk_val = float(dk) if dk is not None else 1.0
        rbkg_val = float(rbkg) if rbkg is not None else 1.0

        # Branch A: Magnitude-only |chi(R)| file (no raw XANES or chi(k))
        if parsed.data_kind == "chi_r_mag":
            sig_col = signal_column or parsed.recommended_signal_col
            if sig_col and str(sig_col).isdigit():
                col_idx = int(sig_col) - 1
                if 1 <= col_idx < len(parsed.columns):
                    sig_col = parsed.columns[col_idx]
            if sig_col not in parsed.y_columns:
                matches = [c for c in parsed.y_columns if sig_col and sig_col.lower() in c.lower()]
                sig_col = matches[0] if matches else next(iter(parsed.y_columns))

            r_arr = np.asarray(parsed.x_array, dtype=float)
            mag_arr = np.asarray(parsed.y_columns[sig_col], dtype=float)
            eff_kmin = float(kmin) if kmin is not None else 3.0
            eff_kmax = float(kmax) if kmax is not None else 12.0
            auto_rmin, auto_rmax, r_reason = auto_select_r_window_explained(
                r_arr, mag_arr, rbkg=rbkg_val, target_reffs=target_reffs
            )
            k_reason = (
                f"当前文件为 Athena 导出的纯幅值 |χ(R)| 数据（缺少原始 μ(E) 与 k 空间 χ(k) 曲线），"
                f"无法直接评估高 k 噪声；拟合参考 FT 窗口预设为 k=[{eff_kmin:.1f}, {eff_kmax:.1f}] Å⁻¹"
                f"（请确认与 Athena 导出该 |χ(R)| 时所用 k 范围一致）。"
            )
            n_idp = estimate_n_idp(eff_kmin, eff_kmax, auto_rmin, auto_rmax)
            rayleigh_dr = rayleigh_resolution(eff_kmin, eff_kmax)
            ft_peaks = _detect_ft_peaks(r_arr, mag_arr, r_lo=1.0, r_hi=5.0)
            rmask = r_arr <= 6.5
            if not np.any(rmask):
                rmask = np.ones_like(r_arr, dtype=bool)
            notes.append("纯幅值 |χ(R)| 文件不包含原始 k 空间与 XANES 曲线，仅展示 R 空间 |χ(R)| 预览。")

            return {
                "data_kind": parsed.data_kind,
                "element": parsed.element,
                "edge": parsed.edge,
                "signal_column": sig_col,
                "e0": None,
                "edge_step": None,
                "kmax_data": None,
                "rbkg": rbkg_val,
                "kweight": kw,
                "effective_window": {"kmin": round(eff_kmin, 2), "kmax": round(eff_kmax, 2), "dk": dk_val},
                "recommended": {
                    "kmin": round(eff_kmin, 2),
                    "kmax": round(eff_kmax, 2),
                    "rmin": round(auto_rmin, 2),
                    "rmax": round(auto_rmax, 2),
                    "k_reason": k_reason,
                    "r_reason": r_reason,
                    "n_idp": round(float(n_idp), 2),
                    "rayleigh_dr": round(float(rayleigh_dr), 3),
                },
                "ft_peaks": ft_peaks,
                "curves": {
                    "energy": [],
                    "norm": [],
                    "k": [],
                    "chi": [],
                    "r": [round(float(v), 5) for v in r_arr[rmask]],
                    "chir_mag": [round(float(v), 6) for v in mag_arr[rmask]],
                    "chir_re": [],
                },
                "notes": notes,
            }

        # Branch B: Raw xmu / athena_prj / chi_k via Demeter AUTOBK preprocessing
        if parsed.data_kind == "xmu":
            e_expr, num_expr, den_expr, use_ln = resolve_column_for_demeter(
                parsed, column_mode=column_mode, signal_column=signal_column
            )
            sig_label = signal_column or num_expr
            if not signal_column and parsed.channel_comparison and parsed.channel_comparison.get("has_both"):
                if column_mode == "fluorescence":
                    sig_label = parsed.channel_comparison["fluorescence"]["column"]
                elif column_mode == "transmission":
                    sig_label = parsed.channel_comparison["transmission"]["column"]
                else:
                    sig_label = parsed.recommended_signal_col or num_expr
            elif not signal_column:
                sig_label = parsed.recommended_signal_col or num_expr
        else:
            e_expr, num_expr, den_expr, use_ln = "$1", "$2", "1", False
            sig_label = prj_group or parsed.recommended_signal_col or "chi"

        pre_data_cfg: Dict[str, Any] = {
            "file": parsed.file_path,
            "data_kind": parsed.data_kind,
            "name": re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(parsed.file_path).stem) or "preview",
            "energy_expr": e_expr,
            "numerator_expr": num_expr,
            "denominator_expr": den_expr,
            "use_ln": use_ln,
            "prj_group": prj_group,
            "rbkg": rbkg_val,
            "dk": dk_val,
            "kwindow": "hanning",
            "kweights": [kw],
        }
        if e0 is not None:
            pre_data_cfg["e0"] = float(e0)
        if kmin is not None:
            pre_data_cfg["kmin"] = float(kmin)
        if kmax is not None:
            pre_data_cfg["kmax"] = float(kmax)

        pre = self.bridge.preprocess(pre_data_cfg)
        k_arr = np.asarray(pre.get("k", []), dtype=float)
        chi_arr = np.asarray(pre.get("chi", []), dtype=float)
        kmax_data = float(pre.get("kmax_data") or (float(np.max(k_arr)) if len(k_arr) else 12.0))
        e0_val = float(pre["e0"]) if pre.get("e0") is not None else parsed.e0_est
        edge_step_val = float(pre["edge_step"]) if pre.get("edge_step") is not None else parsed.edge_step_est

        element = parsed.element
        edge = parsed.edge
        if (not element or not edge) and e0_val is not None:
            el_g, ed_g, _ = guess_element_and_edge(e0_val)
            element = element or el_g
            edge = edge or ed_g

        auto_kmin, auto_kmax, k_reason = auto_select_k_range_explained(k_arr, chi_arr, kmax_data)
        eff_kmin = float(kmin) if kmin is not None else auto_kmin
        eff_kmax = float(kmax) if kmax is not None else auto_kmax

        r_grid, chir_c = xftf_ifeffit(
            k_arr,
            chi_arr,
            kmin=eff_kmin,
            kmax=eff_kmax,
            dk=dk_val,
            kweight=kw,
        )
        chir_mag = np.abs(chir_c)
        chir_re = np.real(chir_c)

        auto_rmin, auto_rmax, r_reason = auto_select_r_window_explained(
            r_grid, chir_mag, rbkg=rbkg_val, target_reffs=target_reffs
        )
        n_idp = estimate_n_idp(eff_kmin, eff_kmax, auto_rmin, auto_rmax)
        rayleigh_dr = rayleigh_resolution(eff_kmin, eff_kmax)
        ft_peaks = _detect_ft_peaks(r_grid, chir_mag, r_lo=1.0, r_hi=5.0)

        # Compact curve slices for responsive frontend rendering
        energy_raw = pre.get("energy") or []
        norm_raw = pre.get("norm") or []
        if len(energy_raw) > 800:
            step = max(1, len(energy_raw) // 600)
            energy_out = [round(float(v), 3) for v in energy_raw[::step]]
            norm_out = [round(float(v), 5) for v in norm_raw[::step]]
        else:
            energy_out = [round(float(v), 3) for v in energy_raw]
            norm_out = [round(float(v), 5) for v in norm_raw]

        k_lim = min(18.0, max(kmax_data + 1.0, eff_kmax + 1.0))
        kmask = (k_arr >= 0.0) & (k_arr <= k_lim) if len(k_arr) else np.array([], dtype=bool)
        k_out = [round(float(v), 4) for v in k_arr[kmask]] if len(k_arr) else []
        chi_out = [round(float(v), 6) for v in chi_arr[kmask]] if len(chi_arr) else []

        rmask = r_grid <= 6.5
        r_out = [round(float(v), 5) for v in r_grid[rmask]]
        chir_mag_out = [round(float(v), 6) for v in chir_mag[rmask]]
        chir_re_out = [round(float(v), 6) for v in chir_re[rmask]]

        return {
            "data_kind": parsed.data_kind,
            "element": element,
            "edge": edge,
            "signal_column": sig_label,
            "e0": round(float(e0_val), 3) if e0_val is not None else None,
            "edge_step": round(float(edge_step_val), 5) if edge_step_val is not None else None,
            "kmax_data": round(float(kmax_data), 3),
            "rbkg": rbkg_val,
            "kweight": kw,
            "effective_window": {"kmin": round(eff_kmin, 2), "kmax": round(eff_kmax, 2), "dk": dk_val},
            "recommended": {
                "kmin": round(auto_kmin, 2),
                "kmax": round(auto_kmax, 2),
                "rmin": round(auto_rmin, 2),
                "rmax": round(auto_rmax, 2),
                "k_reason": k_reason,
                "r_reason": r_reason,
                "n_idp": round(float(n_idp), 2),
                "rayleigh_dr": round(float(rayleigh_dr), 3),
            },
            "ft_peaks": ft_peaks,
            "curves": {
                "energy": energy_out,
                "norm": norm_out,
                "k": k_out,
                "chi": chi_out,
                "r": r_out,
                "chir_mag": chir_mag_out,
                "chir_re": chir_re_out,
            },
            "notes": notes,
        }

    def search_crystals(
        self,
        formula: str,
        spacegroup: Optional[str] = None,
        mineral: Optional[str] = None,
        max_results: int = 15,
    ) -> Dict[str, Any]:
        """Step 2A: Search COD online for candidate crystal structures using natural or Hill formula."""
        hill = normalize_formula_to_cod_hill(formula)
        hits = search_cod(formula=formula, spacegroup=spacegroup, mineral=mineral, max_results=max_results)
        items = []
        for h in hits:
            cid = str(h.get("file", ""))
            items.append({
                "cod_id": cid,
                "source": f"cod:{cid}",
                "formula": (h.get("formula") or "").strip(),
                "sg": (h.get("sg") or "").strip(),
                "a": h.get("a"),
                "b": h.get("b"),
                "c": h.get("c"),
                "mineral": (h.get("mineral") or "").strip(),
                "year": h.get("year"),
                "title": (h.get("title") or "").strip(),
            })
        return {
            "query": formula,
            "hill_formula": hill,
            "spacegroup": spacegroup,
            "count": len(items),
            "entries": items,
        }

    def preview_paths(
        self,
        structure_source: str,
        absorber: str,
        edge: str = "K",
        rmax: float = 5.0,
        rmin_win: Optional[float] = None,
        rmax_win: Optional[float] = None,
        max_paths: int = 60,
    ) -> Dict[str, Any]:
        """Step 2B: Resolve crystal structure, run FEFF6, and return inspectable scattering paths before fitting."""
        return preview_feff_paths(
            structure_source=structure_source,
            absorber=absorber,
            edge=edge,
            rmax=rmax,
            rmin_win=rmin_win,
            rmax_win=rmax_win,
            max_paths=max_paths,
            demeter_base=self.demeter_base,
        )

    def run(self, cfg: FitConfig) -> AutoFitResult:
        """Execute an automated EXAFS fit according to FitConfig."""
        parsed = self.inspect(cfg.data_file)

        # Dispatch magnitude-only |chi(R)| files automatically
        if parsed.data_kind == "chi_r_mag" or cfg.mode == "rmag":
            return self._run_rmag_fit(cfg, parsed)

        return self._run_demeter_hybrid_fit(cfg, parsed)

    def _resolve_paths_and_feff(
        self,
        cfg: FitConfig,
        element: str,
        edge: str,
        work_feff_root: Path,
    ) -> Tuple[List[Dict[str, Any]], List[FeffPathData], str]:
        """Prepare FEFF6 inputs and PathSpecs for all paths in the fit."""
        work_feff_root.mkdir(parents=True, exist_ok=True)
        feff_cache: Dict[str, Tuple[Path, Path, List[FeffPathData]]] = {}

        def get_feff_for(source: str) -> Tuple[Path, Path, List[FeffPathData]]:
            if source not in feff_cache:
                safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(source).stem if Path(source).exists() else source)
                fdir = work_feff_root / f"feff_{len(feff_cache) + 1}_{safe_name}"
                finp, fpaths = run_feff6_for_structure(
                    structure_source=source,
                    absorber=element,
                    edge=edge,
                    work_dir=fdir,
                    rmax=5.5,
                    demeter_base=self.demeter_base,
                )
                feff_cache[source] = (finp, fdir, fpaths)
            return feff_cache[source]

        # Build default path list if user didn't specify explicit paths
        path_specs = list(cfg.paths)
        default_source = cfg.structure or get_default_foil_key(element)
        if not path_specs:
            if not default_source:
                raise ValueError(
                    f"No structure provided and no built-in default foil found for element '{element}'. "
                    "Please provide a CIF/POSCAR/XYZ file, built-in key, or 'pair:M-L@R' specification."
                )
            finp, fdir, fpaths = get_feff_for(default_source)
            # Pick the first n_shells single-scattering paths (or all top paths up to n_shells)
            ss_paths = [p for p in fpaths if p.nleg == 2]
            chosen = ss_paths[: max(1, cfg.n_shells)] if ss_paths else fpaths[: max(1, cfg.n_shells)]
            for fp in chosen:
                path_specs.append(
                    PathSpec(
                        label=fp.label,
                        structure_source=default_source,
                        path_index=fp.path_index,
                        cn_fixed=fp.degen if cfg.mode == "foil" else None,
                        cn_init=fp.degen if cfg.mode == "foil" else min(6.0, fp.degen),
                    )
                )

        resolved_entries: List[Dict[str, Any]] = []
        feff_path_objs: List[FeffPathData] = []
        sources_used: List[str] = []

        for idx, ps in enumerate(path_specs, start=1):
            src = ps.structure_source or default_source
            if not src and ps.scatterer:
                r_guess = ps.approx_r or 2.00
                src = f"pair:{element}-{ps.scatterer}@{r_guess:.3f}"
            if not src:
                raise ValueError(f"Path '{ps.label}' has no structure_source or scatterer.")

            finp, fdir, fpaths = get_feff_for(src)
            sources_used.append(src)

            # If scatterer or approx_r is specified on a real crystal/slab, pick the closest matching single-scattering path
            fp = None
            if (ps.scatterer or ps.approx_r is not None) and not src.lower().startswith("pair:"):
                cands = [p for p in fpaths if p.nleg == 2]
                if ps.scatterer:
                    scat_cands = [
                        p for p in cands
                        if re.match(rf"^[A-Za-z]+-{re.escape(ps.scatterer)}\b", p.label)
                    ]
                    if scat_cands:
                        cands = scat_cands
                if cands:
                    if ps.approx_r is not None:
                        fp = min(cands, key=lambda p: abs(p.reff - float(ps.approx_r)))
                    else:
                        fp = cands[0]

            if fp is None:
                pidx = ps.path_index
                if pidx < 1 or pidx > len(fpaths):
                    raise ValueError(f"Path index {pidx} out of range for structure '{src}' (has {len(fpaths)} paths).")
                fp = fpaths[pidx - 1]
            feff_path_objs.append(fp)

            resolved_entries.append({
                "spec": ps,
                "feff_inp": finp,
                "feff_dir": fdir,
                "feff_data": fp,
                "idx": idx,
            })

        struct_desc = ", ".join(dict.fromkeys(sources_used))
        return resolved_entries, feff_path_objs, struct_desc

    def _run_demeter_hybrid_fit(self, cfg: FitConfig, parsed: ParsedXASData) -> AutoFitResult:
        """Full hybrid Athena/AUTOBK + Python Global Pre-Search + Demeter/IFEFFIT Fit."""
        notes = list(parsed.notes)
        element = cfg.element or parsed.element
        edge = (cfg.edge or parsed.edge or "K").upper()
        if not element:
            raise ValueError("Could not auto-detect absorbing element; please specify `element` (e.g. 'Ni', 'Pt').")

        fit_name = cfg.name or f"{Path(cfg.data_file).stem}_{cfg.mode}"
        safe_fit_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", fit_name)
        out_dir = Path(cfg.output_dir) / safe_fit_name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Resolve column mapping for Demeter
        if parsed.data_kind == "xmu":
            e_expr, num_expr, den_expr, use_ln = resolve_column_for_demeter(
                parsed, column_mode=cfg.column_mode, signal_column=cfg.signal_column
            )
            sig_label = cfg.signal_column or num_expr
            if not cfg.signal_column and parsed.channel_comparison and parsed.channel_comparison.get("has_both"):
                if cfg.column_mode == "fluorescence":
                    sig_label = parsed.channel_comparison["fluorescence"]["column"]
                elif cfg.column_mode == "transmission":
                    sig_label = parsed.channel_comparison["transmission"]["column"]
                else:
                    sig_label = parsed.recommended_signal_col or num_expr
            elif not cfg.signal_column:
                sig_label = parsed.recommended_signal_col or num_expr
        else:
            e_expr, num_expr, den_expr, use_ln = "$1", "$2", "1", False
            sig_label = cfg.prj_group or parsed.recommended_signal_col or "chi"

        # 1. Resolve FEFF6 paths
        resolved_entries, feff_paths, struct_desc = self._resolve_paths_and_feff(
            cfg, element, edge, out_dir / "feff"
        )

        # 2. Initial Demeter/Athena preprocessing to get AUTOBK chi(k) & chi(R)
        pre_data_cfg: Dict[str, Any] = {
            "file": parsed.file_path,
            "data_kind": parsed.data_kind,
            "name": safe_fit_name,
            "energy_expr": e_expr,
            "numerator_expr": num_expr,
            "denominator_expr": den_expr,
            "use_ln": use_ln,
            "prj_group": cfg.prj_group,
            "rbkg": cfg.rbkg,
            "dk": cfg.dk,
            "kwindow": cfg.kwindow,
            "kweights": cfg.kweights,
        }
        if cfg.e0 is not None:
            pre_data_cfg["e0"] = float(cfg.e0)
        if cfg.kmin is not None:
            pre_data_cfg["kmin"] = float(cfg.kmin)
        if cfg.kmax is not None:
            pre_data_cfg["kmax"] = float(cfg.kmax)

        pre = self.bridge.preprocess(pre_data_cfg)
        k_arr = np.asarray(pre["k"], dtype=float)
        chi_arr = np.asarray(pre["chi"], dtype=float)
        kmax_data = float(pre["kmax_data"])

        # Auto-select k-range if not specified
        auto_kmin, auto_kmax, k_reason = auto_select_k_range_explained(k_arr, chi_arr, kmax_data)
        kmin = float(cfg.kmin) if cfg.kmin is not None else auto_kmin
        kmax = float(cfg.kmax) if cfg.kmax is not None else auto_kmax

        # Compute R-space magnitude at chosen k-range for auto R-window detection
        plot_kw = max(cfg.kweights) if cfg.kweights else 2
        r_tmp, chir_tmp = xftf_ifeffit(k_arr, chi_arr, kmin=kmin, kmax=kmax, dk=cfg.dk, kweight=plot_kw)
        auto_rmin, auto_rmax, r_reason = auto_select_r_window_explained(
            r_tmp, np.abs(chir_tmp), rbkg=cfg.rbkg, target_reffs=[fp.reff for fp in feff_paths]
        )
        rmin = float(cfg.rmin) if cfg.rmin is not None else auto_rmin
        rmax = float(cfg.rmax) if cfg.rmax is not None else auto_rmax

        used_auto_k = (cfg.kmin is None or cfg.kmax is None)
        used_auto_r = (cfg.rmin is None or cfg.rmax is None)
        if used_auto_k:
            notes.append(f"Auto-selected k-range: [{kmin:.1f}, {kmax:.1f}] A^-1 (data kmax={kmax_data:.1f} A^-1).")
        if used_auto_r:
            notes.append(f"Auto-selected R-window: [{rmin:.2f}, {rmax:.2f}] A.")

        # 3. Determine S0^2 strategy (Foil calibration vs Sample fitting)
        s02_is_fixed = (cfg.mode == "sample")
        s02_value_fixed = cfg.s02_fixed
        cal_source_desc = "手动指定"
        if s02_is_fixed and s02_value_fixed is None:
            cal = None
            if cfg.calibration_name:
                cal = self.calibrations.get(cfg.calibration_name)
            if cal is None:
                cal = self.calibrations.lookup_for_edge(element, edge)
            if cal is not None:
                s02_value_fixed = float(cal["s02"])
                cal_source_desc = f"来自标定库 `{cal.get('key', cfg.calibration_name or element)}`"
                notes.append(
                    f"Loaded Foil calibration S0^2 = {s02_value_fixed:.4f} (from {cal.get('foil_file', 'saved profile')})."
                )
            else:
                s02_value_fixed = 0.85
                cal_source_desc = "未找到标定记录，默认 0.85"
                notes.append(
                    f"WARNING: No Foil S0^2 calibration found for {element} {edge}-edge; using default S0^2 = 0.85. "
                    "Fit a reference Foil first for accurate coordination numbers!"
                )

        cn_fixed_list: List[Optional[float]] = []
        for entry in resolved_entries:
            ps: PathSpec = entry["spec"]
            fp: FeffPathData = entry["feff_data"]
            if cfg.mode == "foil":
                cn_fixed_list.append(ps.cn_fixed if ps.cn_fixed is not None else fp.degen)
            else:
                cn_fixed_list.append(ps.cn_fixed)  # Usually None -> floated CN

        # 3b. Principled Anti-Overfitting DOF Guard (auto_constrain)
        ao_notes: List[str] = []
        if cfg.auto_constrain and len(resolved_entries) >= 2:
            raw_specs = [e["spec"] for e in resolved_entries]
            feff_labels = [e["feff_data"].label for e in resolved_entries]
            cn_fix_bools = [c is not None for c in cn_fixed_list]
            constrained_specs, ao_notes = plan_anti_overfit_constraints(
                mode=cfg.mode,
                paths=raw_specs,
                feff_labels=feff_labels,
                cn_fixed_flags=cn_fix_bools,
                kmin=kmin,
                kmax=kmax,
                rmin=rmin,
                rmax=rmax,
                max_dof_ratio=cfg.max_dof_ratio,
            )
            for e, cs in zip(resolved_entries, constrained_specs):
                e["spec"] = cs
            notes.extend(ao_notes)

        # 4. Stage A: Fast Python Global Pre-Search to find global phase basin
        init_s02 = float(cfg.s02_init)
        init_e0 = float(cfg.e0_init)
        init_paths = [
            {
                "cn": float(cn_fixed_list[i] if cn_fixed_list[i] is not None else resolved_entries[i]["spec"].cn_init),
                "delr": float(resolved_entries[i]["spec"].r_shift_init),
                "sigma2": float(resolved_entries[i]["spec"].sigma2_init),
            }
            for i in range(len(resolved_entries))
        ]
        user_init_paths = copy.deepcopy(init_paths)

        if cfg.global_presearch:
            pre_opt = _python_global_presearch_complex_r(
                k_exp=k_arr,
                chi_exp=chi_arr,
                feff_paths=feff_paths,
                mode=cfg.mode,
                s02_fixed=s02_value_fixed,
                cn_fixed_list=cn_fixed_list,
                kmin=kmin,
                kmax=kmax,
                dk=cfg.dk,
                rmin=rmin,
                rmax=rmax,
                kweights=cfg.kweights,
                s02_bounds=cfg.s02_bounds,
                e0_bounds=cfg.e0_bounds,
            )
            init_s02 = pre_opt["s02"]
            init_e0 = pre_opt["e0"]
            init_paths = pre_opt["paths"]
            notes.append(
                f"Global pre-search converged (S0^2={init_s02:.3f}, dE0={init_e0:+.2f} eV, coarse R-factor={pre_opt['presearch_rfactor']:.4f}) -> refining in Demeter/IFEFFIT."
            )

        # 5. Stage B: Exact Demeter / IFEFFIT Refinement (with Smart Anti-Divergence Staged Recovery)
        fit_data_cfg = dict(pre_data_cfg)
        fit_data_cfg.update({
            "kmin": kmin,
            "kmax": kmax,
            "rmin": rmin,
            "rmax": rmax,
            "dr": cfg.dr,
            "rwindow": cfg.rwindow,
            "fit_space": cfg.fit_space,
            "kweights": cfg.kweights,
        })

        prj_path = out_dir / f"{safe_fit_name}.prj" if cfg.save_demeter_projects else None
        fpj_path = out_dir / f"{safe_fit_name}.fpj" if cfg.save_demeter_projects else None
        log_path = out_dir / f"{safe_fit_name}_demeter.log"

        def _execute_demeter_attempt(
            specs_cur: List[PathSpec],
            s02_guess: float,
            e0_guess: float,
            paths_guess: List[Dict[str, float]],
            locked_delr_map: Optional[Dict[int, float]] = None,
            write_artifacts: bool = False,
        ) -> Dict[str, Any]:
            lmap = dict(locked_delr_map or {})
            gds_cfg: List[Dict[str, Any]] = []
            if s02_is_fixed:
                gds_cfg.append({"gds": "set", "name": "amp", "mathexp": f"{s02_value_fixed:.6f}"})
            else:
                gds_cfg.append({"gds": "guess", "name": "amp", "mathexp": f"{s02_guess:.6f}"})

            created_gds = {"amp"}

            def add_gds_once(gds_type: str, name: str, val: float) -> None:
                if name not in created_gds:
                    gds_cfg.append({"gds": gds_type, "name": name, "mathexp": f"{val:.6f}"})
                    created_gds.add(name)

            add_gds_once("guess", "enot", e0_guess)

            demeter_paths_cfg: List[Dict[str, Any]] = []
            path_param_map: List[Dict[str, str]] = []

            for i, (entry, ps) in enumerate(zip(resolved_entries, specs_cur)):
                fp: FeffPathData = entry["feff_data"]
                ip = paths_guess[i]
                tag = f"p{i + 1}"

                e0_name = ps.e0_group if ps.share_e0 else f"enot_{tag}"
                add_gds_once("guess", e0_name, e0_guess)

                if i in lmap:
                    delr_var = f"dr_{tag}"
                    add_gds_once("set", delr_var, float(lmap[i]))
                    delr_expr = delr_var
                elif ps.share_delr_group:
                    delr_expr = ps.share_delr_group
                    if re.match(r"^[A-Za-z_]\w*$", delr_expr):
                        add_gds_once("guess", delr_expr, ip["delr"])
                    elif "alpha" in delr_expr:
                        add_gds_once("guess", "alpha", ip["delr"] / max(fp.reff, 1.0))
                    delr_var = delr_expr
                else:
                    delr_var = f"dr_{tag}"
                    add_gds_once("guess", delr_var, ip["delr"])
                    delr_expr = delr_var

                if ps.sigma2_fixed is not None:
                    ss_var = f"ss_{tag}"
                    add_gds_once("set", ss_var, float(ps.sigma2_fixed))
                elif ps.share_sigma2_group:
                    ss_var = ps.share_sigma2_group
                    add_gds_once("guess", ss_var, ip["sigma2"])
                else:
                    ss_var = f"ss_{tag}"
                    add_gds_once("guess", ss_var, ip["sigma2"])

                if cn_fixed_list[i] is not None:
                    n_override = float(cn_fixed_list[i])
                    s02_expr = "amp"
                    cn_var = ""
                else:
                    n_override = 1.0
                    cn_var = f"cn_{tag}"
                    add_gds_once("guess", cn_var, ip["cn"])
                    s02_expr = f"amp * {cn_var}"

                m_scat = re.match(r"^[A-Za-z]+-([A-Za-z]+)\b", fp.label)
                target_scat = ps.scatterer or (m_scat.group(1) if m_scat else "")

                demeter_paths_cfg.append({
                    "label": ps.label,
                    "feff_inp": str(entry["feff_inp"]),
                    "feff_dir": str(entry["feff_dir"]),
                    "path_index": fp.path_index,
                    "target_reff": fp.reff,
                    "target_nleg": fp.nleg,
                    "target_scatterer": target_scat,
                    "n_override": n_override,
                    "s02_expr": s02_expr,
                    "e0_expr": e0_name,
                    "delr_expr": delr_expr,
                    "sigma2_expr": ss_var,
                })
                path_param_map.append({
                    "cn_var": cn_var,
                    "cn_fixed": str(cn_fixed_list[i]) if cn_fixed_list[i] is not None else "",
                    "e0_var": e0_name,
                    "delr_var": delr_var,
                    "ss_var": ss_var,
                })

            dres_loc = self.bridge.fit(
                data_cfg=fit_data_cfg,
                paths_cfg=demeter_paths_cfg,
                gds_cfg=gds_cfg,
                fit_name=safe_fit_name,
                plot_kweight=plot_kw,
                save_prj=prj_path if write_artifacts else None,
                save_fpj=fpj_path if write_artifacts else None,
                save_log=log_path if write_artifacts else None,
            )

            gds_map = {g["name"]: g for g in dres_loc["gds"]}
            s02_v = float(gds_map["amp"]["bestfit"])
            s02_e = 0.0 if s02_is_fixed else float(gds_map["amp"]["error"])
            e0_v = float(gds_map["enot"]["bestfit"])
            e0_e = float(gds_map["enot"]["error"])

            psums: List[PathFitSummary] = []
            pcurves: List[Dict[str, Any]] = []
            for idx_p, pr in enumerate(dres_loc["paths"]):
                pmap = path_param_map[idx_p]
                if pmap["cn_var"]:
                    cn_val = float(gds_map[pmap["cn_var"]]["bestfit"])
                    cn_err = float(gds_map[pmap["cn_var"]]["error"])
                    cn_fix_flag = False
                else:
                    cn_val = float(pr["n_used"])
                    cn_err = 0.0
                    cn_fix_flag = True

                delr_err = float(pr["delr_stderr"])
                if delr_err == 0.0 and pmap["delr_var"] in gds_map:
                    delr_err = float(gds_map[pmap["delr_var"]]["error"])
                elif delr_err == 0.0 and "alpha" in pmap["delr_var"] and "alpha" in gds_map:
                    delr_err = float(gds_map["alpha"]["error"]) * float(pr["reff"])

                ss_err = float(pr["sigma2_stderr"])
                if ss_err == 0.0 and pmap["ss_var"] in gds_map:
                    ss_err = float(gds_map[pmap["ss_var"]]["error"])

                e0_p_err = float(pr["e0_stderr"])
                if e0_p_err == 0.0 and pmap["e0_var"] in gds_map:
                    e0_p_err = float(gds_map[pmap["e0_var"]]["error"])

                psums.append(
                    PathFitSummary(
                        label=pr["label"],
                        reff=float(pr["reff"]),
                        cn=cn_val,
                        cn_err=cn_err,
                        r_fit=float(pr["r_fit"]),
                        r_err=delr_err,
                        delr=float(pr["delr_value"]),
                        delr_err=delr_err,
                        sigma2=float(pr["sigma2_value"]),
                        sigma2_err=ss_err,
                        e0_shift=float(pr["e0_value"]),
                        e0_err=e0_p_err,
                        s02=s02_v,
                        s02_err=s02_e,
                        nleg=int(pr["nleg"]),
                        cn_is_fixed=cn_fix_flag,
                    )
                )
                pcurves.append({
                    "label": pr["label"],
                    "k": pr["k"],
                    "chi": pr["chi"],
                    "r": pr["r"],
                    "chir_mag": pr["chir_mag"],
                    "chir_re": pr["chir_re"],
                    "chir_im": pr["chir_im"],
                })

            st = dres_loc["statistics"]
            health = _assess_fit_health(psums, float(st["r_factor"]), e0_v, s02_v, s02_is_fixed)
            return {
                "dres": dres_loc,
                "s02": s02_v,
                "s02_err": s02_e,
                "e0": e0_v,
                "e0_err": e0_e,
                "paths": psums,
                "path_curves": pcurves,
                "health": health,
                "specs": copy.deepcopy(specs_cur),
                "locked_delr_map": lmap,
                "s02_guess": s02_guess,
                "e0_guess": e0_guess,
                "paths_guess": copy.deepcopy(paths_guess),
                "wrote_artifacts": write_artifacts,
            }

        base_specs = [copy.deepcopy(e["spec"]) for e in resolved_entries]
        best = _execute_demeter_attempt(
            base_specs,
            init_s02,
            init_e0,
            init_paths,
            locked_delr_map=None,
            write_artifacts=not cfg.smart_fit,
        )

        smart_actions: List[str] = []
        if cfg.smart_fit and not best["health"]["healthy"] and len(resolved_entries) >= 2:
            init_reasons = "；".join(best["health"]["reasons"][:3])
            smart_actions.append(f"初始拟合检测到发散/不物理迹象（{init_reasons}），自动启动阶梯式稳健收敛流程。")

            def _is_light(idx_p: int) -> bool:
                sc = (base_specs[idx_p].scatterer or resolved_entries[idx_p]["feff_data"].scatterer or "").strip()
                return sc in LIGHT_LIGAND_ELEMENTS

            # Recovery Stage 1: Enforce global shared sigma^2 (ss_all) + shared enot
            all_already_ss_all = all(
                (ps.sigma2_fixed is not None) or (ps.share_sigma2_group == "ss_all")
                for ps in base_specs
            )
            if not all_already_ss_all:
                s1_specs = copy.deepcopy(base_specs)
                for ps in s1_specs:
                    ps.share_e0 = True
                    ps.e0_group = "enot"
                    if ps.sigma2_fixed is None:
                        ps.share_sigma2_group = "ss_all"
                s1_guess = [
                    {
                        "cn": max(0.5, min(10.0, user_init_paths[i]["cn"])),
                        "delr": user_init_paths[i]["delr"],
                        "sigma2": 0.006,
                    }
                    for i in range(len(s1_specs))
                ]
                cand1 = _execute_demeter_attempt(s1_specs, init_s02, 5.0, s1_guess, write_artifacts=False)
                if cand1["health"]["score"] < best["health"]["score"]:
                    best = cand1
                    smart_actions.append(
                        f"阶段 1（共享全局 σ²=`ss_all` + 共享 ΔE₀）：消除弱壳层 CN–σ² 强相关发散，R-factor={cand1['dres']['statistics']['r_factor']:.5f}。"
                    )

            # Recovery Stage 2: Two-Step Anchored Refinement for Drifting / Exploding Shells
            if not best["health"]["healthy"]:
                h_cur = best["health"]
                prob_set = set(h_cur["drift_indices"]) | set(h_cur["cn_bad_indices"]) | set(h_cur["ss_bad_indices"])
                if not prob_set or len(prob_set) >= len(base_specs):
                    # Anchor light-ligand shell(s) first, else last/weakest shell
                    light_idxs = [i for i in range(len(base_specs)) if _is_light(i)]
                    prob_set = set(light_idxs) if (light_idxs and len(light_idxs) < len(base_specs)) else {0}

                s2_specs = copy.deepcopy(base_specs)
                for ps in s2_specs:
                    ps.share_e0 = True
                    ps.e0_group = "enot"
                    if ps.sigma2_fixed is None:
                        ps.share_sigma2_group = "ss_all"

                lock_map: Dict[int, float] = {}
                s2a_guess: List[Dict[str, float]] = []
                for i in range(len(s2_specs)):
                    if i in prob_set:
                        dr0 = -0.03 if _is_light(i) else 0.0
                        lock_map[i] = dr0
                        s2a_guess.append({"cn": 0.5 if _is_light(i) else 1.5, "delr": dr0, "sigma2": 0.006})
                    else:
                        s2a_guess.append({
                            "cn": max(1.0, min(10.0, user_init_paths[i]["cn"])),
                            "delr": user_init_paths[i]["delr"],
                            "sigma2": 0.006,
                        })

                cand2a = _execute_demeter_attempt(s2_specs, init_s02, 5.0, s2a_guess, locked_delr_map=lock_map, write_artifacts=False)
                prob_names = ", ".join(s2_specs[i].label for i in sorted(prob_set))

                # Step 2b: Release anchored delr starting from Step 2a converged parameters
                cand2b = None
                if abs(cand2a["e0"]) <= 14.0 and 0.001 <= cand2a["paths"][0].sigma2 <= 0.025:
                    s2b_guess = [
                        {
                            "cn": max(0.2, min(14.0, p.cn)),
                            "delr": max(-0.18, min(0.18, p.delr)),
                            "sigma2": max(0.002, min(0.015, p.sigma2)),
                        }
                        for p in cand2a["paths"]
                    ]
                    cand2b = _execute_demeter_attempt(
                        s2_specs,
                        cand2a["s02"],
                        cand2a["e0"],
                        s2b_guess,
                        locked_delr_map=None,
                        write_artifacts=False,
                    )

                if cand2b is not None and cand2b["health"]["score"] < best["health"]["score"]:
                    best = cand2b
                    smart_actions.append(
                        f"阶段 2（两步锚定精修）：先锁定弱/漂移壳层 [{prob_names}] 键长使主壳层收敛，再放开联合精修，成功收敛至 R-factor={cand2b['dres']['statistics']['r_factor']:.5f}。"
                    )
                elif cand2a["health"]["score"] < best["health"]["score"]:
                    best = cand2a
                    smart_actions.append(
                        f"阶段 2（锚定键长精修）：释放 [{prob_names}] 键长会导致二次漂移，保留锚定 ΔR 约束并共享 `ss_all`，收敛至 R-factor={cand2a['dres']['statistics']['r_factor']:.5f}。"
                    )

            # Recovery Stage 3: Fix weakest secondary shell sigma^2 = 0.008 A^2 while freeing primary shell
            if not best["health"]["healthy"]:
                # Pick weakest free path by fitted CN
                weak_idx = min(
                    range(len(base_specs)),
                    key=lambda i: (0 if _is_light(i) else 1, abs(best["paths"][i].cn)),
                )
                s3_specs = copy.deepcopy(base_specs)
                for i, ps in enumerate(s3_specs):
                    ps.share_e0 = True
                    ps.e0_group = "enot"
                    if i == weak_idx:
                        ps.sigma2_fixed = 0.008
                        ps.share_sigma2_group = None
                    elif ps.sigma2_fixed is None:
                        ps.share_sigma2_group = "ss_main"
                s3_guess = [
                    {
                        "cn": max(0.4, min(10.0, user_init_paths[i]["cn"])),
                        "delr": -0.03 if _is_light(i) else 0.0,
                        "sigma2": 0.006,
                    }
                    for i in range(len(s3_specs))
                ]
                cand3 = _execute_demeter_attempt(s3_specs, init_s02, 5.0, s3_guess, write_artifacts=False)
                if cand3["health"]["score"] < best["health"]["score"]:
                    best = cand3
                    smart_actions.append(
                        f"阶段 3（固定弱壳层 σ²）：将 [{s3_specs[weak_idx].label}] 的 σ² 固定为 0.008 Å² 以打破强相关，R-factor={cand3['dres']['statistics']['r_factor']:.5f}。"
                    )

        # Ensure final winning attempt writes .prj / .fpj / log cleanly if requested
        if not best["wrote_artifacts"] and (cfg.save_demeter_projects or True):
            best = _execute_demeter_attempt(
                best["specs"],
                best["s02_guess"],
                best["e0_guess"],
                best["paths_guess"],
                locked_delr_map=best["locked_delr_map"],
                write_artifacts=True,
            )

        dres = best["dres"]
        s02_fit = best["s02"]
        s02_err = best["s02_err"]
        e0_fit = best["e0"]
        e0_err = best["e0_err"]
        path_summaries = best["paths"]
        path_curves = best["path_curves"]
        final_specs = best["specs"]
        final_locked_delr = best["locked_delr_map"]

        stats = dres["statistics"]
        correlations = {k: float(v) for k, v in dres.get("correlations", {}).items()}
        diags, grade = evaluate_fit_diagnostics(
            mode=cfg.mode,
            r_factor=float(stats["r_factor"]),
            n_idp=float(stats["n_idp"]),
            n_varys=int(stats["n_varys"]),
            s02=s02_fit,
            e0_shift=e0_fit,
            paths=path_summaries,
            correlations=correlations,
        )

        constraints_summary = _build_constraints_summary(
            mode=cfg.mode,
            sig_label=sig_label,
            kmin=float(stats["kmin"]),
            kmax=float(stats["kmax"]),
            rmin=float(stats["rmin"]),
            rmax=float(stats["rmax"]),
            kweights=list(cfg.kweights),
            s02_val=s02_fit,
            s02_is_fixed=s02_is_fixed,
            cal_source=cal_source_desc,
            specs=final_specs,
            cn_fixed_list=cn_fixed_list,
            locked_delr_map=final_locked_delr,
            n_varys=int(stats["n_varys"]),
            n_idp=float(stats["n_idp"]),
            ao_notes=ao_notes,
            smart_actions=smart_actions,
            k_reason=k_reason if used_auto_k else None,
            r_reason=r_reason if used_auto_r else None,
        )
        notes.extend(smart_actions)

        out_files: Dict[str, str] = {}
        if log_path.exists():
            out_files["demeter_log"] = str(log_path)
        if prj_path and prj_path.exists():
            out_files["athena_prj"] = str(prj_path)
        if fpj_path and fpj_path.exists():
            out_files["artemis_fpj"] = str(fpj_path)

        # Save Foil calibration only if auto_save_calibration is enabled and fit is not POOR
        if cfg.mode == "foil" and cfg.auto_save_calibration and grade != "POOR":
            cal_key = cfg.calibration_name or f"{element}_{edge}"
            self.calibrations.save_calibration(
                cal_key,
                {
                    "key": cal_key,
                    "element": element,
                    "edge": edge,
                    "s02": s02_fit,
                    "s02_err": s02_err,
                    "r_factor": float(stats["r_factor"]),
                    "r_fit_1st": path_summaries[0].r_fit if path_summaries else None,
                    "sigma2_1st": path_summaries[0].sigma2 if path_summaries else None,
                    "e0_shift": e0_fit,
                    "foil_file": parsed.file_path,
                    "structure": struct_desc,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                },
            )
            notes.append(f"Saved Foil calibration '{cal_key}': S0^2 = {s02_fit:.4f} +/- {s02_err:.4f}.")

        return AutoFitResult(
            fit_name=fit_name,
            mode=cfg.mode,
            backend="demeter_ifeffit",
            data_file=parsed.file_path,
            element=element,
            edge=edge,
            signal_column=sig_label,
            structure_info=struct_desc,
            e0_data=float(stats["e0_data"]),
            edge_step=float(stats["edge_step"]),
            kmin=float(stats["kmin"]),
            kmax=float(stats["kmax"]),
            dk=cfg.dk,
            rmin=float(stats["rmin"]),
            rmax=float(stats["rmax"]),
            kweights=list(cfg.kweights),
            r_factor=float(stats["r_factor"]),
            chi_square=float(stats["chi_square"]),
            reduced_chi_square=float(stats["reduced_chi_square"]),
            n_idp=float(stats["n_idp"]),
            n_varys=int(stats["n_varys"]),
            s02=s02_fit,
            s02_err=s02_err,
            s02_is_fixed=s02_is_fixed,
            e0_shift=e0_fit,
            e0_shift_err=e0_err,
            paths=path_summaries,
            gds_table=dres["gds"],
            correlations=correlations,
            diagnostics=diags,
            overall_grade=grade,
            curves=dres["curves"],
            path_curves=path_curves,
            output_files=out_files,
            demeter_log=dres.get("log_text", ""),
            notes=notes,
            constraints_summary=constraints_summary,
            smart_fit_actions=smart_actions,
        )

    # -----------------------------------------------------------------------
    # Magnitude-Only |chi(R)| Fitting Mode
    # -----------------------------------------------------------------------
    def _run_rmag_fit(self, cfg: FitConfig, parsed: ParsedXASData) -> AutoFitResult:
        """Fit Athena-exported magnitude |chi(R)| data via FEFF6 + IFEFFIT FFT + SciPy optimization."""
        notes = list(parsed.notes)
        element = cfg.element or parsed.element
        edge = (cfg.edge or parsed.edge or "L3").upper()
        if not element:
            raise ValueError("Could not detect element from |chi(R)| header; please specify `element`.")

        # Select signal column
        sig_col = cfg.signal_column or parsed.recommended_signal_col
        if sig_col and str(sig_col).isdigit():
            col_idx = int(sig_col) - 1
            if 1 <= col_idx < len(parsed.columns):
                sig_col = parsed.columns[col_idx]
        if sig_col not in parsed.y_columns:
            # Try case-insensitive partial match
            matches = [c for c in parsed.y_columns if sig_col and sig_col.lower() in c.lower()]
            if matches:
                sig_col = matches[0]
            else:
                raise ValueError(f"Column '{sig_col}' not found. Available columns: {list(parsed.y_columns.keys())}")

        r_exp = parsed.x_array
        mag_exp = parsed.y_columns[sig_col]

        fit_name = cfg.name or f"{Path(cfg.data_file).stem}_{sig_col}"
        safe_fit_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", fit_name)
        out_dir = Path(cfg.output_dir) / safe_fit_name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Resolve FEFF6 paths
        resolved_entries, feff_paths, struct_desc = self._resolve_paths_and_feff(
            cfg, element, edge, out_dir / "feff"
        )

        # Auto-select R window
        auto_rmin, auto_rmax, r_reason_rmag = auto_select_r_window_explained(
            r_exp, mag_exp, rbkg=1.0, target_reffs=[fp.reff for fp in feff_paths]
        )
        rmin = float(cfg.rmin) if cfg.rmin is not None else auto_rmin
        rmax = float(cfg.rmax) if cfg.rmax is not None else auto_rmax
        used_auto_r_rmag = (cfg.rmin is None or cfg.rmax is None)

        kmin = float(cfg.kmin) if cfg.kmin is not None else cfg.rmag_kmin
        kmax = float(cfg.kmax) if cfg.kmax is not None else cfg.rmag_kmax
        dk = float(cfg.dk) if cfg.dk else cfg.rmag_dk
        kw = int(cfg.rmag_kweight)

        # Determine if this is foil calibration (fix CN, fit S0^2) or sample fit (fix S0^2, fit CN)
        is_foil_like = (cfg.mode == "foil") or ("foil" in sig_col.lower() and cfg.s02_fixed is None)
        s02_is_fixed = not is_foil_like
        s02_fixed = cfg.s02_fixed
        if s02_is_fixed and s02_fixed is None:
            cal = self.calibrations.get(cfg.calibration_name) if cfg.calibration_name else self.calibrations.lookup_for_edge(element, edge)
            if cal:
                s02_fixed = float(cal["s02"])
                notes.append(f"Loaded Foil calibration S0^2 = {s02_fixed:.4f} for |chi(R)| sample fit.")
            else:
                s02_fixed = 0.85
                notes.append("No Foil calibration found; defaulting S0^2 = 0.85 for |chi(R)| sample fit.")

        cn_fixed_list = [
            (entry["spec"].cn_fixed if entry["spec"].cn_fixed is not None else entry["feff_data"].degen)
            if is_foil_like
            else entry["spec"].cn_fixed
            for entry in resolved_entries
        ]

        # Build optimization parameter layout
        # Note: in magnitude-only |chi(R)|, delta_E0 and delta_R are strongly correlated because phase is missing!
        # We softly constrain delta_E0 to a physically tight range around [-8, 8] eV (or fix E0 if user wants).
        rmask = (r_exp >= rmin) & (r_exp <= rmax)
        r_fit_grid = r_exp[rmask]
        y_target = mag_exp[rmask]
        norm_sq = float(np.sum(y_target ** 2)) + 1e-12
        k_uni = np.arange(0, 400) * IFEFFIT_DK

        param_names: List[str] = []
        lb: List[float] = []
        ub: List[float] = []

        if not s02_is_fixed:
            param_names.append("amp")
            lb.append(cfg.s02_bounds[0])
            ub.append(cfg.s02_bounds[1])

        param_names.append("enot")
        lb.append(max(-10.0, cfg.e0_bounds[0]))
        ub.append(min(10.0, cfg.e0_bounds[1]))

        for i, entry in enumerate(resolved_entries):
            tag = f"p{i + 1}"
            if cn_fixed_list[i] is None:
                param_names.append(f"cn_{tag}")
                lb.append(entry["spec"].cn_bounds[0])
                ub.append(entry["spec"].cn_bounds[1])
            param_names.append(f"dr_{tag}")
            lb.append(entry["spec"].r_shift_bounds[0])
            ub.append(entry["spec"].r_shift_bounds[1])
            param_names.append(f"ss_{tag}")
            lb.append(entry["spec"].sigma2_bounds[0])
            ub.append(entry["spec"].sigma2_bounds[1])

        def unpack(x: np.ndarray) -> Tuple[float, float, List[Tuple[float, float, float]]]:
            idx = 0
            if not s02_is_fixed:
                s02 = float(x[idx]); idx += 1
            else:
                s02 = float(s02_fixed)
            e0 = float(x[idx]); idx += 1
            pvals = []
            for i in range(len(feff_paths)):
                if cn_fixed_list[i] is None:
                    cn = float(x[idx]); idx += 1
                else:
                    cn = float(cn_fixed_list[i])
                dr = float(x[idx]); ss = float(x[idx + 1]); idx += 2
                pvals.append((cn, dr, ss))
            return s02, e0, pvals

        def eval_model_rmag(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
            s02, e0, pvals = unpack(x)
            chi_tot = np.zeros_like(k_uni)
            per_path_chi = []
            for fp, (cn, dr, ss) in zip(feff_paths, pvals):
                c = eval_feff_path_chi(fp, k_uni, amp_factor=s02 * cn, e0_shift=e0, delr=dr, sigma2=ss)
                chi_tot += c
                per_path_chi.append(c)
            r_grid, chir_c = xftf_ifeffit(k_uni, chi_tot, kmin=kmin, kmax=kmax, dk=dk, kweight=kw)
            f_mag = interp1d(r_grid, np.abs(chir_c), kind="linear", bounds_error=False, fill_value=0.0)
            return chi_tot, r_grid, chir_c, [f_mag(r_exp), per_path_chi]

        def residual_vec(x: np.ndarray) -> np.ndarray:
            s02, e0, pvals = unpack(x)
            chi_tot = np.zeros_like(k_uni)
            for fp, (cn, dr, ss) in zip(feff_paths, pvals):
                chi_tot += eval_feff_path_chi(fp, k_uni, amp_factor=s02 * cn, e0_shift=e0, delr=dr, sigma2=ss)
            r_grid, chir_c = xftf_ifeffit(k_uni, chi_tot, kmin=kmin, kmax=kmax, dk=dk, kweight=kw)
            f_mag = interp1d(r_grid, np.abs(chir_c), kind="linear", bounds_error=False, fill_value=0.0)
            return f_mag(r_fit_grid) - y_target

        def scalar_loss(x: np.ndarray) -> float:
            res_v = residual_vec(x)
            return float(np.sum(res_v ** 2)) / norm_sq

        # Global Differential Evolution -> Local TRF nonlinear least squares
        de = differential_evolution(
            scalar_loss,
            bounds=list(zip(lb, ub)),
            seed=42,
            maxiter=60,
            popsize=12,
            tol=1e-4,
            polish=False,
        )
        lsq = least_squares(
            residual_vec,
            x0=de.x,
            bounds=(lb, ub),
            method="trf",
            ftol=1e-10,
            xtol=1e-10,
        )
        x_opt = lsq.x
        res_opt = lsq.fun
        r_factor = float(np.sum(res_opt ** 2)) / norm_sq

        # Estimate parameter uncertainties from Jacobian (IFEFFIT-style scaled by reduced chi^2)
        n_varys = len(param_names)
        # Note: for magnitude-only |chi(R)|, independent points are half the complex Nyquist count: (dK * dR) / pi
        n_idp = float(max(1.0, (kmax - kmin) * (rmax - rmin) / np.pi))
        dof = max(1.0, n_idp - n_varys)
        rss = float(np.sum(res_opt ** 2))
        # Scale residual variance by (len(res_opt) / n_idp) to avoid overcounting oversampled R-grid points
        sigma_eff_sq = (rss / max(1, len(res_opt) - n_varys)) * (len(res_opt) / max(1.0, dof))
        try:
            jtj = lsq.jac.T @ lsq.jac
            cov = np.linalg.pinv(jtj) * sigma_eff_sq
            stderrs = np.sqrt(np.maximum(0.0, np.diag(cov)))
            # Compute correlation matrix
            correlations: Dict[str, float] = {}
            for a in range(n_varys):
                for b in range(a + 1, n_varys):
                    denom = stderrs[a] * stderrs[b]
                    if denom > 1e-15:
                        cval = float(cov[a, b] / denom)
                        if abs(cval) >= 0.40:
                            correlations[f"{param_names[a]} & {param_names[b]}"] = cval
        except Exception:
            stderrs = np.zeros(n_varys)
            correlations = {}

        err_map = {name: float(err) for name, err in zip(param_names, stderrs)}
        val_map = {name: float(val) for name, val in zip(param_names, x_opt)}
        s02_fit, e0_fit, pvals_fit = unpack(x_opt)
        s02_err = 0.0 if s02_is_fixed else err_map.get("amp", 0.0)
        e0_err = err_map.get("enot", 0.0)

        # Evaluate full curves
        chi_tot, r_mod_grid, chir_c, extra = eval_model_rmag(x_opt)
        mag_fit_on_exp = extra[0]
        per_path_chi = extra[1]

        path_summaries: List[PathFitSummary] = []
        path_curves: List[Dict[str, Any]] = []
        for i, (fp, (cn, dr, ss), pchi) in enumerate(zip(feff_paths, pvals_fit, per_path_chi)):
            tag = f"p{i + 1}"
            cn_fix_flag = cn_fixed_list[i] is not None
            path_summaries.append(
                PathFitSummary(
                    label=resolved_entries[i]["spec"].label,
                    reff=fp.reff,
                    cn=cn,
                    cn_err=0.0 if cn_fix_flag else err_map.get(f"cn_{tag}", 0.0),
                    r_fit=fp.reff + dr,
                    r_err=err_map.get(f"dr_{tag}", 0.0),
                    delr=dr,
                    delr_err=err_map.get(f"dr_{tag}", 0.0),
                    sigma2=ss,
                    sigma2_err=err_map.get(f"ss_{tag}", 0.0),
                    e0_shift=e0_fit,
                    e0_err=e0_err,
                    s02=s02_fit,
                    s02_err=s02_err,
                    nleg=fp.nleg,
                    cn_is_fixed=cn_fix_flag,
                )
            )
            rp_grid, rp_c = xftf_ifeffit(k_uni, pchi, kmin=kmin, kmax=kmax, dk=dk, kweight=kw)
            f_pmag = interp1d(rp_grid, np.abs(rp_c), kind="linear", bounds_error=False, fill_value=0.0)
            path_curves.append({
                "label": resolved_entries[i]["spec"].label,
                "k": k_uni.tolist(),
                "chi": pchi.tolist(),
                "r": r_exp.tolist(),
                "chir_mag": f_pmag(r_exp).tolist(),
                "chir_re": [],
                "chir_im": [],
            })

        gds_table = [
            {
                "name": name,
                "gds": "guess",
                "mathexp": str(val_map[name]),
                "bestfit": val_map[name],
                "error": err_map[name],
            }
            for name in param_names
        ]
        if s02_is_fixed:
            gds_table.insert(0, {"name": "amp", "gds": "set", "mathexp": str(s02_fit), "bestfit": s02_fit, "error": 0.0})

        diags, grade = evaluate_fit_diagnostics(
            mode="rmag",
            r_factor=r_factor,
            n_idp=n_idp,
            n_varys=n_varys,
            s02=s02_fit,
            e0_shift=e0_fit,
            paths=path_summaries,
            correlations=correlations,
        )
        diags.append(
            DiagnosticItem(
                "WARN",
                "Magnitude-Only Data",
                f"Fitted |chi(R)| magnitude only (assuming FT kweight={kw}, k=[{kmin:.1f}, {kmax:.1f}] A^-1). "
                "Phase information is absent; export raw mu(E) or .prj from Athena for full complex R-space fitting.",
            )
        )

        # Save calibration if this was a Foil column
        if is_foil_like and cfg.auto_save_calibration and grade != "POOR":
            cal_key = cfg.calibration_name or f"{element}_{edge}"
            self.calibrations.save_calibration(
                cal_key,
                {
                    "key": cal_key,
                    "element": element,
                    "edge": edge,
                    "s02": s02_fit,
                    "s02_err": s02_err,
                    "r_factor": r_factor,
                    "r_fit_1st": path_summaries[0].r_fit if path_summaries else None,
                    "sigma2_1st": path_summaries[0].sigma2 if path_summaries else None,
                    "e0_shift": e0_fit,
                    "foil_file": f"{parsed.file_path} [{sig_col}]",
                    "structure": struct_desc,
                    "note": "Calibrated from |chi(R)| magnitude-only data",
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                },
            )
            notes.append(f"Saved |chi(R)| Foil calibration '{cal_key}': S0^2 = {s02_fit:.4f} +/- {s02_err:.4f}.")

        rwin = np.where((r_exp >= rmin) & (r_exp <= rmax), 1.0, 0.0)
        curves = {
            "plot_kweight": kw,
            "k": k_uni.tolist(),
            "chi_data": [],
            "chi_fit": chi_tot.tolist(),
            "r": r_exp.tolist(),
            "chir_mag_data": mag_exp.tolist(),
            "chir_mag_fit": mag_fit_on_exp.tolist(),
            "chir_re_data": [],
            "chir_re_fit": interp1d(r_mod_grid, np.real(chir_c), bounds_error=False, fill_value=0.0)(r_exp).tolist(),
            "chir_im_data": [],
            "chir_im_fit": interp1d(r_mod_grid, np.imag(chir_c), bounds_error=False, fill_value=0.0)(r_exp).tolist(),
            "rwin": rwin.tolist(),
        }

        rmag_constraints = [
            f"数据与窗口：纯幅值 |χ(R)| 通道 [{sig_col}]，假设 FT k=[{kmin:.1f}, {kmax:.1f}] Å⁻¹ (k^{kw})，R=[{rmin:.2f}, {rmax:.2f}] Å。",
            f"振幅因子 S0²：{'固定为 ' + f'{s02_fit:.4f}' if s02_is_fixed else '标样自由拟合 (' + f'{s02_fit:.4f})'}。",
            f"自由度控制：使用 {n_varys} / {n_idp:.2f} 个独立信息点。",
        ]
        if used_auto_r_rmag:
            rmag_constraints.insert(1, f"自动 R 空间选窗依据：{r_reason_rmag}")

        return AutoFitResult(
            fit_name=fit_name,
            mode="rmag",
            backend="python_feff6_rmag",
            data_file=parsed.file_path,
            element=element,
            edge=edge,
            signal_column=sig_col,
            structure_info=struct_desc,
            e0_data=None,
            edge_step=None,
            kmin=kmin,
            kmax=kmax,
            dk=dk,
            rmin=rmin,
            rmax=rmax,
            kweights=[kw],
            r_factor=r_factor,
            chi_square=rss,
            reduced_chi_square=rss / max(1.0, dof),
            n_idp=n_idp,
            n_varys=n_varys,
            s02=s02_fit,
            s02_err=s02_err,
            s02_is_fixed=s02_is_fixed,
            e0_shift=e0_fit,
            e0_shift_err=e0_err,
            paths=path_summaries,
            gds_table=gds_table,
            correlations=correlations,
            diagnostics=diags,
            overall_grade=grade,
            curves=curves,
            path_curves=path_curves,
            output_files={},
            notes=notes,
            constraints_summary=rmag_constraints,
        )
