"""Smart XAS data file parser supporting beamline ASCII, XDI, Athena .prj, chi(k), and |chi(R)|."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import ETOK, guess_element_and_edge


@dataclass
class ParsedXASData:
    """Unified representation of an inspected XAS data file."""
    file_path: str
    data_kind: str                           # 'xmu' | 'chi_k' | 'chi_r_mag' | 'athena_prj'
    columns: List[str]
    metadata: Dict[str, str] = field(default_factory=dict)
    element: Optional[str] = None
    edge: Optional[str] = None
    e0_est: Optional[float] = None
    edge_step_est: Optional[float] = None
    kmax_est: Optional[float] = None
    # Raw numeric arrays (for ASCII/XDI files)
    x_array: Optional[np.ndarray] = None
    y_columns: Dict[str, np.ndarray] = field(default_factory=dict)
    # Demeter column expression hints (1-based '$col')
    energy_col_idx: int = 1
    recommended_signal_col: Optional[str] = None
    recommended_signal_idx: Optional[int] = None
    recommended_ln: bool = False
    recommended_numerator: Optional[str] = None
    recommended_denominator: Optional[str] = None
    # For Athena .prj files
    prj_groups: List[str] = field(default_factory=list)
    # Side-by-side transmission vs fluorescence channel quality (for interactive confirmation)
    channel_comparison: Dict[str, object] = field(default_factory=dict)
    # Diagnostic notes / warnings
    notes: List[str] = field(default_factory=list)


def _is_numeric_line(line: str) -> bool:
    s = line.strip()
    if not s or s.startswith("#") or s.startswith("%") or s.startswith(";"):
        return False
    parts = s.split()
    if len(parts) < 2:
        return False
    try:
        float(parts[0])
        float(parts[1])
        return True
    except ValueError:
        return False


def _parse_xdi_metadata(header_lines: List[str]) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    for line in header_lines:
        s = line.strip()
        if not s.startswith("#"):
            continue
        content = s.lstrip("#").strip()
        if ":" in content:
            k, v = content.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k and not k.startswith("-"):
                meta[k] = v
    return meta


def _extract_column_names(header_lines: List[str], metadata: Dict[str, str], ncols: int) -> List[str]:
    # 1. Check XDI Column.1, Column.2, ...
    xdi_cols = {}
    for k, v in metadata.items():
        m = re.match(r"^Column\.(\d+)$", k, re.IGNORECASE)
        if m:
            idx = int(m.group(1))
            xdi_cols[idx] = v
    if len(xdi_cols) == ncols:
        return [xdi_cols[i + 1] for i in range(ncols)]

    # 2. Check last non-separator header line matching column count
    for line in reversed(header_lines):
        cleaned = line.strip().lstrip("#").strip()
        if not cleaned or set(cleaned) <= {"-", "=", "_", " "}:
            continue
        parts = cleaned.split()
        if len(parts) == ncols:
            return parts

    return [f"Col{i + 1}" for i in range(ncols)]


def inspect_xas_file(file_path: str | Path) -> ParsedXASData:
    """Inspect any XAS file and auto-detect format, columns, element, edge, E0, and k_max."""
    p = Path(file_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"XAS data file not found: {p}")

    # 1. Check Athena project (.prj) - gzipped or plain Perl/JSON Demeter project
    if p.suffix.lower() == ".prj":
        return ParsedXASData(
            file_path=str(p),
            data_kind="athena_prj",
            columns=[],
            notes=["Athena .prj project detected; groups will be loaded via Demeter."],
        )

    raw_text = p.read_text(encoding="utf-8", errors="replace")
    lines = raw_text.splitlines()

    header_lines: List[str] = []
    data_lines: List[str] = []
    in_data = False
    for line in lines:
        if not in_data and _is_numeric_line(line):
            in_data = True
        if in_data:
            if _is_numeric_line(line):
                data_lines.append(line.strip())
        else:
            header_lines.append(line)

    if not data_lines:
        raise ValueError(f"No numeric data rows found in {p}")

    # Parse numeric table
    rows = []
    expected_len = len(data_lines[0].split())
    for dl in data_lines:
        parts = dl.split()
        if len(parts) == expected_len:
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    arr = np.asarray(rows, dtype=float)
    nrows, ncols = arr.shape
    if nrows < 10 or ncols < 2:
        raise ValueError(f"Insufficient data in {p}: shape={arr.shape}")

    metadata = _parse_xdi_metadata(header_lines)
    col_names = _extract_column_names(header_lines, metadata, ncols)

    # Map column arrays
    x = arr[:, 0]
    y_cols = {col_names[i]: arr[:, i] for i in range(1, ncols)}

    # Check Demeter output_filetype or XDI column 1 semantics
    demeter_ft = metadata.get("Demeter.output_filetype", "").lower()
    col0_lower = col_names[0].lower()

    el_meta = metadata.get("Element.symbol")
    edge_meta = metadata.get("Element.edge")
    if edge_meta:
        edge_meta = edge_meta.upper()

    # Case A: Athena-exported magnitude of chi(R)
    if ("chi(r)" in demeter_ft or "magnitude of chi(r)" in demeter_ft) or (
        col0_lower.startswith("r") and float(np.nanmin(x)) >= -0.05 and float(np.nanmax(x)) <= 15.0
        and abs(float(np.median(np.diff(x))) - 0.03068) < 0.01
    ):
        notes = [
            "Detected Athena-exported magnitude |chi(R)| file (no complex phase or raw mu(E)).",
            "Magnitude-only fitting is supported via FEFF6+FFT mode, but raw mu(E) or .prj is recommended for publication-grade fitting.",
        ]
        # Prefer a column containing 'foil' if present, else first y column
        rec_col = col_names[1]
        rec_idx = 2
        for i in range(1, ncols):
            if "foil" in col_names[i].lower():
                rec_col = col_names[i]
                rec_idx = i + 1
                break
        return ParsedXASData(
            file_path=str(p),
            data_kind="chi_r_mag",
            columns=col_names,
            metadata=metadata,
            element=el_meta,
            edge=edge_meta,
            x_array=x,
            y_columns=y_cols,
            recommended_signal_col=rec_col,
            recommended_signal_idx=rec_idx,
            notes=notes,
        )

    # Case B: chi(k) file
    if ("chi(k)" in demeter_ft) or (
        col0_lower in ("k", "k (a^-1)", "k [a^-1]") and 0.0 <= float(np.nanmin(x)) <= 3.0 and 5.0 <= float(np.nanmax(x)) <= 25.0
    ):
        return ParsedXASData(
            file_path=str(p),
            data_kind="chi_k",
            columns=col_names,
            metadata=metadata,
            element=el_meta,
            edge=edge_meta,
            kmax_est=float(np.nanmax(x)),
            x_array=x,
            y_columns=y_cols,
            recommended_signal_col=col_names[1],
            recommended_signal_idx=2,
            notes=["Detected chi(k) EXAFS spectrum."],
        )

    # Case C: Raw energy scan mu(E)
    # Check if energy is in keV instead of eV
    notes: List[str] = []
    energy = x.copy()
    if float(np.nanmax(energy)) < 100.0 and float(np.nanmax(energy)) > 0.5:
        energy = energy * 1000.0
        notes.append("Energy axis appears to be in keV; converted internally to eV for inspection.")

    # Auto-detect the best mu(E) column or numerator/denominator expression (smart trans vs fluor SNR check)
    rec_col, rec_idx, rec_num, rec_den, rec_ln, mu_arr, ch_note, ch_comp = _select_mu_column(
        col_names, arr, header_lines=header_lines
    )
    if ch_note:
        notes.append(ch_note)

    # Sort by energy & remove duplicate energies for robust derivative estimation
    order = np.argsort(energy)
    e_sorted = energy[order]
    mu_sorted = mu_arr[order]
    unique_mask = np.concatenate([[True], np.diff(e_sorted) > 1e-6])
    e_u = e_sorted[unique_mask]
    mu_u = mu_sorted[unique_mask]

    # Estimate E0 from maximum of smoothed first derivative
    dmu_de = np.gradient(mu_u, e_u)
    # Exclude extreme 3% boundary points from derivative peak search
    pad = max(3, int(0.03 * len(e_u)))
    search_slice = slice(pad, max(pad + 1, len(e_u) - pad))
    peak_local = int(np.argmax(dmu_de[search_slice])) + pad
    e0_est = float(e_u[peak_local])

    pre_val = float(np.median(mu_u[:max(5, peak_local // 2)]))
    post_val = float(np.median(mu_u[min(len(mu_u) - 5, peak_local + 15):]))
    edge_step = float(post_val - pre_val)

    e_above = float(np.nanmax(e_u) - e0_est)
    kmax_est = float(np.sqrt(max(0.0, ETOK * e_above)))

    # Auto-identify element & edge if not in metadata
    el_det, edge_det = el_meta, edge_meta
    if not el_det or not edge_det:
        g_el, g_edge, g_tab = guess_element_and_edge(e0_est)
        if g_el:
            el_det = el_det or g_el
            edge_det = edge_det or g_edge
            notes.append(f"Auto-identified absorption edge: {el_det} {edge_det}-edge (tabulated {g_tab:.1f} eV, measured E0 ≈ {e0_est:.2f} eV).")

    return ParsedXASData(
        file_path=str(p),
        data_kind="xmu",
        columns=col_names,
        metadata=metadata,
        element=el_det,
        edge=edge_det,
        e0_est=e0_est,
        edge_step_est=edge_step,
        kmax_est=kmax_est,
        x_array=e_u,
        y_columns=y_cols,
        energy_col_idx=1,
        recommended_signal_col=rec_col,
        recommended_signal_idx=rec_idx,
        recommended_ln=rec_ln,
        recommended_numerator=rec_num,
        recommended_denominator=rec_den,
        channel_comparison=ch_comp,
        notes=notes,
    )


def _edge_step_and_snr(energy: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Estimate absorption edge step height and pre-edge signal-to-noise ratio."""
    order = np.argsort(energy)
    e = energy[order]
    v = y[order]
    n = len(e)
    if n < 20:
        return 0.0, 0.0
    # Use first 12% as pre-edge baseline, 35%..65% as post-edge
    n_pre = max(6, int(0.12 * n))
    p_e, p_v = e[:n_pre], v[:n_pre]
    try:
        coef = np.polyfit(p_e, p_v, 1)
        pre_resid = p_v - np.polyval(coef, p_e)
        noise = float(np.std(pre_resid))
        e_mid = float(e[int(0.25 * n)])
        post_slice = v[int(0.35 * n):int(0.65 * n)]
        step = float(np.median(post_slice) - np.polyval(coef, e_mid))
        return step, step / (noise + 1e-12)
    except Exception:
        return 0.0, 0.0


def _select_mu_column(
    col_names: List[str],
    arr: np.ndarray,
    header_lines: Optional[List[str]] = None,
) -> Tuple[str, int, str, str, bool, np.ndarray, Optional[str], Dict[str, object]]:
    """Select the best absorption mu(E) column from an ASCII beamline table.

    Smart channel selection:
    - Respects explicit beamline header hints ('Transmission Mode' / 'Fluorescence Mode')
    - When both transmission and fluorescence columns exist without an explicit header mode:
      uses transmission for concentrated samples (edge step >= 0.20, avoiding self-absorption),
      and automatically switches to fluorescence for dilute/single-atom samples (trans step < 0.15
      and fluorescence SNR > 1.3x transmission SNR).

    Returns (col_name, 1based_idx, demeter_numerator, demeter_denominator, demeter_ln, mu_array, note, channel_comparison).
    """
    lower_names = [c.lower() for c in col_names]
    header_blob = "\n".join(header_lines or []).lower()
    energy = arr[:, 0]

    trans_cand = None
    fluor_cand = None

    for i, name in enumerate(lower_names[1:], start=1):
        if trans_cand is None and any(tok in name for tok in ("ln(", "ln_", "mutrans", "mu_t")):
            trans_cand = (col_names[i], i + 1, f"${i + 1}", "1", False, arr[:, i])
        if fluor_cand is None and any(tok in name for tok in ("mufluor", "mu_f", "if/i0", "count2/count0", "fluor")):
            fluor_cand = (col_names[i], i + 1, f"${i + 1}", "1", False, arr[:, i])

    # Check raw ion chamber fallback if precomputed columns weren't present
    if trans_cand is None:
        i0_idx = next((i for i, n in enumerate(lower_names) if n in ("i0", "count0", "io")), None)
        it_idx = next((i for i, n in enumerate(lower_names) if n in ("it", "i1", "count1", "itrans")), None)
        if i0_idx is not None and it_idx is not None:
            ratio = np.clip(arr[:, i0_idx] / np.clip(arr[:, it_idx], 1e-12, None), 1e-12, None)
            trans_cand = (f"ln({col_names[i0_idx]}/{col_names[it_idx]})", it_idx + 1, f"${i0_idx + 1}", f"${it_idx + 1}", True, np.log(ratio))

    if trans_cand is not None and fluor_cand is not None:
        st, snr_t = _edge_step_and_snr(energy, trans_cand[5])
        sf, snr_f = _edge_step_and_snr(energy, fluor_cand[5])
        comp: Dict[str, object] = {
            "has_both": True,
            "transmission": {"column": trans_cand[0], "step": round(st, 5), "snr": round(snr_t, 1)},
            "fluorescence": {"column": fluor_cand[0], "step": round(sf, 5), "snr": round(snr_f, 1)},
        }
        if "transmission mode" in header_blob:
            comp["recommended_mode"] = "transmission"
            comp["reason"] = "光束线文件头标注为透射模式 (Transmission Mode)，推荐透射通道。"
            return (*trans_cand, f"Selected transmission channel '{trans_cand[0]}' (from beamline header).", comp)
        if "fluorescence mode" in header_blob:
            comp["recommended_mode"] = "fluorescence"
            comp["reason"] = "光束线文件头标注为荧光模式 (Fluorescence Mode)，推荐荧光通道。"
            return (*fluor_cand, f"Selected fluorescence channel '{fluor_cand[0]}' (from beamline header).", comp)
        if (st < 0.15 and sf > 0.005 and snr_f > 1.3 * max(snr_t, 1.0)) or (
            st < 0.08 and sf > max(0.05, 3.0 * max(st, 1e-4)) and snr_f >= 0.9 * max(snr_t, 1.0)
        ):
            comp["recommended_mode"] = "fluorescence"
            comp["reason"] = (
                f"检测到透射吸收边跳变极弱 (step={st:.3f}, SNR={snr_t:.0f})，"
                f"荧光信号强且信噪比更优 (step={sf:.3f}, SNR={snr_f:.0f})；单原子/低负载样品推荐采用荧光通道。"
            )
            return (
                *fluor_cand,
                f"Auto-selected fluorescence channel '{fluor_cand[0]}' (dilute sample: fluor step={sf:.3f}, SNR={snr_f:.0f} vs trans step={st:.3f}, SNR={snr_t:.0f}).",
                comp,
            )
        comp["recommended_mode"] = "transmission"
        comp["reason"] = f"透射通道信号良好 (step={st:.3f}, SNR={snr_t:.0f})，可避免自吸收效应，推荐透射通道。"
        return (
            *trans_cand,
            f"Auto-selected transmission channel '{trans_cand[0]}' (step={st:.3f}, SNR={snr_t:.0f}).",
            comp,
        )

    if trans_cand is not None:
        return (*trans_cand, None, {})
    if fluor_cand is not None:
        return (*fluor_cand, None, {})

    # Generic xmu/mu/norm column
    for i, name in enumerate(lower_names[1:], start=1):
        if any(tok in name for tok in ("xmu", "absorb", "norm", "mu")):
            return col_names[i], i + 1, f"${i + 1}", "1", False, arr[:, i], None, {}

    # Fallback: second column directly
    return col_names[1], 2, "$2", "1", False, arr[:, 1], None, {}


def resolve_column_for_demeter(
    parsed: ParsedXASData,
    column_mode: str = "auto",
    signal_column: Optional[str] = None,
) -> Tuple[str, str, str, bool]:
    """Return (energy_expr, numerator_expr, denominator_expr, use_ln) for Demeter::Data."""
    energy_expr = f"${parsed.energy_col_idx}"
    col_names = parsed.columns
    lower_names = [c.lower() for c in col_names]

    if signal_column:
        # Match by 1-based integer string or column name
        if str(signal_column).isdigit():
            idx = int(signal_column)
            return energy_expr, f"${idx}", "1", False
        for i, c in enumerate(col_names):
            if c == signal_column or c.lower() == str(signal_column).lower():
                return energy_expr, f"${i + 1}", "1", False
        raise ValueError(f"Column '{signal_column}' not found in {col_names}")

    if column_mode == "fluorescence":
        for i, n in enumerate(lower_names[1:], start=1):
            if any(tok in n for tok in ("count2/count0", "if/i0", "fluor", "mu_f")):
                return energy_expr, f"${i + 1}", "1", False
        i0_idx = next((i for i, n in enumerate(lower_names) if n in ("i0", "count0", "io")), None)
        if_idx = next((i for i, n in enumerate(lower_names) if n in ("if", "i2", "count2", "ifluor")), None)
        if i0_idx is not None and if_idx is not None:
            return energy_expr, f"${if_idx + 1}", f"${i0_idx + 1}", False

    if column_mode == "transmission":
        for i, n in enumerate(lower_names[1:], start=1):
            if any(tok in n for tok in ("ln(", "mutrans", "mu_t")):
                return energy_expr, f"${i + 1}", "1", False
        i0_idx = next((i for i, n in enumerate(lower_names) if n in ("i0", "count0", "io")), None)
        it_idx = next((i for i, n in enumerate(lower_names) if n in ("it", "i1", "count1")), None)
        if i0_idx is not None and it_idx is not None:
            return energy_expr, f"${i0_idx + 1}", f"${it_idx + 1}", True

    return (
        energy_expr,
        parsed.recommended_numerator or "$2",
        parsed.recommended_denominator or "1",
        parsed.recommended_ln,
    )
