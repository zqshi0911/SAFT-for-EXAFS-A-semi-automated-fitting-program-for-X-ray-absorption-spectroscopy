"""Publication-grade EXAFS plotting (PNG/PDF), Excel (.xlsx), CSV, and JSON report generator."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from .autofit import AutoFitResult


def export_fit_reports(
    result: AutoFitResult,
    output_dir: Optional[str | Path] = None,
    save_pdf: bool = False,
) -> Dict[str, str]:
    """Generate PNG (and optional PDF) 4-panel figure, Excel workbook, CSV curves, and JSON report."""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", result.fit_name)
    if output_dir is not None:
        out_dir = Path(output_dir)
    else:
        # Infer directory from existing demeter outputs or default results/<safe_name>
        existing = next(iter(result.output_files.values()), None)
        out_dir = Path(existing).parent if existing else Path("results") / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    files: Dict[str, str] = dict(result.output_files)

    # 1. JSON summary + full curves
    json_summary_path = out_dir / f"{safe_name}_summary.json"
    json_summary_path.write_text(
        json.dumps(result.to_summary_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    files["summary_json"] = str(json_summary_path)

    # 2. CSV curves (Origin-ready)
    csv_r_path = out_dir / f"{safe_name}_R_space.csv"
    _write_r_csv(result, csv_r_path)
    files["curves_r_csv"] = str(csv_r_path)

    if result.curves.get("k") and (result.curves.get("chi_data") or result.curves.get("chi_fit")):
        csv_k_path = out_dir / f"{safe_name}_k_space.csv"
        _write_k_csv(result, csv_k_path)
        files["curves_k_csv"] = str(csv_k_path)

    # 3. Publication-grade Matplotlib figure
    png_path = out_dir / f"{safe_name}_fit.png"
    plot_fit_figure(result, png_path, dpi=300)
    files["plot_png"] = str(png_path)
    if save_pdf:
        pdf_path = out_dir / f"{safe_name}_fit.pdf"
        plot_fit_figure(result, pdf_path, dpi=300)
        files["plot_pdf"] = str(pdf_path)

    # 4. Styled Excel workbook (.xlsx)
    xlsx_path = out_dir / f"{safe_name}_report.xlsx"
    export_excel_report([result], xlsx_path)
    files["report_xlsx"] = str(xlsx_path)

    result.output_files.update(files)
    # Re-write summary JSON with updated output_files links
    json_summary_path.write_text(
        json.dumps(result.to_summary_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return files


def _write_r_csv(result: AutoFitResult, path: Path) -> None:
    c = result.curves
    r = c.get("r", [])
    mag_d = c.get("chir_mag_data", [])
    mag_f = c.get("chir_mag_fit", [])
    re_d = c.get("chir_re_data", [])
    re_f = c.get("chir_re_fit", [])
    im_d = c.get("chir_im_data", [])
    im_f = c.get("chir_im_fit", [])

    header = ["R_A", "chir_mag_data", "chir_mag_fit", "chir_re_data", "chir_re_fit", "chir_im_data", "chir_im_fit"]
    for idx, pc in enumerate(result.path_curves, start=1):
        header.append(f"path{idx}_mag_{re.sub(r'[^A-Za-z0-9_]+', '_', pc['label'])}")

    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(len(r)):
            row = [
                r[i],
                mag_d[i] if i < len(mag_d) else "",
                mag_f[i] if i < len(mag_f) else "",
                re_d[i] if i < len(re_d) else "",
                re_f[i] if i < len(re_f) else "",
                im_d[i] if i < len(im_d) else "",
                im_f[i] if i < len(im_f) else "",
            ]
            for pc in result.path_curves:
                pm = pc.get("chir_mag", [])
                row.append(pm[i] if i < len(pm) else "")
            w.writerow(row)


def _write_k_csv(result: AutoFitResult, path: Path) -> None:
    c = result.curves
    k = c.get("k", [])
    chi_d = c.get("chi_data", [])
    chi_f = c.get("chi_fit", [])
    kw = int(c.get("plot_kweight", 2))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k_Ainv", "chi_data", "chi_fit", f"k{kw}_chi_data", f"k{kw}_chi_fit"])
        for i in range(len(k)):
            kv = k[i]
            cd = chi_d[i] if i < len(chi_d) else None
            cf = chi_f[i] if i < len(chi_f) else None
            w.writerow([
                kv,
                cd if cd is not None else "",
                cf if cf is not None else "",
                (kv ** kw) * cd if cd is not None else "",
                (kv ** kw) * cf if cf is not None else "",
            ])


def plot_fit_figure(result: AutoFitResult, output_path: str | Path, dpi: int = 300) -> None:
    """Render a clean, publication-ready 4-panel EXAFS diagnostic & fit figure."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.linewidth": 1.1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })

    c = result.curves
    kw = int(c.get("plot_kweight", max(result.kweights) if result.kweights else 2))
    is_rmag = (result.backend == "python_feff6_rmag")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), constrained_layout=True)
    ax_tl, ax_tr = axes[0, 0], axes[0, 1]
    ax_bl, ax_br = axes[1, 0], axes[1, 1]

    # Colors
    c_data = "#1b365d"
    c_fit = "#d62728"
    c_win = "#e8f0fe"
    path_colors = ["#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b"]

    # --- Panel A (Top-Left): XANES / Normalized mu(E) OR Model k-space chi(k) ---
    if c.get("energy") and c.get("norm"):
        e = np.asarray(c["energy"], dtype=float)
        norm = np.asarray(c["norm"], dtype=float)
        ax_tl.plot(e, norm, color=c_data, lw=1.6, label=r"Normalized $\mu(E)$")
        if result.e0_data is not None:
            ax_tl.axvline(result.e0_data, color="#ff7f0e", ls="--", lw=1.2, label=f"$E_0$ = {result.e0_data:.1f} eV")
            ax_tl.set_xlim(result.e0_data - 60, min(float(e.max()), result.e0_data + 250))
        ax_tl.set_xlabel("Energy (eV)")
        ax_tl.set_ylabel("Normalized Absorption")
        ax_tl.set_title("(a) XANES & Edge Alignment", loc="left", fontweight="bold")
        ax_tl.legend(frameon=False, fontsize=8.5)
    elif c.get("k") and c.get("chi_fit"):
        k = np.asarray(c["k"], dtype=float)
        cf = np.asarray(c["chi_fit"], dtype=float)
        ax_tl.plot(k, (k ** kw) * cf, color=c_fit, lw=1.5, label=f"FEFF6 model $k^{kw}\\chi(k)$")
        ax_tl.axvspan(result.kmin, result.kmax, color=c_win, alpha=0.65, label=f"FT window [{result.kmin:.1f}, {result.kmax:.1f}]")
        ax_tl.set_xlim(0, max(14.0, result.kmax + 2.0))
        ax_tl.set_xlabel(r"$k$ ($\mathrm{\AA}^{-1}$)")
        ax_tl.set_ylabel(rf"$k^{kw}\chi(k)$ ($\mathrm{{\AA}}^{{-{kw}}}$)")
        ax_tl.set_title(r"(a) Reconstructed Model $k$-Space", loc="left", fontweight="bold")
        ax_tl.legend(frameon=False, fontsize=8.5)
    else:
        ax_tl.text(0.5, 0.5, "Energy spectrum not available", ha="center", va="center", transform=ax_tl.transAxes)

    # --- Panel B (Top-Right): k-space chi(k) Data vs Fit (or Fit Residuals in R-space for rmag) ---
    if not is_rmag and c.get("k") and c.get("chi_data"):
        k = np.asarray(c["k"], dtype=float)
        cd = np.asarray(c["chi_data"], dtype=float)
        cf = np.asarray(c["chi_fit"], dtype=float) if c.get("chi_fit") else None
        ax_tr.axvspan(result.kmin, result.kmax, color=c_win, alpha=0.65, label=f"FT [{result.kmin:.1f}, {result.kmax:.1f}]")
        ax_tr.plot(k, (k ** kw) * cd, color=c_data, lw=1.5, label="Data")
        if cf is not None and len(cf) == len(k):
            ax_tr.plot(k, (k ** kw) * cf, color=c_fit, lw=1.3, ls="--", label="Fit")
        ax_tr.set_xlim(0, min(16.5, max(result.kmax + 1.5, 13.0)))
        ax_tr.set_xlabel(r"$k$ ($\mathrm{\AA}^{-1}$)")
        ax_tr.set_ylabel(rf"$k^{kw}\chi(k)$ ($\mathrm{{\AA}}^{{-{kw}}}$)")
        ax_tr.set_title(rf"(b) $k$-Space EXAFS ($k^{kw}$-weighted)", loc="left", fontweight="bold")
        ax_tr.legend(frameon=False, fontsize=8.5)
    else:
        # Show zoomed R-space residual for magnitude-only data
        r = np.asarray(c.get("r", []), dtype=float)
        md = np.asarray(c.get("chir_mag_data", []), dtype=float)
        mf = np.asarray(c.get("chir_mag_fit", []), dtype=float)
        if len(r) and len(md) == len(mf):
            ax_tr.axvspan(result.rmin, result.rmax, color=c_win, alpha=0.65)
            ax_tr.plot(r, md - mf, color="#555555", lw=1.4, label="Residual (Data - Fit)")
            ax_tr.axhline(0, color="#999999", ls=":", lw=1.0)
            ax_tr.set_xlim(max(0.0, result.rmin - 0.8), min(6.0, result.rmax + 1.2))
            ax_tr.set_xlabel(r"$R + \Delta R$ ($\mathrm{\AA}$)")
            ax_tr.set_ylabel(r"$\Delta |\chi(R)|$")
            ax_tr.set_title("(b) Fit Residual in R-Space", loc="left", fontweight="bold")
            ax_tr.legend(frameon=False, fontsize=8.5)

    # --- Panel C (Bottom-Left): R-space Magnitude |chi(R)| + Paths ---
    r = np.asarray(c.get("r", []), dtype=float)
    md = np.asarray(c.get("chir_mag_data", []), dtype=float)
    mf = np.asarray(c.get("chir_mag_fit", []), dtype=float)
    if len(r) and len(md):
        ax_bl.axvspan(result.rmin, result.rmax, color=c_win, alpha=0.65, label=f"Fit window [{result.rmin:.2f}, {result.rmax:.2f}]")
        ax_bl.plot(r, md, "o", ms=3.0, mfc="none", mec=c_data, mew=1.0, label="Data |χ(R)|")
        if len(mf) == len(r):
            ax_bl.plot(r, mf, color=c_fit, lw=1.8, label="Best Fit")
        for idx, pc in enumerate(result.path_curves):
            pr = np.asarray(pc.get("r", []), dtype=float)
            pm = np.asarray(pc.get("chir_mag", []), dtype=float)
            if len(pr) and len(pm) == len(pr):
                ax_bl.plot(pr, pm, color=path_colors[idx % len(path_colors)], lw=1.1, ls="--", alpha=0.85, label=pc["label"])
        ax_bl.set_xlim(0, 6.0)
        ax_bl.set_xlabel(r"$R$ (without phase correction, $\mathrm{\AA}$)")
        ax_bl.set_ylabel(rf"$|\chi(R)|$ ($\mathrm{{\AA}}^{{-{kw + 1}}}$)")
        ax_bl.set_title(r"(c) R-Space Magnitude $|\chi(R)|$", loc="left", fontweight="bold")
        ax_bl.legend(frameon=False, fontsize=8.0, loc="upper right")

    # --- Panel D (Bottom-Right): R-space Real Part Re[chi(R)] OR Fit Parameter Summary ---
    re_d = np.asarray(c.get("chir_re_data", []), dtype=float)
    re_f = np.asarray(c.get("chir_re_fit", []), dtype=float)
    if len(r) and len(re_d) == len(r) and len(re_f) == len(r):
        ax_br.axvspan(result.rmin, result.rmax, color=c_win, alpha=0.65)
        ax_br.plot(r, re_d, "o", ms=2.8, mfc="none", mec=c_data, mew=0.9, label="Data Re[χ(R)]")
        ax_br.plot(r, re_f, color=c_fit, lw=1.5, label="Fit Re[χ(R)]")
        ax_br.axhline(0, color="#aaaaaa", ls=":", lw=0.8)
        ax_br.set_xlim(0, 6.0)
        ax_br.set_xlabel(r"$R$ (without phase correction, $\mathrm{\AA}$)")
        ax_br.set_ylabel(rf"$\mathrm{{Re}}[\chi(R)]$ ($\mathrm{{\AA}}^{{-{kw + 1}}}$)")
        ax_br.set_title(r"(d) R-Space Real Part $\mathrm{Re}[\chi(R)]$", loc="left", fontweight="bold")
        ax_br.legend(frameon=False, fontsize=8.5, loc="upper right")
    else:
        # Render clean parameter summary card in Panel D for magnitude-only data
        ax_br.axis("off")
        lines = [
            f"Fit Summary: {result.fit_name}",
            f"Edge: {result.element} {result.edge}-edge",
            f"Column: {result.signal_column}",
            f"Backend: {result.backend}  [{result.overall_grade}]",
            f"R-factor = {result.r_factor:.5f}  (N_v/N_idp = {result.n_varys}/{result.n_idp:.1f})",
            f"S0^2 = {result.s02:.4f} +/- {result.s02_err:.4f} ({'fixed' if result.s02_is_fixed else 'fitted'})",
            f"Delta E0 = {result.e0_shift:+.2f} +/- {result.e0_shift_err:.2f} eV",
            "",
            "Fitted Paths:",
        ]
        for p in result.paths:
            cn_txt = f"{p.cn:.2f} (fixed)" if p.cn_is_fixed else f"{p.cn:.2f} +/- {p.cn_err:.2f}"
            lines.append(f"  - {p.label}: CN={cn_txt}")
            lines.append(
                f"    R={p.r_fit:.4f}+/-{p.r_err:.4f} A, "
                f"s^2={p.sigma2 * 1e3:.2f}+/-{p.sigma2_err * 1e3:.2f}e-3 A^2"
            )
        ax_br.text(
            0.03, 0.95, "\n".join(lines),
            va="top", ha="left", family="monospace", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f9fa", edgecolor="#cccccc"),
            transform=ax_br.transAxes,
        )

    # Overall suptitle with key metrics
    path_brief = "; ".join(
        f"{p.label.split(' ')[0]}: CN={p.cn:.2f}, R={p.r_fit:.3f} Å, σ²={p.sigma2 * 1e3:.2f}×10⁻³ Å²"
        for p in result.paths[:2]
    )
    s02_tag = f"S₀²={result.s02:.3f} (fixed)" if result.s02_is_fixed else f"S₀²={result.s02:.3f}±{result.s02_err:.3f}"
    fig.suptitle(
        f"{result.fit_name} ({result.element} {result.edge}-edge) | {s02_tag} | ΔE₀={result.e0_shift:+.2f} eV | R-factor={result.r_factor:.4f} [{result.overall_grade}]\n{path_brief}",
        fontsize=10.5,
        fontweight="bold",
    )

    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def export_excel_report(results: List[AutoFitResult], output_path: str | Path) -> Path:
    """Create a publication-formatted Excel workbook summarizing one or more EXAFS fits."""
    wb = Workbook()

    # Styles
    header_fill = PatternFill("solid", fgColor="1B365D")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    bold_font = Font(bold=True, size=10)
    thin = Side(style="thin", color="D0D7DE")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Sheet 1: Publication EXAFS Fitting Table
    ws1 = wb.active
    ws1.title = "EXAFS_Summary"
    headers = [
        "Sample / Fit",
        "Mode",
        "Element / Edge",
        "Path",
        "CN",
        "R (Å)",
        "σ² (10⁻³ Å²)",
        "ΔE₀ (eV)",
        "S₀²",
        "R-factor",
        "k-range (Å⁻¹)",
        "R-range (Å)",
        "N_vary / N_idp",
        "Grade",
    ]
    ws1.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws1.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border

    row_num = 2
    for res in results:
        for idx, p in enumerate(res.paths):
            cn_str = f"{p.cn:.2f} (fixed)" if p.cn_is_fixed else f"{p.cn:.2f} ± {p.cn_err:.2f}"
            r_str = f"{p.r_fit:.3f} ± {p.r_err:.3f}" if p.r_err > 0 else f"{p.r_fit:.3f}"
            ss_str = f"{p.sigma2 * 1e3:.2f} ± {p.sigma2_err * 1e3:.2f}" if p.sigma2_err > 0 else f"{p.sigma2 * 1e3:.2f}"
            e0_str = f"{p.e0_shift:+.2f} ± {p.e0_err:.2f}" if idx == 0 else "—"
            s02_str = (
                f"{res.s02:.3f} (fixed)" if res.s02_is_fixed else f"{res.s02:.3f} ± {res.s02_err:.3f}"
            ) if idx == 0 else "—"
            row = [
                res.fit_name if idx == 0 else "",
                res.mode if idx == 0 else "",
                f"{res.element} {res.edge}" if idx == 0 else "",
                p.label,
                cn_str,
                r_str,
                ss_str,
                e0_str,
                s02_str,
                round(res.r_factor, 5) if idx == 0 else "",
                f"[{res.kmin:.1f}, {res.kmax:.1f}]" if idx == 0 else "",
                f"[{res.rmin:.2f}, {res.rmax:.2f}]" if idx == 0 else "",
                f"{res.n_varys} / {res.n_idp:.1f}" if idx == 0 else "",
                res.overall_grade if idx == 0 else "",
            ]
            ws1.append(row)
            for col_idx in range(1, len(headers) + 1):
                c = ws1.cell(row=row_num, column=col_idx)
                c.border = border
                c.alignment = Alignment(horizontal="center" if col_idx >= 5 else "left", vertical="center")
            row_num += 1

    # Sheet 2: Diagnostics & Correlations
    ws2 = wb.create_sheet("Diagnostics")
    ws2.append(["Sample / Fit", "Level", "Metric", "Message"])
    for col_idx in range(1, 5):
        cell = ws2.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
    for res in results:
        for d in res.diagnostics:
            ws2.append([res.fit_name, d.level, d.metric, d.message])
        for cs in getattr(res, "constraints_summary", []) or []:
            ws2.append([res.fit_name, "CONSTRAINT", "Constraints & SmartFit", cs])
        for n in res.notes:
            ws2.append([res.fit_name, "INFO", "Note", n])

    # Sheet 3 & 4: Curves for first result (convenient for single-fit reports)
    if len(results) == 1:
        res = results[0]
        ws_r = wb.create_sheet("R_Space_Curves")
        ws_r.append(["R (A)", "|chi(R)| Data", "|chi(R)| Fit", "Re[chi(R)] Data", "Re[chi(R)] Fit"])
        c = res.curves
        r_arr = c.get("r", [])
        md = c.get("chir_mag_data", [])
        mf = c.get("chir_mag_fit", [])
        rd = c.get("chir_re_data", [])
        rf = c.get("chir_re_fit", [])
        for i in range(len(r_arr)):
            ws_r.append([
                r_arr[i],
                md[i] if i < len(md) else None,
                mf[i] if i < len(mf) else None,
                rd[i] if i < len(rd) else None,
                rf[i] if i < len(rf) else None,
            ])

        if c.get("k") and (c.get("chi_data") or c.get("chi_fit")):
            ws_k = wb.create_sheet("k_Space_Curves")
            kw = int(c.get("plot_kweight", 2))
            ws_k.append(["k (A^-1)", "chi(k) Data", "chi(k) Fit", f"k^{kw}*chi Data", f"k^{kw}*chi Fit"])
            k_arr = c.get("k", [])
            cd = c.get("chi_data", [])
            cf = c.get("chi_fit", [])
            for i in range(len(k_arr)):
                kv = k_arr[i]
                dv = cd[i] if i < len(cd) else None
                fv = cf[i] if i < len(cf) else None
                ws_k.append([
                    kv, dv, fv,
                    (kv ** kw) * dv if dv is not None else None,
                    (kv ** kw) * fv if fv is not None else None,
                ])

    # Auto-fit column widths on summary sheets
    for ws in (ws1, ws2):
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            ws.column_dimensions[col[0].column_letter].width = min(55, max(12, max_len + 3))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(out))
    return out
