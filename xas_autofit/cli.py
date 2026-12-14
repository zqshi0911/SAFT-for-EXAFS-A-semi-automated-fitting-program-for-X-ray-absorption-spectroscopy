"""Command-line interface for xas_autofit."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .autofit import AutoEXAFSFitter, AutoFitResult, CalibrationStore
from .config import (
    FitConfig,
    PathSpec,
    check_demeter_environment,
    load_user_settings,
    save_user_settings,
)
from .reporting import export_excel_report, export_fit_reports
from .structures import list_builtin_structures


def _parse_path_arg(spec: str) -> PathSpec:
    """Parse CLI --path syntax:
    - 'Ni-N:pair:Ni-N@1.95'
    - 'Ni-Ni:Ni_fcc:1'
    - 'Fe-O:path/to/Fe2O3.cif:1'
    - 'Cu-Au:cod:9008463:1'
    - 'Cu-Au:cod_search:Cu3Au:1:share_ss=ss_all'
    - 'Fe-Ti:cod_search:TiO2;sg=P42/mnm|surface=110|dope=Ti->Fe:3:sigma2=0.010'
    - 'Ni-Ni:Ni_fcc:2:cn=6'
    """
    parts = spec.split(":")
    if len(parts) < 2:
        raise ValueError(f"Invalid --path '{spec}'. Expected 'Label:source[:path_index]' or 'Label:pair:M-L@R'.")
    label = parts[0].strip()
    head = parts[1].strip().lower()
    if head in ("pair", "cod", "cod_search"):
        if len(parts) < 3:
            raise ValueError(f"Invalid path '{spec}'. Expected 'Label:{head}:<spec>[:path_index]'.")
        source = f"{parts[1].strip()}:{parts[2].strip()}"
        rest = parts[3:]
    elif len(parts) >= 3 and len(parts[1]) == 1 and parts[2].startswith(("\\", "/")):
        # Windows drive letter like C:\foo.cif
        source = f"{parts[1]}:{parts[2]}"
        rest = parts[3:]
    else:
        source = parts[1].strip()
        rest = parts[2:]

    if rest and rest[0].strip().isdigit():
        pidx = int(rest[0].strip())
        extra = rest[1:]
    else:
        pidx = 1
        extra = rest

    cn_fixed = None
    sigma2_fixed = None
    share_sigma2_group = None
    scatterer = None
    approx_r = None
    for tok in extra:
        tok = tok.strip()
        if tok.startswith("cn="):
            cn_fixed = float(tok.split("=", 1)[1])
        elif tok.startswith("sigma2="):
            sigma2_fixed = float(tok.split("=", 1)[1])
        elif tok.startswith("share_ss="):
            share_sigma2_group = tok.split("=", 1)[1].strip()
        elif tok.startswith("scatterer="):
            scatterer = tok.split("=", 1)[1].strip()
        elif tok.startswith("r="):
            approx_r = float(tok.split("=", 1)[1])

    return PathSpec(
        label=label,
        structure_source=source,
        path_index=pidx,
        scatterer=scatterer,
        approx_r=approx_r,
        cn_fixed=cn_fixed,
        sigma2_fixed=sigma2_fixed,
        share_sigma2_group=share_sigma2_group,
    )


def _extract_hint_reffs(path_specs: List[PathSpec]) -> List[float]:
    """Extract approximate bond lengths (Reff hints) from CLI --path specs if available."""
    import re as _re

    reffs: List[float] = []
    for ps in path_specs:
        if ps.approx_r is not None and ps.approx_r > 0:
            reffs.append(float(ps.approx_r))
        elif ps.structure_source and ps.structure_source.lower().startswith("pair:"):
            m = _re.search(r"@([0-9]+(?:\.[0-9]+)?)", ps.structure_source)
            if m:
                reffs.append(float(m.group(1)))
    return reffs


def _print_preview_summary(prev: Dict[str, Any], file_path: str) -> None:
    """Print pre-fit k/R spectrum preview, FT peaks, and explicit Chinese auto-window explanations."""
    rec = prev["recommended"]
    eff = prev["effective_window"]
    print("=" * 84)
    print(f" PRE-FIT SPECTRA PREVIEW : {Path(file_path).name}")
    print("=" * 84)
    el = prev.get("element") or "?"
    ed = prev.get("edge") or "?"
    e0_s = f"{prev['e0']:.2f} eV" if prev.get("e0") is not None else "N/A"
    step_s = f"{prev['edge_step']:.4f}" if prev.get("edge_step") is not None else "N/A"
    kmax_s = f"{prev['kmax_data']:.2f} A^-1" if prev.get("kmax_data") is not None else "N/A"
    print(f" Data Kind  : {prev['data_kind']}  |  Channel: {prev.get('signal_column') or '-'}")
    print(f" Edge / E0  : {el} {ed}-edge  |  E0 = {e0_s}  |  Edge step = {step_s}  |  Data k_max = {kmax_s}")
    print(f" FT Setting : k = [{eff['kmin']:.1f}, {eff['kmax']:.1f}] A^-1, dk = {eff['dk']:.1f}, k-weight = {prev['kweight']}, Rbkg = {prev['rbkg']:.2f} A")

    peaks = prev.get("ft_peaks") or []
    if peaks:
        pk_str = ",  ".join(f"R={p['r']:.2f} A (mag={p['mag']:.3f}, ~键长 {p['r'] + 0.38:.2f} A)" for p in peaks[:5])
        print(f" FT Peaks   : {pk_str}")
    else:
        print(" FT Peaks   : (未在 R=1.0-5.0 A 检测到显著峰)")

    print("-" * 84)
    print(f" 推荐 k 窗口 : [{rec['kmin']:.1f}, {rec['kmax']:.1f}] A^-1")
    print(f"   选窗依据  : {rec['k_reason']}")
    print(f" 推荐 R 窗口 : [{rec['rmin']:.2f}, {rec['rmax']:.2f}] A")
    print(f"   选窗依据  : {rec['r_reason']}")
    print(f" 信息量评估  : N_idp ≈ {rec['n_idp']:.2f}  |  瑞利空间分辨率 δR ≈ {rec['rayleigh_dr']:.3f} A")
    for note in prev.get("notes") or []:
        print(f"   [注] {note}")
    print("=" * 84)


def _save_preview_plot(prev: Dict[str, Any], out_path: str | Path) -> Path:
    """Save a 2-panel k-space + R-space pre-fit preview PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    curves = prev["curves"]
    rec = prev["recommended"]
    eff = prev["effective_window"]
    kw = int(prev.get("kweight", 2))
    has_k = bool(curves.get("k") and curves.get("chi"))

    fig, axes = plt.subplots(1, 2 if has_k else 1, figsize=(11.5 if has_k else 6.2, 4.4), dpi=180)
    if not has_k:
        axes = [axes]

    if has_k:
        ax_k = axes[0]
        k = np.asarray(curves["k"], dtype=float)
        chi = np.asarray(curves["chi"], dtype=float)
        y_k = (k ** kw) * chi
        ax_k.plot(k, y_k, color="#1f77b4", lw=1.4, label=f"$k^{kw}\\chi(k)$")
        ax_k.axvspan(eff["kmin"], eff["kmax"], color="#2ca02c", alpha=0.14, label=f"k window [{eff['kmin']:.1f}, {eff['kmax']:.1f}]")
        ax_k.axhline(0.0, color="#888888", lw=0.7, ls="--")
        ax_k.set_xlabel(r"$k\ (\mathrm{\AA}^{-1})$")
        ax_k.set_ylabel(rf"$k^{kw}\chi(k)\ (\mathrm{{\AA}}^{{-{kw}}})$")
        ax_k.set_title("Pre-Fit k-Space Preview")
        ax_k.legend(frameon=False, fontsize=8.5)
        ax_k.grid(alpha=0.25)

    ax_r = axes[-1]
    r = np.asarray(curves.get("r") or [], dtype=float)
    mag = np.asarray(curves.get("chir_mag") or [], dtype=float)
    re_part = np.asarray(curves.get("chir_re") or [], dtype=float)
    if len(r) and len(mag):
        ax_r.plot(r, mag, color="#d62728", lw=1.6, label=r"$|\chi(R)|$")
        if len(re_part) == len(r):
            ax_r.plot(r, re_part, color="#7f7f7f", lw=0.9, alpha=0.75, label=r"$\mathrm{Re}[\chi(R)]$")
        ax_r.axvspan(rec["rmin"], rec["rmax"], color="#ff7f0e", alpha=0.15, label=f"R window [{rec['rmin']:.2f}, {rec['rmax']:.2f}]")
        for pk in (prev.get("ft_peaks") or [])[:4]:
            ax_r.axvline(pk["r"], color="#9467bd", lw=0.8, ls=":")
            ax_r.text(pk["r"], pk["mag"], f" {pk['r']:.2f}", fontsize=7.5, color="#6a3d9a", va="bottom")
    ax_r.set_xlabel(r"$R\ (\mathrm{\AA})$ (uncorrected)")
    ax_r.set_ylabel(rf"$|\chi(R)|\ (\mathrm{{\AA}}^{{-{kw + 1}}})$")
    ax_r.set_title("Pre-Fit R-Space Preview")
    ax_r.legend(frameon=False, fontsize=8.5)
    ax_r.grid(alpha=0.25)

    fig.tight_layout()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    return dest


def _print_result(res: AutoFitResult) -> None:
    print("=" * 78)
    print(f" FIT RESULT : {res.fit_name}  [{res.overall_grade}]")
    print("=" * 78)
    print(f" Data       : {res.data_file}  (column: {res.signal_column})")
    print(f" Edge       : {res.element} {res.edge}-edge  |  Backend: {res.backend}")
    print(f" Structure  : {res.structure_info}")
    print(f" Windows    : k = [{res.kmin:.1f}, {res.kmax:.1f}] A^-1 (kw={res.kweights}), R = [{res.rmin:.2f}, {res.rmax:.2f}] A")
    print(f" Statistics : R-factor = {res.r_factor:.5f} | red_chi2 = {res.reduced_chi_square:.2f} | N_varys/N_idp = {res.n_varys}/{res.n_idp:.2f}")
    s02_tag = "(fixed)" if res.s02_is_fixed else f"+/- {res.s02_err:.4f}"
    print(f" Amplitude  : S0^2 = {res.s02:.4f} {s02_tag}  |  Delta E0 = {res.e0_shift:+.2f} +/- {res.e0_shift_err:.2f} eV")
    print("-" * 78)
    print(f" {'Path':<24s} {'CN':<15s} {'R (A)':<18s} {'sigma^2 (10^-3 A^2)':<20s}")
    print("-" * 78)
    for p in res.paths:
        cn_s = f"{p.cn:.2f} (fix)" if p.cn_is_fixed else f"{p.cn:.2f}+/-{p.cn_err:.2f}"
        r_s = f"{p.r_fit:.4f}+/-{p.r_err:.4f}"
        ss_s = f"{p.sigma2 * 1e3:.2f}+/-{p.sigma2_err * 1e3:.2f}"
        print(f" {p.label:<24s} {cn_s:<15s} {r_s:<18s} {ss_s:<20s}")
    print("-" * 78)
    print(" Diagnostics:")
    for d in res.diagnostics:
        print(f"   [{d.level:<4s}] {d.metric}: {d.message}")
    if res.constraints_summary:
        print("-" * 78)
        print(" 本次拟合采用的约束与智能策略说明 (Constraints & Smart-Fit Summary):")
        for item in res.constraints_summary:
            print(f"   * {item}")
    if res.output_files:
        print("-" * 78)
        print(" Exported files:")
        for k, v in res.output_files.items():
            print(f"   - {k:<14s}: {v}")
    else:
        print("-" * 78)
        print(" [未自动保存] 拟合结果未写入输出目录（可调整参数后重跑，或添加 --save-failed 强制保存）。")
    print("=" * 78)


def _config_from_dict(d: Dict[str, Any]) -> FitConfig:
    paths = []
    for p in d.get("paths", []):
        paths.append(PathSpec(
            label=p["label"],
            structure_source=p.get("structure_source") or p.get("structure"),
            path_index=int(p.get("path_index", 1)),
            scatterer=p.get("scatterer"),
            approx_r=p.get("approx_r"),
            cn_fixed=p.get("cn_fixed"),
            cn_init=float(p.get("cn_init", 4.0)),
            r_shift_init=float(p.get("r_shift_init", 0.0)),
            sigma2_init=float(p.get("sigma2_init", 0.005)),
            sigma2_fixed=p.get("sigma2_fixed"),
            share_e0=bool(p.get("share_e0", True)),
            e0_group=p.get("e0_group", "enot"),
            share_sigma2_group=p.get("share_sigma2_group"),
            share_delr_group=p.get("share_delr_group"),
        ))
    return FitConfig(
        data_file=d["data_file"],
        mode=d.get("mode", "foil"),
        name=d.get("name"),
        element=d.get("element"),
        edge=d.get("edge"),
        column_mode=d.get("column_mode", "auto"),
        signal_column=d.get("signal_column"),
        prj_group=d.get("prj_group"),
        e0=d.get("e0"),
        rbkg=float(d.get("rbkg", 1.0)),
        kmin=d.get("kmin"),
        kmax=d.get("kmax"),
        dk=float(d.get("dk", 1.0)),
        kwindow=d.get("kwindow", "hanning"),
        rmin=d.get("rmin"),
        rmax=d.get("rmax"),
        kweights=[int(w) for w in d.get("kweights", [1, 2, 3])],
        fit_space=d.get("fit_space", "r"),
        s02_fixed=d.get("s02_fixed"),
        s02_init=float(d.get("s02_init", 0.85)),
        calibration_name=d.get("calibration_name"),
        structure=d.get("structure"),
        n_shells=int(d.get("n_shells", 1)),
        paths=paths,
        rmag_kweight=int(d.get("rmag_kweight", 3)),
        rmag_kmin=float(d.get("rmag_kmin", 3.0)),
        rmag_kmax=float(d.get("rmag_kmax", 12.0)),
        output_dir=d.get("output_dir", "results"),
        save_demeter_projects=bool(d.get("save_demeter_projects", True)),
        global_presearch=bool(d.get("global_presearch", True)),
        auto_constrain=bool(d.get("auto_constrain", True)),
        smart_fit=bool(d.get("smart_fit", True)),
        max_dof_ratio=float(d.get("max_dof_ratio", 0.75)),
        demeter_base=d.get("demeter_base"),
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="xas_autofit",
        description="Automated Synchrotron XAS / EXAFS Fitting Program (Hybrid Demeter/IFEFFIT + Python)",
    )
    parser.add_argument("--demeter-base", default=None, help="Path to DemeterPerl directory")
    parser.add_argument("--cal-file", default="calibrations.json", help="Calibration store JSON path")

    sub = parser.add_subparsers(dest="command", required=True)

    # 0. config (View / check / save Demeter installation path)
    p_cfg = sub.add_parser("config", help="Display, test, or save the local DemeterPerl installation path")
    p_cfg.add_argument("--demeter-base", dest="cfg_demeter_base", default=None, help="Path to DemeterPerl directory to save or check")
    p_cfg.add_argument("--check", action="store_true", help="Check Demeter environment status without saving settings.json")
    p_cfg.add_argument("--json", action="store_true", help="Output environment status as JSON")

    # 1. inspect
    p_ins = sub.add_parser("inspect", help="Inspect an XAS data file (format, edge, E0, columns)")
    p_ins.add_argument("file", help="Path to XAS file")

    # 1a. preview (Pre-fit k-space & R-space preview + auto window explanations)
    p_prev = sub.add_parser("preview", help="Preview k-space & R-space spectra and explain auto-recommended k/R windows before fitting")
    p_prev.add_argument("file", help="Path to XAS data file")
    p_prev.add_argument("--column-mode", default="auto", choices=["auto", "transmission", "fluorescence", "column"])
    p_prev.add_argument("--column", default=None, help="Specific signal column name or 1-based index")
    p_prev.add_argument("--prj-group", default=None, help="Group name/index inside Athena .prj file")
    p_prev.add_argument("--e0", type=float, default=None, help="Manual E0 in eV")
    p_prev.add_argument("--rbkg", type=float, default=1.0, help="AUTOBK Rbkg cutoff (default 1.0 A)")
    p_prev.add_argument("--kmin", type=float, default=None, help="Optional manual FT k_min (A^-1)")
    p_prev.add_argument("--kmax", type=float, default=None, help="Optional manual FT k_max (A^-1)")
    p_prev.add_argument("--dk", type=float, default=1.0, help="FT Hanning window sill dk (default 1.0)")
    p_prev.add_argument("--kweight", type=int, default=2, choices=[1, 2, 3], help="k-weight for preview FT (default 2)")
    p_prev.add_argument("--target-reffs", default=None, help="Optional comma-separated target path Reff values in A (e.g. '2.0,2.7') for path-aware R-window recommendation")
    p_prev.add_argument("--plot-out", default=None, help="Optional path to save k+R preview PNG (e.g. preview.png)")
    p_prev.add_argument("--json", action="store_true", help="Output full preview payload as JSON")

    # 1b. search-cod (Step 2A: Browse & choose crystal structures online)
    p_cod = sub.add_parser("search-cod", help="Search COD online for crystal structures (supports normal formulas like Cu3Au, Fe2O3, TiO2)")
    p_cod.add_argument("formula", help="Chemical formula (e.g. 'Cu3Au', 'Fe2O3', 'TiO2', 'CeO2', 'CuO')")
    p_cod.add_argument("--sg", default=None, help="Optional space group filter (e.g. 'Fm-3m', 'I4/m', 'Ia-3')")
    p_cod.add_argument("--mineral", default=None, help="Optional mineral name filter")
    p_cod.add_argument("--limit", type=int, default=10, help="Max results to display (default 10)")

    # 1c. paths (Step 2B: Preview FEFF6 scattering paths from a crystal before fitting)
    p_paths = sub.add_parser("paths", help="Generate & inspect FEFF6 scattering paths from a crystal structure before fitting")
    p_paths.add_argument("structure", help="Crystal source: cod:<id>, cod_search:<formula>, builtin (e.g. Pt_fcc), CIF path, or pair:M-L@R (supports |surface=110|dope=Mn->Ir)")
    p_paths.add_argument("--absorber", required=True, help="Absorbing element symbol (e.g. Pt, Ir, Ni, Er)")
    p_paths.add_argument("--edge", default="K", choices=["K", "L3", "L2", "L1"], help="Absorption edge (default K; use L3 for 5d/lanthanides)")
    p_paths.add_argument("--rmax", type=float, default=5.0, help="FEFF6 cluster R_max in Angstrom (default 5.0)")
    p_paths.add_argument("--rmin-win", type=float, default=None, help="Optional fit R_min (A) to highlight paths inside window")
    p_paths.add_argument("--rmax-win", type=float, default=None, help="Optional fit R_max (A) to highlight paths inside window")
    p_paths.add_argument("--ss-only", action="store_true", help="Show single-scattering (2-leg) paths only")
    p_paths.add_argument("--min-amp", type=float, default=0.0, help="Minimum FEFF relative amplitude %% (default 0)")
    p_paths.add_argument("--pick", default=None, help="Comma-separated path indices (e.g. '1,2') to print ready-to-use CLI --path & YAML snippets")
    p_paths.add_argument("--yaml", action="store_true", help="Output selected/top paths as a ready-to-paste YAML `paths:` block")
    p_paths.add_argument("--json", action="store_true", help="Output full path preview table as JSON")

    # 2. fit-foil
    p_foil = sub.add_parser("fit-foil", help="Fit a standard metal Foil to calibrate S0^2")
    _add_common_fit_args(p_foil)
    p_foil.add_argument("--calibration-name", default=None, help="Custom key to store S0^2 calibration")

    # 3. fit-sample
    p_samp = sub.add_parser("fit-sample", help="Fit a sample using Foil S0^2 calibration to determine CN & R")
    _add_common_fit_args(p_samp)
    p_samp.add_argument("--s02", type=float, default=None, help="Explicit fixed S0^2 value (overrides saved calibration)")
    p_samp.add_argument("--calibration-name", default=None, help="Calibration key to load S0^2 from")

    # 4. batch
    p_bat = sub.add_parser("batch", help="Run batch Foil -> Sample fits from a YAML/JSON configuration file")
    p_bat.add_argument("config", help="Path to YAML or JSON batch config file")
    p_bat.add_argument("--excel-out", default="results/batch_summary.xlsx", help="Combined Excel summary path")

    # 5. list-calibrations / list-structures
    sub.add_parser("list-calibrations", help="List all saved Foil S0^2 calibrations")
    sub.add_parser("list-structures", help="List built-in reference crystal structures")

    # 6. web
    p_web = sub.add_parser("web", help="Launch the interactive local Web GUI")
    p_web.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=8765, help="Port number (default 8765)")
    p_web.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")

    args = parser.parse_args(argv)

    if args.command == "config":
        target_base = args.cfg_demeter_base if args.cfg_demeter_base is not None else args.demeter_base
        saved = False
        rejected_save = False
        if target_base is not None and not args.check:
            clean_base = target_base.strip()
            env = check_demeter_environment(clean_base or None)
            if env.get("ok") or not clean_base:
                settings = save_user_settings({"demeter_base": clean_base})
                env = check_demeter_environment(clean_base or None)
                saved = True
            else:
                settings = load_user_settings()
                rejected_save = True
        else:
            settings = load_user_settings()
            env = check_demeter_environment(target_base)

        if args.json:
            print(json.dumps({"ok": env.get("ok", False), "saved": saved, "env": env, "settings": settings}, indent=2, ensure_ascii=False))
            return 0 if env.get("ok") else 1

        print("=" * 78)
        print(" xas_autofit Demeter / Athena Environment Configuration")
        print("=" * 78)
        if saved:
            print(" [Saved] 已保存 demeter_base 至本地 settings.json")
        elif rejected_save:
            print(" [Not Saved] 路径检测未通过，未修改本地 settings.json，请检查路径后重试。")
        print(f" Status          : {'READY (可用)' if env.get('ok') else 'NOT READY (未就绪)'}")
        print(f" Demeter Base    : {env.get('demeter_base') or '(未检测到)'}  [source: {env.get('source', '-')}]")
        print(f" perl            : {env.get('perl_exe') or '(缺失)'}")
        print(f" feff6           : {env.get('feff6_exe') or '(缺失)'}")
        print(f" IFEFFIT dir     : {env.get('ifeffit_dir') or '(缺失)'}")
        if env.get("demeter_version"):
            print(f" Demeter Version : {env.get('demeter_version')}")
        print(f" Saved Setting   : {env.get('saved_demeter_base') or '(未设置)'}")
        print(f" Env DEMETER_BASE: {env.get('env_demeter_base') or '(未设置)'}")
        if env.get("message"):
            print(f" Message         : {env['message']}")
        print("=" * 78)
        return 0 if env.get("ok") else 1

    if args.command == "list-structures":
        for s in list_builtin_structures():
            print(f"  {s['key']:<10s}  {s['description']:<42s}  1st shell: CN={s['first_shell_cn']:.0f}, R={s['first_shell_r']:.4f} A")
        return 0

    if args.command == "list-calibrations":
        store = CalibrationStore(args.cal_file)
        cals = store.load_all()
        if not cals:
            print("No saved Foil calibrations yet. Run `python -m xas_autofit fit-foil <foil_file>` first.")
            return 0
        for k, v in cals.items():
            print(
                f"  {k:<12s}  S0^2 = {v['s02']:.4f} +/- {v.get('s02_err', 0):.4f}  "
                f"R-factor = {v.get('r_factor', 0):.5f}  ({v.get('foil_file', '')})"
            )
        return 0

    if args.command == "web":
        from .web.server import launch_web_gui
        launch_web_gui(
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            demeter_base=args.demeter_base,
            calibration_file=args.cal_file,
        )
        return 0

    fitter = AutoEXAFSFitter(demeter_base=args.demeter_base, calibration_file=args.cal_file)

    if args.command == "preview":
        target_reffs: Optional[List[float]] = None
        if args.target_reffs:
            target_reffs = [float(x.strip()) for x in args.target_reffs.split(",") if x.strip()]
        prev = fitter.preview_spectra(
            file_path=args.file,
            column_mode=args.column_mode,
            signal_column=args.column,
            prj_group=args.prj_group,
            e0=args.e0,
            rbkg=args.rbkg,
            kmin=args.kmin,
            kmax=args.kmax,
            dk=args.dk,
            kweight=args.kweight,
            target_reffs=target_reffs,
        )
        if args.plot_out:
            saved_png = _save_preview_plot(prev, args.plot_out)
            prev["plot_out"] = str(saved_png.resolve())
        if args.json:
            print(json.dumps(prev, indent=2, ensure_ascii=False))
            return 0
        _print_preview_summary(prev, args.file)
        if args.plot_out:
            print(f" 预览图已保存至: {prev['plot_out']}")
        return 0

    if args.command == "inspect":
        info = fitter.inspect(args.file)
        print(json.dumps({
            "file_path": info.file_path,
            "data_kind": info.data_kind,
            "element": info.element,
            "edge": info.edge,
            "e0_est": info.e0_est,
            "edge_step_est": info.edge_step_est,
            "kmax_est": info.kmax_est,
            "columns": info.columns,
            "recommended_signal_col": info.recommended_signal_col,
            "prj_groups": info.prj_groups,
            "channel_comparison": info.channel_comparison,
            "notes": info.notes,
        }, indent=2, ensure_ascii=False))
        return 0

    if args.command == "search-cod":
        res = fitter.search_crystals(
            formula=args.formula,
            spacegroup=args.sg,
            mineral=args.mineral,
            max_results=args.limit,
        )
        print("=" * 96)
        print(f" COD Crystal Search: '{res['query']}'  (Hill: '{res['hill_formula']}')  |  Found: {res['count']}")
        print("=" * 96)
        if not res["entries"]:
            print("  未找到匹配晶体。请检查化学式或放宽 --sg 空间群筛选。")
            return 0
        print(f" {'COD ID':<10s} {'Formula':<14s} {'Space Group':<14s} {'a/b/c (A)':<22s} {'Title / Mineral'}")
        print("-" * 96)
        for e in res["entries"]:
            abc = f"{e['a'] or '-'}/{e['b'] or '-'}/{e['c'] or '-'}"
            if len(abc) > 21:
                abc = abc[:20] + "~"
            desc = (f"[{e['mineral']}] " if e.get("mineral") else "") + (e.get("title") or "")
            if len(desc) > 42:
                desc = desc[:39] + "..."
            print(f" {e['cod_id']:<10s} {e['formula']:<14s} {e['sg']:<14s} {abc:<22s} {desc}")
        print("-" * 96)
        top_id = res["entries"][0]["cod_id"]
        print(f" 下一步预览该晶体 FEFF 路径示例：")
        print(f"   python -m xas_autofit paths cod:{top_id} --absorber <元素> --edge <K|L3>")
        print("=" * 96)
        return 0

    if args.command == "paths":
        prev = fitter.preview_paths(
            structure_source=args.structure,
            absorber=args.absorber,
            edge=args.edge,
            rmax=args.rmax,
            rmin_win=args.rmin_win,
            rmax_win=args.rmax_win,
        )
        if args.json:
            print(json.dumps(prev, indent=2, ensure_ascii=False))
            return 0

        shown = [
            p for p in prev["paths"]
            if (not args.ss_only or not p["is_ms"]) and p["amp_ratio"] >= args.min_amp
        ]
        print("=" * 102)
        print(f" FEFF6 Path Preview : {prev['structure_title']}")
        print(f" Source             : {prev['structure_source']}")
        print(f" Absorber / Edge    : {prev['absorber']} {prev['edge']}-edge  |  Cluster: {prev['n_cluster_atoms']} atoms ({prev['cluster_elements']})  |  R_max={prev['rmax']:.1f} A")
        print("=" * 102)
        print(f" {'#':<4s} {'Type':<7s} {'Label':<14s} {'Scatterer':<10s} {'N(deg)':<8s} {'Reff(A)':<9s} {'R_app(A)':<9s} {'Amp%':<7s} {'Route / Window'}")
        print("-" * 102)
        for p in shown:
            win_tag = ""
            if p["in_r_window"] is True:
                win_tag = " [窗口内]"
            elif p["in_r_window"] is False:
                win_tag = " [窗口外]"
            print(
                f" {p['path_index']:<4d} {p['type_tag']:<7s} {p['suggested_label']:<14s} "
                f"{(p['scatterer'] or '-'):<10s} {p['degen']:<8.2f} {p['reff']:<9.4f} "
                f"~{p['apparent_r']:<8.2f} {p['amp_ratio']:<7.1f} {p['route']}{win_tag}"
            )
        print("-" * 102)
        print(" 注：R_app ≈ Reff - 0.38 A 为未做相位校正的 FT 峰大致位置，可用于快速对照实验 |chi(R)| 峰位。")

        # Determine picked paths (explicit --pick, or interactive prompt if --yaml & TTY, or top 3 SS)
        picked_ids: List[int] = []
        if args.pick:
            picked_ids = [int(x.strip()) for x in args.pick.split(",") if x.strip().isdigit()]
        elif args.yaml:
            picked_ids = [p["path_index"] for p in shown if not p["is_ms"]][:4]

        if picked_ids:
            by_idx = {p["path_index"]: p for p in prev["paths"]}
            picked = [by_idx[i] for i in picked_ids if i in by_idx]
            if picked:
                print("\n--- 可直接复用的 CLI --path 参数 ---")
                for p in picked:
                    print(f'  --path "{p["suggested_label"]}:{prev["structure_source"]}:{p["path_index"]}"')
                print("\n--- 可直接粘贴到 YAML 配置中的 paths: ---")
                yaml_block = {"paths": [p["yaml_entry"] for p in picked]}
                print(yaml.safe_dump(yaml_block, sort_keys=False, allow_unicode=True))
        else:
            print(" 提示：追加 `--pick 1,2` 可直接生成对应路径的 `--path` 命令与 YAML 配置块。")
        print("=" * 102)
        return 0

    if args.command in ("fit-foil", "fit-sample"):
        mode = "foil" if args.command == "fit-foil" else "sample"
        path_specs = [_parse_path_arg(p) for p in (args.path or [])]
        chosen_col_mode = args.column_mode
        chosen_col = args.column

        # Interactive startup prompt when dual-channel (transmission + fluorescence) data is detected
        if (
            chosen_col is None
            and chosen_col_mode == "auto"
            and not args.yes
            and sys.stdin.isatty()
        ):
            parsed = fitter.inspect(args.file)
            comp = parsed.channel_comparison or {}
            if comp.get("has_both"):
                tr = comp["transmission"]
                fl = comp["fluorescence"]
                rec = comp.get("recommended_mode", "transmission")
                print("\n" + "-" * 72)
                print(f" 检测到双通道数据 ({Path(args.file).name})，请确认采集模式：")
                t_mark = "  <-- [推荐]" if rec == "transmission" else ""
                f_mark = "  <-- [推荐：单原子/低负载样品建议荧光]" if rec == "fluorescence" else ""
                print(f"   [1] 透射 (Transmission) : {tr['column']:<18s} | 步长={tr['step']:.4f}, SNR={tr['snr']:.0f}{t_mark}")
                print(f"   [2] 荧光 (Fluorescence) : {fl['column']:<18s} | 步长={fl['step']:.4f}, SNR={fl['snr']:.0f}{f_mark}")
                if comp.get("reason"):
                    print(f"   诊断建议: {comp['reason']}")
                print("-" * 72)
                try:
                    ans = input(f" 请选择通道 [1=透射 / 2=荧光，直接回车采用推荐 ({'荧光' if rec == 'fluorescence' else '透射'})]: ").strip().lower()
                except EOFError:
                    ans = ""
                if ans in ("1", "t", "trans", "transmission"):
                    chosen_col_mode = "transmission"
                elif ans in ("2", "f", "fluor", "fluorescence"):
                    chosen_col_mode = "fluorescence"
                else:
                    chosen_col_mode = rec

        # Pre-fit window preview & explanation (interactive confirmation when TTY & not -y)
        chosen_kmin = args.kmin
        chosen_kmax = args.kmax
        chosen_rmin = args.rmin
        chosen_rmax = args.rmax
        kw_list = [int(w) for w in args.kweights.split(",")]
        if any(v is None for v in (chosen_kmin, chosen_kmax, chosen_rmin, chosen_rmax)):
            hint_reffs = _extract_hint_reffs(path_specs)
            prev = fitter.preview_spectra(
                file_path=args.file,
                column_mode=chosen_col_mode,
                signal_column=chosen_col,
                prj_group=args.prj_group,
                e0=args.e0,
                rbkg=args.rbkg,
                kmin=chosen_kmin,
                kmax=chosen_kmax,
                kweight=max(kw_list) if kw_list else 2,
                target_reffs=hint_reffs or None,
            )
            _print_preview_summary(prev, args.file)
            if sys.stdin.isatty() and not args.yes:
                try:
                    win_ans = input(
                        " 请确认拟合窗口 [直接回车采纳自动推荐，或输入 kmin,kmax,rmin,rmax 手动覆盖，如 3.0,12.0,1.2,3.2]: "
                    ).strip()
                except EOFError:
                    win_ans = ""
                if win_ans:
                    toks = [t for t in win_ans.replace("，", ",").replace(" ", ",").split(",") if t]
                    if len(toks) == 4:
                        try:
                            chosen_kmin, chosen_kmax, chosen_rmin, chosen_rmax = (float(t) for t in toks)
                            print(
                                f" -> 已采用自定义拟合窗口: k=[{chosen_kmin:.2f}, {chosen_kmax:.2f}] A^-1, "
                                f"R=[{chosen_rmin:.2f}, {chosen_rmax:.2f}] A"
                            )
                        except ValueError:
                            print(" [提示] 输入格式无法解析为 4 个数值，将继续采用自动推荐窗口。")
                    else:
                        print(" [提示] 需要 4 个数值 (kmin,kmax,rmin,rmax)，将继续采用自动推荐窗口。")

        # Run in a scratch folder first if not forcing failed-fit saves, so POOR fits never pollute results/
        stage_tmp = Path(tempfile.mkdtemp(prefix="xas_cli_")) if not args.save_failed else None
        run_out_dir = str(stage_tmp) if stage_tmp is not None else args.out
        cfg = FitConfig(
            data_file=args.file,
            mode=mode,
            name=args.name,
            element=args.element,
            edge=args.edge,
            column_mode=chosen_col_mode,
            signal_column=chosen_col,
            prj_group=args.prj_group,
            e0=args.e0,
            rbkg=args.rbkg,
            kmin=chosen_kmin,
            kmax=chosen_kmax,
            rmin=chosen_rmin,
            rmax=chosen_rmax,
            kweights=kw_list,
            s02_fixed=getattr(args, "s02", None),
            calibration_name=args.calibration_name,
            structure=args.structure,
            n_shells=args.n_shells,
            paths=path_specs,
            rmag_kweight=args.rmag_kweight,
            output_dir=run_out_dir,
            save_demeter_projects=not args.no_demeter_projects,
            global_presearch=not args.no_presearch,
            smart_fit=not args.no_smart_fit,
            demeter_base=args.demeter_base,
        )
        try:
            res = fitter.run(cfg)
            should_save = args.save_failed or (res.overall_grade != "POOR")
            if should_save:
                if stage_tmp is not None:
                    dest_dir = Path(args.out) / res.fit_name
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    new_files: Dict[str, str] = {}
                    for k, fp in list(res.output_files.items()):
                        src_p = Path(fp)
                        if src_p.exists():
                            dst_p = dest_dir / src_p.name
                            shutil.copy2(src_p, dst_p)
                            new_files[k] = str(dst_p)
                    res.output_files = new_files
                    export_fit_reports(res, output_dir=dest_dir, save_pdf=args.pdf)
                else:
                    export_fit_reports(res, save_pdf=args.pdf)
            else:
                res.output_files = {}
            _print_result(res)
        finally:
            if stage_tmp is not None:
                shutil.rmtree(stage_tmp, ignore_errors=True)
        return 0

    if args.command == "batch":
        raw = Path(args.config).read_text(encoding="utf-8")
        doc = yaml.safe_load(raw)
        jobs = doc.get("jobs", doc) if isinstance(doc, dict) else doc
        results: List[AutoFitResult] = []
        for idx, job in enumerate(jobs, start=1):
            print(f"\n>>> Running batch job {idx}/{len(jobs)}: {job.get('name', job.get('data_file'))}")
            cfg = _config_from_dict(job)
            res = fitter.run(cfg)
            export_fit_reports(res)
            _print_result(res)
            results.append(res)
        if results:
            xlsx = export_excel_report(results, args.excel_out)
            print(f"\nCombined batch Excel report saved to: {xlsx}")
        return 0

    return 0


def _add_common_fit_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("file", help="Path to XAS data file (ASCII, XDI, .prj, chi(k), or |chi(R)|)")
    p.add_argument("--name", default=None, help="Fit job name")
    p.add_argument("--element", default=None, help="Absorbing element symbol (auto-detected if omitted)")
    p.add_argument("--edge", default=None, help="Absorption edge K/L3/L2/L1 (auto-detected if omitted)")
    p.add_argument("--column-mode", default="auto", choices=["auto", "transmission", "fluorescence", "column"])
    p.add_argument("--column", default=None, help="Specific column name or 1-based index")
    p.add_argument("--prj-group", default=None, help="Group name/index inside Athena .prj file")
    p.add_argument("--structure", default=None, help="Built-in foil key (e.g. Ni_fcc, Pt_fcc) or CIF/POSCAR/XYZ path")
    p.add_argument("--n-shells", type=int, default=1, help="Number of shells to auto-select from structure")
    p.add_argument("--path", action="append", default=[], help="Explicit path: 'Label:source[:index]' or 'Label:pair:M-L@R'")
    p.add_argument("--e0", type=float, default=None, help="Manual E0 in eV")
    p.add_argument("--rbkg", type=float, default=1.0, help="AUTOBK Rbkg cutoff (default 1.0 A)")
    p.add_argument("--kmin", type=float, default=None, help="FT k_min (A^-1)")
    p.add_argument("--kmax", type=float, default=None, help="FT k_max (A^-1)")
    p.add_argument("--rmin", type=float, default=None, help="Fit R_min (A)")
    p.add_argument("--rmax", type=float, default=None, help="Fit R_max (A)")
    p.add_argument("--kweights", default="1,2,3", help="Comma-separated k-weights for simultaneous fit (default 1,2,3)")
    p.add_argument("--rmag-kweight", type=int, default=3, help="Assumed k-weight when fitting |chi(R)|-only files (default 3)")
    p.add_argument("--out", default="results", help="Output directory")
    p.add_argument("--pdf", action="store_true", help="Also export vector PDF figure")
    p.add_argument("--no-demeter-projects", action="store_true", help="Skip saving Athena .prj & Artemis .fpj")
    p.add_argument("--no-presearch", action="store_true", help="Skip Python global pre-search")
    p.add_argument("--no-smart-fit", action="store_true", help="Disable automatic anti-divergence staged recovery")
    p.add_argument("--save-failed", action="store_true", help="Still save output files even if fit grade is POOR")
    p.add_argument("-y", "--yes", action="store_true", help="Non-interactive mode (accept auto-recommended channel without prompting)")
