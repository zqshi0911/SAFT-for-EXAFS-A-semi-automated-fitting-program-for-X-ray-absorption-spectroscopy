"""Direct FEFF6 runner, feffNNNN.dat parser, and fast Python EXAFS/FFT evaluator.

Used for:
1) Fast multi-start global pre-search (to avoid local minima before Demeter/IFEFFIT refinement).
2) Direct |chi(R)|-magnitude fitting for Athena-exported R-space files.
3) Path listing and crystallographic metadata inspection.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import interp1d

from .config import ETOK, IFEFFIT_DK, IFEFFIT_DR, IFEFFIT_NFFT, build_demeter_env, find_demeter_base
from .structures import build_cluster_from_source, write_feff6_inp


@dataclass
class FeffPathData:
    """Parsed FEFF6 scattering path from `feffNNNN.dat`."""
    path_index: int
    file_path: str
    reff: float
    degen: float
    nleg: int
    label: str
    k: np.ndarray
    real_2phc: np.ndarray
    mag_feff: np.ndarray
    phase: np.ndarray
    red_factor: np.ndarray
    lam: np.ndarray
    real_p: np.ndarray
    # Derived effective amplitude and total phase on k grid:
    # chi(k) = (N * S02 / (k * R^2)) * |F_eff(k)| * red_factor * exp(-2*R/lam - 2*sigma2*k^2) * sin(2*k*R + phi_total(k))
    # (with exact p(k) dispersion matching IFEFFIT/Larch feffdat!)
    amp_eff: np.ndarray
    phi_total: np.ndarray
    atom_tags: List[str] = field(default_factory=list)
    scatterer: str = ""
    amp_ratio: float = 0.0


def run_feff6_for_structure(
    structure_source: str,
    absorber: str,
    edge: str,
    work_dir: str | Path,
    rmax: float = 5.5,
    demeter_base: Optional[str] = None,
) -> Tuple[Path, List[FeffPathData]]:
    """Generate `feff.inp`, execute `feff6.exe`, and parse all resulting `feffNNNN.dat` paths."""
    wdir = Path(work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)

    cluster, title = build_cluster_from_source(structure_source, absorber, rmax=rmax + 1.0)
    feff_inp = write_feff6_inp(
        wdir / "feff.inp",
        cluster=cluster,
        absorber=absorber,
        edge=edge,
        rmax=rmax,
        title=title,
    )

    base = find_demeter_base(demeter_base)
    feff6_exe = base / "c" / "bin" / "feff6.exe"
    env = build_demeter_env(base)

    proc = subprocess.run(
        [str(feff6_exe)],
        cwd=str(wdir),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"feff6.exe failed (code {proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    paths = parse_feff_directory(wdir)
    if not paths:
        raise RuntimeError(f"FEFF6 produced no feffNNNN.dat files in {wdir}.\nStdout:\n{proc.stdout}")
    return feff_inp, paths


def _parse_files_dat_amp_ratios(feff_dir: Path) -> Dict[str, float]:
    """Parse FEFF6 `files.dat` to extract relative amplitude importance (0..100%) per feffNNNN.dat."""
    fdat = feff_dir / "files.dat"
    ratios: Dict[str, float] = {}
    if not fdat.exists():
        return ratios
    for line in fdat.read_text(encoding="ascii", errors="replace").splitlines():
        s = line.strip()
        if re.match(r"^feff\d{4}\.dat\b", s):
            parts = s.split()
            if len(parts) >= 3:
                try:
                    ratios[parts[0]] = float(parts[2])
                except ValueError:
                    pass
    return ratios


def parse_feff_directory(feff_dir: str | Path) -> List[FeffPathData]:
    """Parse `files.dat` and all `feffNNNN.dat` files in a FEFF6 output directory."""
    d = Path(feff_dir)
    amp_ratios = _parse_files_dat_amp_ratios(d)
    feff_files = sorted(d.glob("feff[0-9][0-9][0-9][0-9].dat"))
    paths: List[FeffPathData] = []
    for idx, fp in enumerate(feff_files, start=1):
        p = parse_feff_dat(fp, path_index=idx)
        p.amp_ratio = amp_ratios.get(fp.name, 0.0)
        paths.append(p)
    return paths


def parse_feff_dat(file_path: str | Path, path_index: int = 1) -> FeffPathData:
    """Parse a single FEFF6 `feffNNNN.dat` file."""
    p = Path(file_path)
    lines = p.read_text(encoding="ascii", errors="replace").splitlines()

    nleg = 2
    degen = 1.0
    reff = 2.5
    atom_tags: List[str] = []
    data_start = None

    for i, line in enumerate(lines):
        if "nleg, deg, reff" in line.lower():
            parts = line.split()
            nleg = int(parts[0])
            degen = float(parts[1])
            reff = float(parts[2])
            # Read geometry lines immediately following (nleg lines)
            for j in range(i + 2, min(i + 2 + nleg, len(lines))):
                gparts = lines[j].split()
                if len(gparts) >= 6:
                    atom_tags.append(gparts[5])
        if "real[2*phc]" in line.lower() and "mag[feff]" in line.lower():
            data_start = i + 1
            break

    if data_start is None:
        raise ValueError(f"Could not find FEFF data table header in {p}")

    rows = []
    for line in lines[data_start:]:
        s = line.strip()
        if not s:
            continue
        parts = s.split()
        if len(parts) >= 7:
            try:
                rows.append([float(x) for x in parts[:7]])
            except ValueError:
                break

    arr = np.asarray(rows, dtype=float)
    k = arr[:, 0]
    real_2phc = arr[:, 1]
    mag_feff = arr[:, 2]
    phase = arr[:, 3]
    red_factor = arr[:, 4]
    lam = arr[:, 5]
    real_p = arr[:, 6]

    # Build readable label, e.g. 'Ni-Ni (2.49 A)' or 'Ni-Ni-Ni (MS 3L, 3.74 A)'
    if len(atom_tags) >= 2:
        if nleg == 2:
            label = f"{atom_tags[0]}-{atom_tags[1]} ({reff:.2f} A)"
        else:
            label = f"{'-'.join(atom_tags)} (MS {nleg}L, {reff:.2f} A)"
        scatterer = atom_tags[1] if nleg == 2 else "-".join(atom_tags[1:])
    else:
        label = f"Path{path_index} ({reff:.2f} A)"
        scatterer = ""

    # Standard FEFF/IFEFFIT amplitude & phase factors
    # F_eff_total = mag_feff * red_factor
    amp_eff = mag_feff * red_factor
    phi_total = real_2phc + phase

    return FeffPathData(
        path_index=path_index,
        file_path=str(p),
        reff=reff,
        degen=degen,
        nleg=nleg,
        label=label,
        k=k,
        real_2phc=real_2phc,
        mag_feff=mag_feff,
        phase=phase,
        red_factor=red_factor,
        lam=lam,
        real_p=real_p,
        amp_eff=amp_eff,
        phi_total=phi_total,
        atom_tags=atom_tags,
        scatterer=scatterer,
    )


def preview_feff_paths(
    structure_source: str,
    absorber: str,
    edge: str = "K",
    rmax: float = 5.0,
    rmin_win: Optional[float] = None,
    rmax_win: Optional[float] = None,
    max_paths: int = 60,
    demeter_base: Optional[str] = None,
) -> Dict[str, Any]:
    """Standalone Step-2 helper: resolve crystal structure, run FEFF6, and return inspectable path table.

    Allows users to inspect every FEFF6 scattering path (scatterer, legs, degeneracy N, Reff,
    relative amplitude %, single/multiple scattering, R-window match) BEFORE selecting paths to fit.
    """
    edge_u = (edge or "K").upper()
    cluster, title = build_cluster_from_source(structure_source, absorber, rmax=rmax + 1.0)
    el_counts = dict(Counter(atom[3] for atom in cluster))

    tmp_dir = Path(tempfile.mkdtemp(prefix="xas_prev_"))
    try:
        write_feff6_inp(
            tmp_dir / "feff.inp",
            cluster=cluster,
            absorber=absorber,
            edge=edge_u,
            rmax=rmax,
            title=title,
        )
        base = find_demeter_base(demeter_base)
        feff6_exe = base / "c" / "bin" / "feff6.exe"
        env = build_demeter_env(base)
        proc = subprocess.run(
            [str(feff6_exe)],
            cwd=str(tmp_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"feff6.exe failed (code {proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        feff_paths = parse_feff_directory(tmp_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Note: In EXAFS R-space without phase correction, FT peaks appear ~0.35-0.45 A lower than real R_eff!
    # So a path with real R_eff falls inside an uncorrected fit window [rmin_win, rmax_win] roughly when
    # (rmin_win + 0.15) <= R_eff <= (rmax_win + 0.65).
    out_paths: List[Dict[str, Any]] = []
    seen_labels: Dict[str, int] = {}
    for p in feff_paths[:max_paths]:
        is_ms = p.nleg > 2
        tags = p.atom_tags or [absorber, p.scatterer or "?"]
        route = " -> ".join(tags) + f" -> {tags[0]}"
        if p.nleg == 2:
            base_lbl = f"{tags[0]}-{tags[1]}"
        else:
            base_lbl = f"{'-'.join(tags)}(MS)"
        seen_labels[base_lbl] = seen_labels.get(base_lbl, 0) + 1
        suggested_label = base_lbl if seen_labels[base_lbl] == 1 else f"{base_lbl}_{seen_labels[base_lbl]}"

        in_win: Optional[bool] = None
        win_note = ""
        if rmin_win is not None and rmax_win is not None:
            r_apparent = p.reff - 0.38
            if (rmin_win - 0.25) <= r_apparent <= (rmax_win + 0.25):
                in_win = True
                win_note = f"约对应 R'≈{r_apparent:.2f} Å (窗口内)"
            elif r_apparent < (rmin_win - 0.25):
                in_win = False
                win_note = f"约对应 R'≈{r_apparent:.2f} Å (低于 R_min)"
            else:
                in_win = False
                win_note = f"约对应 R'≈{r_apparent:.2f} Å (超出 R_max)"

        out_paths.append({
            "path_index": p.path_index,
            "filename": Path(p.file_path).name,
            "nleg": p.nleg,
            "is_ms": is_ms,
            "type_tag": "SS" if not is_ms else f"MS({p.nleg}L)",
            "degen": round(float(p.degen), 3),
            "reff": round(float(p.reff), 4),
            "apparent_r": round(max(0.0, float(p.reff) - 0.38), 2),
            "amp_ratio": round(float(p.amp_ratio), 1),
            "scatterer": p.scatterer,
            "atom_tags": tags,
            "route": route,
            "label": p.label,
            "suggested_label": suggested_label,
            "structure_source": structure_source,
            "in_r_window": in_win,
            "r_window_note": win_note,
            "yaml_entry": {
                "label": suggested_label,
                "structure_source": structure_source,
                "path_index": p.path_index,
                "scatterer": p.scatterer if not is_ms else None,
                "approx_r": round(float(p.reff), 3),
                "cn_init": round(float(p.degen), 2),
            },
        })

    return {
        "structure_source": structure_source,
        "structure_title": title,
        "absorber": absorber,
        "edge": edge_u,
        "rmax": float(rmax),
        "n_cluster_atoms": len(cluster),
        "cluster_elements": el_counts,
        "total_paths": len(feff_paths),
        "paths": out_paths,
    }


def eval_feff_path_chi(
    path: FeffPathData,
    k_grid: np.ndarray,
    amp_factor: float,
    e0_shift: float,
    delr: float,
    sigma2: float,
    third_cumulant: float = 0.0,
) -> np.ndarray:
    """Evaluate EXAFS chi(k) for one FEFF6 path using the standard IFEFFIT/Larch FEFF equation.

    Note: `amp_factor` is the effective total amplitude = (N_coord / degen) * S02 * degen = N_coord * S02.
    Wait: FEFF6's `feffNNNN.dat` does NOT include degeneracy `degen` in `mag[feff]`, so:
        chi(k) = (N_coord * S02) * ...
    Therefore pass `amp_factor = N_coord * S02` directly (for a Foil with fixed N=degen, amp_factor = degen * S02).
    """
    # Shift k by delta_E0: q^2 = k^2 - ETOK * e0_shift
    k2_shifted = k_grid ** 2 - ETOK * e0_shift
    valid = k2_shifted > 1e-6
    q = np.zeros_like(k_grid)
    q[valid] = np.sqrt(k2_shifted[valid])

    # Interpolate FEFF tables onto q
    f_amp = interp1d(path.k, path.amp_eff, kind="linear", bounds_error=False, fill_value=0.0)
    f_phi = interp1d(path.k, path.phi_total, kind="linear", bounds_error=False, fill_value=0.0)
    f_lam = interp1d(path.k, path.lam, kind="linear", bounds_error=False, fill_value=1e6)
    f_p = interp1d(path.k, path.real_p, kind="linear", bounds_error=False, fill_value=0.0)

    amp_q = f_amp(q)
    phi_q = f_phi(q)
    lam_q = np.clip(f_lam(q), 1e-3, 1e6)
    p_q = f_p(q)

    r_eff = path.reff
    r_tot = r_eff + delr
    if r_tot <= 0.5:
        return np.zeros_like(k_grid)

    # Exact IFEFFIT/FEFF6 path equation:
    # chi(k) = amp_factor / (p * R^2) * amp_q * exp(-2*R/lam - 2*p^2*sigma2) * sin(2*q*R_eff + 2*p*delr + phi_q - 4/3*p^3*c3)
    # Using q in denominator where q>0 (matches IFEFFIT feffit equation to <0.5%)
    chi = np.zeros_like(k_grid)
    qv = q[valid]
    pv = np.where(p_q[valid] > 1e-4, p_q[valid], qv)

    prefac = (amp_factor / (qv * (r_tot ** 2))) * amp_q[valid]
    damp = np.exp(-2.0 * r_tot / lam_q[valid] - 2.0 * (pv ** 2) * sigma2)
    arg = 2.0 * qv * r_eff + 2.0 * pv * delr + phi_q[valid] - (4.0 / 3.0) * (pv ** 3) * third_cumulant
    chi[valid] = prefac * damp * np.sin(arg)
    return chi


def hanning_window(x: np.ndarray, xmin: float, xmax: float, dx: float = 1.0) -> np.ndarray:
    """IFEFFIT / Demeter Hanning (sill) FT window."""
    w = np.zeros_like(x, dtype=float)
    dx = max(0.0, float(dx))
    x1 = xmin - dx / 2.0
    x2 = xmin + dx / 2.0
    x3 = xmax - dx / 2.0
    x4 = xmax + dx / 2.0

    in_flat = (x >= x2) & (x <= x3)
    w[in_flat] = 1.0

    if dx > 1e-9:
        in_rise = (x > x1) & (x < x2)
        w[in_rise] = np.sin(0.5 * np.pi * (x[in_rise] - x1) / dx) ** 2
        in_fall = (x > x3) & (x < x4)
        w[in_fall] = np.cos(0.5 * np.pi * (x[in_fall] - x3) / dx) ** 2
    return w


def xftf_ifeffit(
    k: np.ndarray,
    chi: np.ndarray,
    kmin: float = 3.0,
    kmax: float = 12.0,
    dk: float = 1.0,
    kweight: float = 2.0,
    window: str = "hanning",
    nfft: int = IFEFFIT_NFFT,
) -> Tuple[np.ndarray, np.ndarray]:
    """IFEFFIT-compatible forward EXAFS Fourier transform chi(k) -> complex chi(R).

    Uses identical grid (`dk=0.05`, `nfft=2048`, `dr=pi/(nfft*dk)=0.0306796 A`) and
    normalization `dk / sqrt(pi)` as IFEFFIT / Athena / Artemis.
    """
    k_uni = np.arange(0, nfft) * IFEFFIT_DK
    f_chi = interp1d(k, chi, kind="linear", bounds_error=False, fill_value=0.0)
    chi_uni = f_chi(k_uni)

    win = hanning_window(k_uni, kmin, kmax, dk)
    weighted = chi_uni * (k_uni ** kweight) * win

    # IFEFFIT uses exp(+2 i k R) convention with factor dk / sqrt(pi)
    # numpy.fft.ifft computes (1/N) * sum(x * exp(+2pi i m n / N))
    # Since 2*k*R = 2*(m*dk)*(n*dr) = 2*pi*m*n / Nfft when dr = pi/(Nfft*dk),
    # sum(weighted * exp(+2 i k R)) == Nfft * ifft(weighted)!
    chir_complex = (IFEFFIT_DK / np.sqrt(np.pi)) * (nfft * np.fft.ifft(weighted))
    r_grid = np.arange(0, nfft // 2) * IFEFFIT_DR
    return r_grid, chir_complex[: nfft // 2]
