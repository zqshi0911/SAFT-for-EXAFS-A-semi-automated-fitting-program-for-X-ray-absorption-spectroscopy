"""Configuration, Demeter environment discovery, and X-ray absorption edge tables."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Common Windows and Unix/conda Demeter installation locations (searched after override, settings.json, DEMETER_BASE, PATH)
DEFAULT_DEMETER_CANDIDATES: List[str] = [
    r"C:\Strawberry\DemeterPerl",
    r"C:\DemeterPerl",
    r"D:\DemeterPerl",
    "~/DemeterPerl",
    "/usr/local",
    "/opt/demeter",
]

# Small in-process cache for Perl Demeter version probes: (perl_exe, base_dir) -> version or None
_DEMETER_VERSION_CACHE: Dict[Tuple[str, str], Optional[str]] = {}

# Physical constant: k [A^-1] = sqrt(ETOK * (E - E0) [eV])
ETOK = 0.26246842210319026

# Standard IFEFFIT / Demeter FFT grid spacing: dr = pi / (2048 * 0.05)
IFEFFIT_DR = 0.030679615757712823
IFEFFIT_DK = 0.05
IFEFFIT_NFFT = 2048


# Comprehensive X-ray absorption edge table (in eV): (symbol, edge) -> E0_eV
# Covers K edges (Z=13..56) and L3/L2/L1 edges (Z=40..92) commonly measured at synchrotrons.
XRAY_EDGES: Dict[Tuple[str, str], float] = {
    # 3d transition metals & light elements (K edges)
    ("Al", "K"): 1559.6,
    ("Si", "K"): 1839.0,
    ("P", "K"): 2145.5,
    ("S", "K"): 2472.0,
    ("Cl", "K"): 2822.4,
    ("K", "K"): 3608.4,
    ("Ca", "K"): 4038.5,
    ("Sc", "K"): 4492.8,
    ("Ti", "K"): 4966.4,
    ("V", "K"): 5465.1,
    ("Cr", "K"): 5989.2,
    ("Mn", "K"): 6539.0,
    ("Fe", "K"): 7112.0,
    ("Co", "K"): 7708.9,
    ("Ni", "K"): 8332.8,
    ("Cu", "K"): 8978.9,
    ("Zn", "K"): 9658.6,
    ("Ga", "K"): 10367.1,
    ("Ge", "K"): 11103.1,
    ("As", "K"): 11866.7,
    ("Se", "K"): 12657.8,
    ("Br", "K"): 13473.7,
    # 4d & 5p metals (K edges)
    ("Sr", "K"): 16104.6,
    ("Y", "K"): 17038.4,
    ("Zr", "K"): 17997.6,
    ("Nb", "K"): 18985.6,
    ("Mo", "K"): 19999.5,
    ("Ru", "K"): 22117.2,
    ("Rh", "K"): 23219.9,
    ("Pd", "K"): 24350.3,
    ("Ag", "K"): 25514.0,
    ("Cd", "K"): 26711.2,
    ("In", "K"): 27939.9,
    ("Sn", "K"): 29200.1,
    ("Sb", "K"): 30491.2,
    ("I", "K"): 33169.4,
    ("Ba", "K"): 37440.6,
    # Lanthanides & 5d metals (L3 edges - most common in catalysis/materials)
    ("La", "L3"): 5482.7,
    ("Ce", "L3"): 5723.4,
    ("Pr", "L3"): 5964.3,
    ("Nd", "L3"): 6207.9,
    ("Sm", "L3"): 6716.2,
    ("Eu", "L3"): 6976.9,
    ("Gd", "L3"): 7242.8,
    ("Tb", "L3"): 7514.0,
    ("Dy", "L3"): 7790.1,
    ("Ho", "L3"): 8071.1,
    ("Er", "L3"): 8357.9,
    ("Yb", "L3"): 8943.6,
    ("Lu", "L3"): 9244.1,
    ("Hf", "L3"): 9560.7,
    ("Ta", "L3"): 9881.1,
    ("W", "L3"): 10206.8,
    ("Re", "L3"): 10535.3,
    ("Os", "L3"): 10870.9,
    ("Ir", "L3"): 11215.2,
    ("Pt", "L3"): 11563.7,
    ("Au", "L3"): 11918.7,
    ("Hg", "L3"): 12283.9,
    ("Tl", "L3"): 12657.5,
    ("Pb", "L3"): 13035.2,
    ("Bi", "L3"): 13418.5,
    ("Th", "L3"): 16300.3,
    ("U", "L3"): 17166.3,
    # L2 edges for common 5d metals
    ("W", "L2"): 11544.0,
    ("Ir", "L2"): 12824.1,
    ("Pt", "L2"): 13272.6,
    ("Au", "L2"): 13733.6,
    ("Pb", "L2"): 15200.0,
}

# Atomic numbers for FEFF potentials
ATOMIC_NUMBERS: Dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26,
    "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34,
    "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42,
    "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58,
    "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66,
    "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71, "Hf": 72, "Ta": 73, "W": 74,
    "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82,
    "Bi": 83, "Th": 90, "U": 92,
}

EDGE_TO_FEFF_HOLE: Dict[str, int] = {
    "K": 1,
    "L1": 2,
    "L2": 3,
    "L3": 4,
    "M1": 5,
    "M2": 6,
    "M3": 7,
    "M4": 8,
    "M5": 9,
}


def get_settings_path(workspace_root: Optional[Path] = None) -> Path:
    """Return path to the user settings file (`settings.json`)."""
    root = Path(workspace_root) if workspace_root is not None else Path.cwd()
    return root / "settings.json"


def load_user_settings(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load persisted user settings from `settings.json` (returns `{}` if missing or corrupt)."""
    settings_path = Path(path) if path is not None else get_settings_path()
    if not settings_path.exists():
        return {}
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_user_settings(updates: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    """Merge `updates` into `settings.json` and persist as UTF-8 JSON."""
    settings_path = Path(path) if path is not None else get_settings_path()
    merged = load_user_settings(settings_path)
    for key, value in updates.items():
        if value is None:
            merged.pop(key, None)
        elif key == "demeter_base" and isinstance(value, str):
            cleaned = value.strip().strip('"').strip("'")
            if cleaned:
                merged[key] = cleaned
            else:
                merged.pop(key, None)
        else:
            merged[key] = value
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(merged, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return merged


def _clean_path_str(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip().strip('"').strip("'")
    return cleaned or None


def _inspect_root_dir(root: Path) -> Tuple[Optional[Path], Optional[Path], Optional[Path], Optional[Path]]:
    """Inspect a single candidate Demeter root directory.

    Supports both:
    - Windows DemeterPerl layout (`perl/bin/perl.exe` + `c/bin/feff6.exe`)
    - Unix/conda layout (`feff6` inside `root/bin` or `root/c/bin` + `perl` inside `root` or on PATH)
    """
    if not root.exists() or not root.is_dir():
        return None, None, None, None

    # 1. Windows DemeterPerl layout
    win_perl = root / "perl" / "bin" / "perl.exe"
    win_feff = next(
        (p for p in (root / "c" / "bin" / "feff6.exe", root / "c" / "bin" / "feff6l.exe") if p.is_file()),
        None,
    )
    win_ifeffit = root / "c" / "share" / "ifeffit"
    if win_perl.is_file() and win_feff is not None:
        return root, win_perl, win_feff, (win_ifeffit if win_ifeffit.is_dir() else None)

    # 2. Unix / conda / custom prefix layout
    feff_candidates = (
        root / "bin" / "feff6",
        root / "bin" / "feff6l",
        root / "bin" / "feff6.exe",
        root / "c" / "bin" / "feff6",
        root / "c" / "bin" / "feff6.exe",
        root / "c" / "bin" / "feff6l.exe",
        root / "feff6",
        root / "feff6.exe",
    )
    feff_exe = next((p for p in feff_candidates if p.is_file()), None)
    if feff_exe is None:
        return None, None, None, None

    perl_candidates = (
        root / "bin" / "perl",
        root / "perl" / "bin" / "perl",
        root / "perl" / "bin" / "perl.exe",
        root / "bin" / "perl.exe",
        root / "perl",
        root / "perl.exe",
    )
    perl_exe = next((p for p in perl_candidates if p.is_file()), None)
    if perl_exe is None:
        which_perl = shutil.which("perl") or shutil.which("perl.exe")
        if which_perl:
            perl_exe = Path(which_perl)

    if perl_exe is None:
        return None, None, None, None

    ifeffit_dir = next(
        (
            d
            for d in (
                root / "c" / "share" / "ifeffit",
                root / "share" / "ifeffit",
                root / "lib" / "ifeffit",
            )
            if d.is_dir()
        ),
        None,
    )
    return root, perl_exe, feff_exe, ifeffit_dir


def _resolve_candidate_path(candidate: str | Path) -> Tuple[Optional[Path], Optional[Path], Optional[Path], Optional[Path]]:
    """Resolve a candidate Demeter path (tolerant of subdirs like `perl/bin` or `c/bin`)."""
    p = Path(os.path.expandvars(str(candidate))).expanduser()
    roots_to_try: List[Path] = []
    if p.is_file() and p.name.lower() in {"perl.exe", "perl", "feff6.exe", "feff6", "feff6l.exe", "feff6l"}:
        if p.parent.name.lower() == "bin" and p.parent.parent.name.lower() in {"c", "perl"}:
            roots_to_try.append(p.parent.parent.parent)
        if p.parent.name.lower() == "bin":
            roots_to_try.append(p.parent.parent)
        roots_to_try.append(p.parent)
    else:
        roots_to_try.append(p)
        if p.name.lower() in {"bin", "perl", "c"}:
            roots_to_try.append(p.parent)
            if p.parent.name.lower() in {"perl", "c"}:
                roots_to_try.append(p.parent.parent)

    seen = set()
    for root in roots_to_try:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        res = _inspect_root_dir(root)
        if res[0] is not None:
            return res
    return None, None, None, None


def _discover_from_path() -> Tuple[Optional[Path], Optional[Path], Optional[Path], Optional[Path]]:
    """Locate Demeter root by searching PATH for `feff6` / `feff6.exe` and walking parent directories."""
    for exe_name in ("feff6.exe", "feff6", "feff6l"):
        found = shutil.which(exe_name)
        if not found:
            continue
        feff_path = Path(found).resolve()
        candidate_roots: List[Path] = []
        if feff_path.parent.name.lower() == "bin" and feff_path.parent.parent.name.lower() == "c":
            candidate_roots.append(feff_path.parent.parent.parent)
        if feff_path.parent.name.lower() == "bin":
            candidate_roots.append(feff_path.parent.parent)
        candidate_roots.append(feff_path.parent)
        for root in candidate_roots:
            res = _inspect_root_dir(root)
            if res[0] is not None:
                return res
    return None, None, None, None


def _demeter_help_message(detail: Optional[str] = None) -> str:
    prefix = f"{detail} " if detail else ""
    return (
        f"{prefix}Demeter/FEFF6 installation not found. "
        "Configure `demeter_base` via:\n"
        "  1) Web GUI Settings (click '⚙ 环境配置 (Demeter)' in the top bar),\n"
        "  2) CLI: `python -m xas_autofit config --demeter-base <path>`,\n"
        "  3) `settings.json`: `{\"demeter_base\": \"C:\\\\Strawberry\\\\DemeterPerl\"}`, or\n"
        "  4) `DEMETER_BASE` environment variable."
    )


def _locate_demeter_with_source(
    override: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path], Optional[Path], Optional[Path], str]:
    """Locate Demeter installation and return `(base, perl_exe, feff6_exe, ifeffit_dir, source)`."""
    cleaned_override = _clean_path_str(override)
    if cleaned_override:
        base, perl_exe, feff6_exe, ifeffit_dir = _resolve_candidate_path(cleaned_override)
        return base, perl_exe, feff6_exe, ifeffit_dir, "override"

    saved_base = _clean_path_str(load_user_settings().get("demeter_base"))
    if saved_base:
        base, perl_exe, feff6_exe, ifeffit_dir = _resolve_candidate_path(saved_base)
        if base is not None:
            return base, perl_exe, feff6_exe, ifeffit_dir, "settings.json"

    env_base = _clean_path_str(os.environ.get("DEMETER_BASE"))
    if env_base:
        base, perl_exe, feff6_exe, ifeffit_dir = _resolve_candidate_path(env_base)
        if base is not None:
            return base, perl_exe, feff6_exe, ifeffit_dir, "DEMETER_BASE"

    base, perl_exe, feff6_exe, ifeffit_dir = _discover_from_path()
    if base is not None:
        return base, perl_exe, feff6_exe, ifeffit_dir, "PATH"

    for cand in DEFAULT_DEMETER_CANDIDATES:
        cleaned_cand = _clean_path_str(cand)
        if not cleaned_cand:
            continue
        base, perl_exe, feff6_exe, ifeffit_dir = _resolve_candidate_path(cleaned_cand)
        if base is not None:
            return base, perl_exe, feff6_exe, ifeffit_dir, "default_search"

    return None, None, None, None, "not_found"


def find_demeter_base(override: Optional[str] = None) -> Path:
    """Locate Demeter / DemeterPerl installation directory.

    Search order:
    1) explicit `override` argument
    2) `load_user_settings().get("demeter_base")` (`settings.json`)
    3) `os.environ.get("DEMETER_BASE")`
    4) `shutil.which("feff6")` / `shutil.which("feff6.exe")` -> walk parent dirs
    5) Common Windows/Unix locations (`DEFAULT_DEMETER_CANDIDATES`)
    """
    cleaned_override = _clean_path_str(override)
    base, _perl, _feff, _ifeffit, _source = _locate_demeter_with_source(cleaned_override)
    if base is not None:
        return base
    if cleaned_override:
        raise FileNotFoundError(
            _demeter_help_message(f"Invalid demeter_base override: '{cleaned_override}'.")
        )
    raise FileNotFoundError(_demeter_help_message())


def find_perl_executable(demeter_base: Optional[Path] = None) -> Path:
    """Resolve the Perl executable associated with `demeter_base` (Windows or Unix/conda)."""
    base = Path(demeter_base) if demeter_base is not None else find_demeter_base()
    resolved, perl_exe, _feff, _ifeffit = _resolve_candidate_path(base)
    if resolved is not None and perl_exe is not None:
        return perl_exe
    raise FileNotFoundError(_demeter_help_message(f"Perl executable not found under '{base}'."))


def find_feff6_executable(demeter_base: Optional[Path] = None) -> Path:
    """Resolve the FEFF6 executable associated with `demeter_base` (Windows or Unix/conda)."""
    base = Path(demeter_base) if demeter_base is not None else find_demeter_base()
    resolved, _perl, feff6_exe, _ifeffit = _resolve_candidate_path(base)
    if resolved is not None and feff6_exe is not None:
        return feff6_exe
    raise FileNotFoundError(_demeter_help_message(f"FEFF6 executable not found under '{base}'."))


def build_demeter_env(demeter_base: Optional[Path] = None) -> Dict[str, str]:
    """Build subprocess environment dict required by Demeter Perl / IFEFFIT / FEFF6."""
    base = Path(demeter_base) if demeter_base is not None else find_demeter_base()
    env = os.environ.copy()
    env["DEMETER_BASE"] = str(base)

    ifeffit_candidates = (
        base / "c" / "share" / "ifeffit",
        base / "share" / "ifeffit",
        base / "lib" / "ifeffit",
    )
    ifeffit_dir = next((d for d in ifeffit_candidates if d.is_dir()), None)
    if ifeffit_dir is not None:
        env["IFEFFIT_DIR"] = str(ifeffit_dir) + os.sep
        pgplot_font = ifeffit_dir / "grfont.dat"
        if pgplot_font.is_file():
            env["PGPLOT_FONT"] = str(pgplot_font)
    elif (base / "c").is_dir():
        env["IFEFFIT_DIR"] = str(base / "c" / "share" / "ifeffit") + os.sep

    fontconfig_file = base / "c" / "bin" / "gnuplot" / "etc" / "fonts" / "fonts.conf"
    if fontconfig_file.is_file():
        env["FONTCONFIG_FILE"] = str(fontconfig_file)

    prepend_candidates = [
        base / "c" / "bin",
        base / "perl" / "site" / "bin",
        base / "perl" / "bin",
        base / "c" / "bin" / "gnuplot" / "bin",
        base / "bin",
    ]
    prepend = [str(p) for p in prepend_candidates if p.is_dir()]
    if prepend:
        env["PATH"] = os.pathsep.join(prepend) + os.pathsep + env.get("PATH", "")
    return env


def _probe_demeter_version(perl_exe: Path, demeter_base: Path, timeout: int = 8) -> Optional[str]:
    """Quick-check `perl -MDemeter -e 'print $Demeter::VERSION'` with timeout."""
    cache_key = (str(perl_exe), str(demeter_base))
    if cache_key in _DEMETER_VERSION_CACHE:
        return _DEMETER_VERSION_CACHE[cache_key]

    version: Optional[str] = None
    try:
        env = build_demeter_env(demeter_base)
        proc = subprocess.run(
            [str(perl_exe), "-MDemeter", "-e", "print $Demeter::VERSION; exit 0"],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        # Note: Demeter's Larch.pm probe on Windows can leave a non-zero $? even when
        # Demeter loads cleanly and prints its version to stdout.
        stdout_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        for candidate_text in (reversed(stdout_lines) if stdout_lines else [proc.stderr or ""]):
            m = re.search(r"\b(\d+\.\d+(?:\.\d+)*)\b", candidate_text)
            if m:
                version = m.group(1)
                break
    except Exception:
        version = None

    _DEMETER_VERSION_CACHE[cache_key] = version
    return version


def check_demeter_environment(override: Optional[str] = None) -> Dict[str, Any]:
    """Verify Demeter / Perl / FEFF6 / IFEFFIT availability and return structured diagnostics."""
    saved_demeter_base = _clean_path_str(load_user_settings().get("demeter_base"))
    env_demeter_base = _clean_path_str(os.environ.get("DEMETER_BASE"))
    cleaned_override = _clean_path_str(override)

    base, perl_exe, feff6_exe, ifeffit_dir, source = _locate_demeter_with_source(cleaned_override)

    if base is not None and perl_exe is not None and feff6_exe is not None:
        demeter_version = _probe_demeter_version(perl_exe, base, timeout=8)
        ver_text = f"Demeter {demeter_version}" if demeter_version else "Demeter (Perl + FEFF6)"
        message = f"{ver_text} ready (source: {source}, path: {base})."
        return {
            "ok": True,
            "demeter_base": str(base),
            "source": source,
            "perl_exe": str(perl_exe),
            "feff6_exe": str(feff6_exe),
            "ifeffit_dir": str(ifeffit_dir) if ifeffit_dir is not None else None,
            "demeter_version": demeter_version,
            "message": message,
            "saved_demeter_base": saved_demeter_base,
            "env_demeter_base": env_demeter_base,
        }

    # Build informative failure diagnostics
    if cleaned_override:
        cand = Path(os.path.expandvars(cleaned_override)).expanduser()
        if not cand.exists():
            detail = f"Specified path does not exist: {cand}."
        else:
            missing: List[str] = []
            has_perl = any(
                p.is_file()
                for p in (
                    cand / "perl" / "bin" / "perl.exe",
                    cand / "perl" / "bin" / "perl",
                    cand / "bin" / "perl",
                )
            )
            has_feff = any(
                p.is_file()
                for p in (
                    cand / "c" / "bin" / "feff6.exe",
                    cand / "c" / "bin" / "feff6",
                    cand / "bin" / "feff6",
                    cand / "bin" / "feff6.exe",
                )
            )
            if not has_perl:
                missing.append("perl (perl/bin/perl.exe or bin/perl)")
            if not has_feff:
                missing.append("feff6 (c/bin/feff6.exe or bin/feff6)")
            detail = (
                f"Invalid Demeter directory '{cand}': missing {', '.join(missing)}."
                if missing
                else f"Invalid Demeter directory '{cand}'."
            )
        msg = _demeter_help_message(detail)
        return {
            "ok": False,
            "demeter_base": cleaned_override,
            "source": "override",
            "perl_exe": None,
            "feff6_exe": None,
            "ifeffit_dir": None,
            "demeter_version": None,
            "message": msg,
            "saved_demeter_base": saved_demeter_base,
            "env_demeter_base": env_demeter_base,
        }

    notes: List[str] = []
    if saved_demeter_base:
        notes.append(f"saved settings.json path '{saved_demeter_base}' is invalid")
    if env_demeter_base:
        notes.append(f"DEMETER_BASE='{env_demeter_base}' is invalid")
    detail = ("; ".join(notes) + ".") if notes else None
    return {
        "ok": False,
        "demeter_base": None,
        "source": "not_found",
        "perl_exe": None,
        "feff6_exe": None,
        "ifeffit_dir": None,
        "demeter_version": None,
        "message": _demeter_help_message(detail),
        "saved_demeter_base": saved_demeter_base,
        "env_demeter_base": env_demeter_base,
    }


def guess_element_and_edge(e0_ev: float, tolerance_ev: float = 40.0) -> Tuple[Optional[str], Optional[str], float]:
    """Identify the closest (element, edge, tab_energy) for a measured E0 in eV.

    Prefers K-edges and L3-edges over L2 edges when energies are very close
    (e.g., W L2 vs Pt L3 or Er L3 vs Ni K).
    """
    best = None
    best_score = 1e9
    for (el, edge), e_tab in XRAY_EDGES.items():
        diff = abs(e0_ev - e_tab)
        if diff <= tolerance_ev:
            # Small priority bias toward common K and L3 edges
            priority_penalty = 0.0 if edge == "K" else (1.5 if edge == "L3" else 5.0)
            score = diff + priority_penalty
            if score < best_score:
                best_score = score
                best = (el, edge, e_tab)
    if best is None:
        return None, None, 0.0
    return best


@dataclass
class PathSpec:
    """Specification for a single scattering path in an EXAFS fit."""
    label: str
    feff_file: Optional[str] = None          # Path to feffNNNN.dat (if precomputed)
    structure_source: Optional[str] = None   # Built-in name (e.g. 'Ni_fcc') or path to CIF/POSCAR/XYZ
    path_index: int = 1                      # 1-based index in FEFF path list (feff0001.dat)
    scatterer: Optional[str] = None          # Optional ligand/scatterer hint (e.g. 'N', 'O', 'Pt')
    approx_r: Optional[float] = None         # Optional approximate bond length in A (for synthetic pair model)
    # Parameter expressions or control modes
    cn_fixed: Optional[float] = None         # Fixed coordination number N (used in Foil calibration)
    cn_init: float = 4.0                     # Initial guess for N (when floating in Sample fit)
    cn_bounds: Tuple[float, float] = (0.2, 16.0)
    r_shift_init: float = 0.0                # Initial delta_R guess (A)
    r_shift_bounds: Tuple[float, float] = (-0.30, 0.30)
    sigma2_init: float = 0.005               # Initial Debye-Waller factor (A^2)
    sigma2_fixed: Optional[float] = None     # Optional fixed sigma^2 (A^2) to break CN-sigma^2 correlation on weak 2nd shells
    sigma2_bounds: Tuple[float, float] = (0.001, 0.030)
    share_e0: bool = True                    # Share single delta_E0 across paths (recommended)
    e0_group: str = "enot"                   # Name of delta_E0 variable
    share_sigma2_group: Optional[str] = None # Optional shared sigma^2 variable name
    share_delr_group: Optional[str] = None   # Optional shared delr expression (e.g. isotropic 'alpha*reff')


@dataclass
class FitConfig:
    """Complete configuration for an automated XAS/EXAFS fit."""
    data_file: str
    mode: str = "foil"                       # 'foil' (fix CN, fit S0^2), 'sample' (fix S0^2, fit CN), 'rmag'
    name: Optional[str] = None
    element: Optional[str] = None            # Auto-detected if None
    edge: Optional[str] = None               # Auto-detected if None
    # Input data column selection (None = auto-detect)
    column_mode: str = "auto"                # 'auto', 'transmission', 'fluorescence', 'column'
    signal_column: Optional[str] = None      # Column name or 1-based index (e.g. 'mu_trans' or '5')
    prj_group: Optional[str] = None          # Group name or index inside Athena .prj file
    # Preprocessing (Athena/AUTOBK)
    e0: Optional[float] = None               # Auto-detected if None
    rbkg: float = 1.0
    kmin: Optional[float] = None             # Auto-selected if None (default 3.0)
    kmax: Optional[float] = None             # Auto-selected from data quality if None
    dk: float = 1.0
    kwindow: str = "hanning"
    # Fitting window & weights
    rmin: Optional[float] = None             # Auto-detected around main FT peak if None
    rmax: Optional[float] = None             # Auto-detected around main FT peak if None
    dr: float = 0.0
    rwindow: str = "hanning"
    kweights: List[int] = field(default_factory=lambda: [1, 2, 3])
    fit_space: str = "r"                     # 'r', 'k', or 'q'
    # Amplitude & calibration
    s02_fixed: Optional[float] = None        # Fixed S0^2 for 'sample' mode (or from calibration_name)
    s02_init: float = 0.85                   # Initial S0^2 for 'foil' mode
    s02_bounds: Tuple[float, float] = (0.50, 1.25)
    e0_init: float = 0.0
    e0_bounds: Tuple[float, float] = (-15.0, 15.0)
    calibration_name: Optional[str] = None   # Look up saved Foil S0^2 by element/edge or custom key
    # Structure & paths
    structure: Optional[str] = None          # Built-in key (e.g. 'Ni_fcc', 'Pt_fcc') or CIF/POSCAR/XYZ path
    n_shells: int = 1                        # Auto-pick first N shells if paths is empty
    paths: List[PathSpec] = field(default_factory=list)
    # R-magnitude specific (used only when input is magnitude-only |chi(R)|)
    rmag_kweight: int = 3
    rmag_kmin: float = 3.0
    rmag_kmax: float = 12.0
    rmag_dk: float = 1.0
    # Outputs
    output_dir: str = "results"
    save_demeter_projects: bool = True
    global_presearch: bool = True            # Run fast Python multi-start pre-search before IFEFFIT refine
    auto_constrain: bool = True              # Automatically enforce Nyquist-Stern DOF guard & chemically grouped sigma^2 to prevent overfitting
    smart_fit: bool = True                   # Automatically detect divergence (drifting R, exploding sigma^2/CN) and run staged constrained recovery
    auto_save_calibration: bool = True       # Persist Foil S0^2 to calibrations.json automatically (set False in Web GUI until user clicks Save)
    max_dof_ratio: float = 0.75              # Target N_varys / N_idp ceiling for auto_constrain
    demeter_base: Optional[str] = None
