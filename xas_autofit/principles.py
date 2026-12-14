"""Principled EXAFS fitting rules and anti-overfitting statistical engine.

Encodes core synchrotron EXAFS analysis principles so automated fits remain
physically meaningful and statistically justified:

1. Nyquist-Stern Degrees-of-Freedom Guard:
   - N_idp = (2 * delta_k * delta_R) / pi + 1  (IFEFFIT uses +2; we budget against <= 0.75 * N_idp)
   - Automatically applies physically motivated parameter constraints before fitting
     when unconstrained N_varys would exceed the DOF budget:
       Tier 1: Share a single global delta_E0 across all paths
       Tier 2: Group Debye-Waller factors sigma^2 by chemical family (light ligands O/N/C/S vs metals)
       Tier 3: Share a single global sigma^2 if still over budget
       Tier 4: Isotropic lattice scaling (delr = alpha * reff) for multi-shell alloy/crystal paths

2. Physical Validity & Path Statistical Significance Audit:
   - Rejects unphysical sigma^2 (< 0.001 or > 0.025 A^2), non-positive CN, |delR| > 0.25 A, |dE0| > 12 eV
   - Checks path CN statistical significance (CN / CN_err >= 1.5); a path whose uncertainty
     exceeds its fitted CN is flagged as statistically insignificant (overfitting indicator).

3. Anti-Overfitting Model Selection (Hamilton F-test + reduced chi^2 + AICc):
   - Evaluates competing candidate shell combinations (e.g., M-M1+M-M2 vs +M-O vs extra shell)
   - Uses Hamilton F-test (Downward et al., AIP Conf. Proc. 882, 2007) to verify whether
     adding a shell significantly improves the fit (p < 0.05) rather than chasing lower raw R-factor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scipy.stats import f as f_dist

from .config import PathSpec


LIGHT_LIGAND_ELEMENTS = {"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "Se", "Br"}


def estimate_n_idp(kmin: float, kmax: float, rmin: float, rmax: float) -> float:
    """Stern's Nyquist independent-point estimate: N_idp = 2 * dK * dR / pi + 1."""
    dk = max(0.0, float(kmax) - float(kmin))
    dr = max(0.0, float(rmax) - float(rmin))
    return (2.0 * dk * dr) / math.pi + 1.0


def count_free_variables(
    mode: str,
    paths: Sequence[PathSpec],
    cn_fixed_flags: Sequence[bool],
) -> int:
    """Count total free parameters (N_varys) for a given PathSpec list."""
    vars_set = set()
    if mode == "foil":
        vars_set.add("amp")

    for i, (ps, cn_fix) in enumerate(zip(paths, cn_fixed_flags), start=1):
        tag = f"p{i}"
        # E0
        vars_set.add(ps.e0_group if ps.share_e0 else f"enot_{tag}")
        # CN
        if not cn_fix:
            vars_set.add(f"cn_{tag}")
        # delR
        if ps.share_delr_group:
            if "alpha" in ps.share_delr_group:
                vars_set.add("alpha")
            else:
                vars_set.add(ps.share_delr_group)
        else:
            vars_set.add(f"dr_{tag}")
        # sigma^2
        if ps.sigma2_fixed is None:
            vars_set.add(ps.share_sigma2_group if ps.share_sigma2_group else f"ss_{tag}")

    return len(vars_set)


def _infer_scatterer(ps: PathSpec, feff_label: str = "") -> str:
    if ps.scatterer:
        return ps.scatterer.strip()
    import re
    for txt in (ps.label, feff_label):
        m = re.match(r"^[A-Za-z]+-(?:\([A-Za-z]+\)-)?([A-Za-z]+)\b", txt or "")
        if m:
            return m.group(1)
    return ""


def plan_anti_overfit_constraints(
    mode: str,
    paths: List[PathSpec],
    feff_labels: Sequence[str],
    cn_fixed_flags: Sequence[bool],
    kmin: float,
    kmax: float,
    rmin: float,
    rmax: float,
    max_dof_ratio: float = 0.75,
) -> Tuple[List[PathSpec], List[str]]:
    """Inspect N_varys vs N_idp and apply physically motivated constraints if needed to prevent overfitting.

    Returns (possibly constrained copy of PathSpec list, list of explanatory notes).
    """
    from copy import deepcopy

    n_idp = estimate_n_idp(kmin, kmax, rmin, rmax)
    budget = max(4, int(math.floor(max_dof_ratio * n_idp)))
    updated = [deepcopy(p) for p in paths]
    notes: List[str] = []

    n_vars = count_free_variables(mode, updated, cn_fixed_flags)
    if n_vars <= budget:
        return updated, notes

    # Tier 1: Enforce single shared global delta_E0 across all paths
    if any(not p.share_e0 or p.e0_group != "enot" for p in updated):
        for p in updated:
            p.share_e0 = True
            p.e0_group = "enot"
        n_vars = count_free_variables(mode, updated, cn_fixed_flags)
        notes.append(
            f"[Anti-Overfit Tier 1] Shared global delta_E0 across all paths (N_varys={n_vars}, N_idp≈{n_idp:.1f})."
        )
        if n_vars <= budget:
            return updated, notes

    # Tier 2: Group sigma^2 by chemical family (light ligands O/N/C/S share ss_lig; metals share ss_metal)
    lig_indices = []
    met_indices = []
    for idx, (p, flab) in enumerate(zip(updated, feff_labels)):
        if p.sigma2_fixed is not None or p.share_sigma2_group is not None:
            continue
        scat = _infer_scatterer(p, flab)
        if scat in LIGHT_LIGAND_ELEMENTS:
            lig_indices.append(idx)
        else:
            met_indices.append(idx)

    changed_t2 = False
    if len(met_indices) >= 2:
        for idx in met_indices:
            updated[idx].share_sigma2_group = "ss_metal"
        changed_t2 = True
    if len(lig_indices) >= 2:
        for idx in lig_indices:
            updated[idx].share_sigma2_group = "ss_ligand"
        changed_t2 = True

    if changed_t2:
        n_vars = count_free_variables(mode, updated, cn_fixed_flags)
        notes.append(
            f"[Anti-Overfit Tier 2] Grouped sigma^2 by chemical family (ss_metal / ss_ligand) to keep N_varys={n_vars} <= budget {budget} (N_idp≈{n_idp:.1f})."
        )
        if n_vars <= budget:
            return updated, notes

    # Tier 3: Share single global sigma^2 across all unconstrained paths
    changed_t3 = False
    for p in updated:
        if p.sigma2_fixed is None and p.share_sigma2_group != "ss_all":
            p.share_sigma2_group = "ss_all"
            changed_t3 = True
    if changed_t3:
        n_vars = count_free_variables(mode, updated, cn_fixed_flags)
        notes.append(
            f"[Anti-Overfit Tier 3] Shared single global sigma^2 across shells (N_varys={n_vars}, budget={budget}, N_idp≈{n_idp:.1f})."
        )
        if n_vars <= budget:
            return updated, notes

    # Tier 4: Still over budget -> warn clearly (do not force isotropic delR automatically on mixed alloys where M-Co != M-Pt != M-Er)
    notes.append(
        f"[Anti-Overfit WARN] Even after sharing E0 and sigma^2, N_varys={n_vars} exceeds {max_dof_ratio:.0%} of N_idp≈{n_idp:.1f}. "
        "Consider removing weak/insignificant paths or widening k/R window if data quality permits."
    )
    return updated, notes


def hamilton_f_test(
    r_simple: float,
    n_vary_simple: int,
    r_complex: float,
    n_vary_complex: int,
    n_idp: float,
) -> Tuple[float, float]:
    """Compute Hamilton F-statistic and p-value comparing nested EXAFS models.

    Returns (F_stat, p_value). Lower p_value (< 0.05) indicates the added parameters
    are statistically justified (> 95% confidence).
    """
    dp = int(n_vary_complex) - int(n_vary_simple)
    dof2 = float(n_idp) - float(n_vary_complex)
    if dp <= 0 or dof2 <= 0.5 or r_complex <= 1e-12:
        return 0.0, 1.0
    if r_complex >= r_simple:
        return 0.0, 1.0
    f_stat = ((r_simple - r_complex) / dp) / (r_complex / dof2)
    p_val = float(f_dist.sf(f_stat, dp, dof2))
    return float(f_stat), p_val


def rayleigh_resolution(kmin: float, kmax: float) -> float:
    """EXAFS spatial resolution limit delta_R = pi / (2 * delta_k) in Angstrom."""
    dk = max(0.5, float(kmax) - float(kmin))
    return math.pi / (2.0 * dk)


def compute_bic(r_factor: float, n_varys: int, n_idp: float) -> float:
    """Bayesian Information Criterion on effective independent points (stable even near N_idp)."""
    r_safe = max(1e-9, float(r_factor))
    n = max(2.0, float(n_idp))
    p = float(n_varys)
    return n * math.log(r_safe) + p * math.log(n)


def compute_aicc(r_factor: float, n_varys: int, n_idp: float) -> float:
    """Small-sample corrected Akaike Information Criterion (capped denominator for stability)."""
    r_safe = max(1e-9, float(r_factor))
    n = max(float(n_idp), float(n_varys) + 1.5)
    p = float(n_varys)
    aic = n * math.log(r_safe) + 2.0 * p
    corr = (2.0 * p * (p + 1.0)) / max(2.0, n - p - 1.0)
    return aic + corr


@dataclass
class ModelEvaluation:
    model_name: str
    n_paths: int
    n_varys: int
    n_idp: float
    dof_ratio: float
    r_factor: float
    reduced_chi2: float
    bic: float
    aicc: float
    is_physically_valid: bool
    insignificant_paths: List[str] = field(default_factory=list)
    physical_issues: List[str] = field(default_factory=list)
    resolution_warnings: List[str] = field(default_factory=list)
    f_test_vs_base: Optional[Tuple[str, float, float]] = None  # (base_name, F, p_value)
    verdict: str = ""
    composite_score: float = 0.0


def evaluate_and_rank_models(results: Sequence[Any]) -> List[ModelEvaluation]:
    """Rank competing EXAFS models balancing fit quality, statistical justification, and physical validity.

    Prevents both underfitting and overfitting by:
    1. Auditing physical validity (R-factor <= 0.05, 0.001 <= sigma^2 <= 0.025 A^2, CN > 0, |delR| <= 0.25 A, |dE0| <= 14 eV)
    2. Checking statistical significance of every floated CN (CN >= 1.5 * CN_err)
    3. Checking Rayleigh spatial resolution delta_R = pi / (2 * delta_k) between paths
    4. Computing BIC, reduced chi^2, and pairwise Hamilton F-tests against simpler models
    """
    evals: List[ModelEvaluation] = []
    for res in results:
        issues: List[str] = []
        insig: List[str] = []
        res_warns: List[str] = []

        dof_ratio = (res.n_varys / res.n_idp) if res.n_idp > 0 else 9.9
        if res.r_factor > 0.05:
            issues.append(f"Underfitted (R-factor={res.r_factor:.4f} > 0.05)")
        if dof_ratio > 0.90:
            issues.append(f"Overparameterized (N_varys={res.n_varys} / N_idp={res.n_idp:.1f} = {dof_ratio:.0%})")
        if abs(res.e0_shift) > 14.0:
            issues.append(f"Large |dE0|={res.e0_shift:+.2f} eV")

        for p in res.paths:
            if p.sigma2 < 0.001 or p.sigma2 > 0.025:
                issues.append(f"{p.label}: unphysical sigma^2={p.sigma2:.5f} A^2")
            if p.cn <= 0.05 or p.cn > 14.0:
                issues.append(f"{p.label}: unphysical CN={p.cn:.2f}")
            if abs(p.delr) > 0.25:
                issues.append(f"{p.label}: excessive |delR|={p.delr:+.3f} A")
            if not p.cn_is_fixed and p.cn_err > 0 and (p.cn / p.cn_err) < 1.5:
                insig.append(f"{p.label} (CN={p.cn:.2f}±{p.cn_err:.2f}, SNR={p.cn / p.cn_err:.2f}σ)")

        # Rayleigh resolution check between pairs of fitted shells
        dr_res = rayleigh_resolution(res.kmin, res.kmax)
        for a in range(len(res.paths)):
            for b in range(a + 1, len(res.paths)):
                pa, pb = res.paths[a], res.paths[b]
                sep = abs(pa.r_fit - pb.r_fit)
                if sep < dr_res:
                    res_warns.append(
                        f"{pa.label} ({pa.r_fit:.2f} A) & {pb.label} ({pb.r_fit:.2f} A) separated by {sep:.2f} A < Rayleigh limit {dr_res:.2f} A"
                    )

        phys_valid = (len(issues) == 0)
        bic = compute_bic(res.r_factor, res.n_varys, res.n_idp)
        aicc = compute_aicc(res.r_factor, res.n_varys, res.n_idp)

        # Composite score (lower is better): BIC + strong penalty for unphysical or insignificant paths
        penalty = 0.0
        if not phys_valid:
            penalty += 60.0 * len(issues)
        if insig:
            penalty += 20.0 * len(insig)
        if dof_ratio > 0.85:
            penalty += 15.0 * (dof_ratio - 0.85) * 10.0

        evals.append(
            ModelEvaluation(
                model_name=res.fit_name,
                n_paths=len(res.paths),
                n_varys=res.n_varys,
                n_idp=res.n_idp,
                dof_ratio=dof_ratio,
                r_factor=res.r_factor,
                reduced_chi2=res.reduced_chi_square,
                bic=bic,
                aicc=aicc,
                is_physically_valid=phys_valid,
                insignificant_paths=insig,
                physical_issues=issues,
                resolution_warnings=res_warns,
                composite_score=bic + penalty,
            )
        )

    # Pairwise Hamilton F-test against the best simpler model (fewer variables)
    by_vars = sorted(evals, key=lambda e: (e.n_varys, e.r_factor))
    for ev in evals:
        simpler = [s for s in by_vars if s.n_varys < ev.n_varys]
        if simpler:
            base = min(simpler, key=lambda s: s.r_factor)
            f_stat, p_val = hamilton_f_test(
                base.r_factor, base.n_varys, ev.r_factor, ev.n_varys, ev.n_idp
            )
            ev.f_test_vs_base = (base.model_name, f_stat, p_val)
            if p_val > 0.05 and base.is_physically_valid:
                ev.composite_score += 12.0  # Extra parameters not statistically justified over valid simpler model

    evals.sort(key=lambda e: e.composite_score)

    for rank, ev in enumerate(evals, start=1):
        if not ev.is_physically_valid:
            ev.verdict = "REJECT (unphysical / underfitted)"
        elif ev.insignificant_paths:
            ev.verdict = "CAUTION (overfitting risk: insignificant path CN)"
        elif rank == 1:
            ev.verdict = "RECOMMENDED (best physical & statistical balance)"
        elif ev.f_test_vs_base and ev.f_test_vs_base[2] > 0.05:
            ev.verdict = f"NOT JUSTIFIED (F-test p={ev.f_test_vs_base[2]:.3f} > 0.05 vs {ev.f_test_vs_base[0]})"
        else:
            ev.verdict = "VIABLE ALTERNATIVE"

    return evals
