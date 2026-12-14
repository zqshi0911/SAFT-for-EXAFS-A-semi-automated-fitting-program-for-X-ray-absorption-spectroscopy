"""Crystal structure loader supporting:
1. On-demand online Crystallography Open Database (COD) retrieval (`cod:<id>` or `cod_search:<formula>;sg=<sg>`)
2. Surface slab cleaving & single-atom surface doping (`|surface=110|dope=Mn->Ir` via Pymatgen SlabGenerator)
3. External structure files (CIF, POSCAR, XYZ, PDB)
4. Built-in fallback metal crystal specs & synthetic pair models (`pair:M-L@R`)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from ase import Atoms as ASEAtoms
from ase.build import bulk
from ase.io import read as ase_read

from .config import ATOMIC_NUMBERS, EDGE_TO_FEFF_HOLE
from .crystal_db import resolve_cod_query


@dataclass(frozen=True)
class BuiltinCrystal:
    key: str
    element: str
    crystal_structure: str          # 'fcc', 'bcc', 'hcp', 'diamond'
    a: float
    c: Optional[float] = None
    first_shell_cn: float = 12.0
    first_shell_r: float = 2.50
    description: str = ""


# Built-in reference metal foils (room-temperature crystallographic lattice constants in Angstrom)
BUILTIN_FOILS: Dict[str, BuiltinCrystal] = {
    "Ni_fcc": BuiltinCrystal("Ni_fcc", "Ni", "fcc", 3.5240, None, 12.0, 2.4918, "FCC Ni metal (Fm-3m, a=3.524 A)"),
    "Pt_fcc": BuiltinCrystal("Pt_fcc", "Pt", "fcc", 3.9242, None, 12.0, 2.7748, "FCC Pt metal (Fm-3m, a=3.9242 A)"),
    "Cu_fcc": BuiltinCrystal("Cu_fcc", "Cu", "fcc", 3.6149, None, 12.0, 2.5561, "FCC Cu metal (Fm-3m, a=3.6149 A)"),
    "Pd_fcc": BuiltinCrystal("Pd_fcc", "Pd", "fcc", 3.8907, None, 12.0, 2.7511, "FCC Pd metal (Fm-3m, a=3.8907 A)"),
    "Au_fcc": BuiltinCrystal("Au_fcc", "Au", "fcc", 4.0782, None, 12.0, 2.8837, "FCC Au metal (Fm-3m, a=4.0782 A)"),
    "Ag_fcc": BuiltinCrystal("Ag_fcc", "Ag", "fcc", 4.0853, None, 12.0, 2.8887, "FCC Ag metal (Fm-3m, a=4.0853 A)"),
    "Rh_fcc": BuiltinCrystal("Rh_fcc", "Rh", "fcc", 3.8034, None, 12.0, 2.6894, "FCC Rh metal (Fm-3m, a=3.8034 A)"),
    "Ir_fcc": BuiltinCrystal("Ir_fcc", "Ir", "fcc", 3.8390, None, 12.0, 2.7146, "FCC Ir metal (Fm-3m, a=3.8390 A)"),
    "Al_fcc": BuiltinCrystal("Al_fcc", "Al", "fcc", 4.0495, None, 12.0, 2.8634, "FCC Al metal (Fm-3m, a=4.0495 A)"),
    "Pb_fcc": BuiltinCrystal("Pb_fcc", "Pb", "fcc", 4.9508, None, 12.0, 3.5007, "FCC Pb metal (Fm-3m, a=4.9508 A)"),
    "Fe_bcc": BuiltinCrystal("Fe_bcc", "Fe", "bcc", 2.8665, None, 8.0, 2.4825, "BCC alpha-Fe metal (Im-3m, a=2.8665 A)"),
    "Cr_bcc": BuiltinCrystal("Cr_bcc", "Cr", "bcc", 2.8846, None, 8.0, 2.4981, "BCC Cr metal (Im-3m, a=2.8846 A)"),
    "V_bcc":  BuiltinCrystal("V_bcc",  "V",  "bcc", 3.0240, None, 8.0, 2.6189, "BCC V metal (Im-3m, a=3.0240 A)"),
    "Mo_bcc": BuiltinCrystal("Mo_bcc", "Mo", "bcc", 3.1470, None, 8.0, 2.7254, "BCC Mo metal (Im-3m, a=3.1470 A)"),
    "W_bcc":  BuiltinCrystal("W_bcc",  "W",  "bcc", 3.1652, None, 8.0, 2.7411, "BCC W metal (Im-3m, a=3.1652 A)"),
    "Nb_bcc": BuiltinCrystal("Nb_bcc", "Nb", "bcc", 3.3004, None, 8.0, 2.8582, "BCC Nb metal (Im-3m, a=3.3004 A)"),
    "Ta_bcc": BuiltinCrystal("Ta_bcc", "Ta", "bcc", 3.3013, None, 8.0, 2.8590, "BCC Ta metal (Im-3m, a=3.3013 A)"),
    "Co_hcp": BuiltinCrystal("Co_hcp", "Co", "hcp", 2.5071, 4.0695, 12.0, 2.5020, "HCP Co metal (P63/mmc)"),
    "Ru_hcp": BuiltinCrystal("Ru_hcp", "Ru", "hcp", 2.7059, 4.2815, 12.0, 2.6770, "HCP Ru metal (P63/mmc)"),
    "Ti_hcp": BuiltinCrystal("Ti_hcp", "Ti", "hcp", 2.9508, 4.6855, 12.0, 2.9210, "HCP Ti metal (P63/mmc)"),
    "Zn_hcp": BuiltinCrystal("Zn_hcp", "Zn", "hcp", 2.6649, 4.9468, 6.0, 2.6649, "HCP Zn metal (P63/mmc)"),
    "Zr_hcp": BuiltinCrystal("Zr_hcp", "Zr", "hcp", 3.2320, 5.1470, 12.0, 3.2000, "HCP Zr metal (P63/mmc)"),
    "Si_dia": BuiltinCrystal("Si_dia", "Si", "diamond", 5.4310, None, 4.0, 2.3517, "Diamond Si (Fd-3m)"),
    "Ge_dia": BuiltinCrystal("Ge_dia", "Ge", "diamond", 5.6579, None, 4.0, 2.4500, "Diamond Ge (Fd-3m)"),
}

# Element -> default foil structure key
ELEMENT_DEFAULT_FOIL: Dict[str, str] = {c.element: k for k, c in BUILTIN_FOILS.items()}


def get_default_foil_key(element: str) -> Optional[str]:
    return ELEMENT_DEFAULT_FOIL.get(element)


def list_builtin_structures() -> List[Dict[str, object]]:
    return [
        {
            "key": c.key,
            "element": c.element,
            "crystal_structure": c.crystal_structure,
            "a": c.a,
            "c": c.c,
            "first_shell_cn": c.first_shell_cn,
            "first_shell_r": c.first_shell_r,
            "description": c.description,
        }
        for c in BUILTIN_FOILS.values()
    ]


def _parse_structure_modifiers(source: str) -> Tuple[str, Dict[str, str]]:
    """Split 'base_spec|surface=110|dope=Mn->Ir|site=0' into (base_spec, modifiers_dict)."""
    parts = [p.strip() for p in source.split("|") if p.strip()]
    base = parts[0]
    mods: Dict[str, str] = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            mods[k.strip().lower()] = v.strip()
    return base, mods


def _build_pymatgen_surface_and_dope_cluster(
    cif_path: Path,
    absorber: str,
    rmax: float,
    mods: Dict[str, str],
    base_title: str,
) -> Tuple[List[Tuple[float, float, float, str]], str]:
    """Load bulk structure via Pymatgen, optionally cleave (hkl) surface slab & dope a surface site with absorber."""
    from pymatgen.core import Structure
    from pymatgen.core.surface import SlabGenerator

    struct = Structure.from_file(str(cif_path))
    # Remove any partial occupancy by selecting dominant species at each site for FEFF6
    if not struct.is_ordered:
        ordered_species = []
        ordered_coords = []
        for site in struct:
            dom = max(site.species.items(), key=lambda kv: kv[1])[0]
            ordered_species.append(dom)
            ordered_coords.append(site.frac_coords)
        struct = Structure(struct.lattice, ordered_species, ordered_coords)

    title_parts = [base_title]
    work_struct = struct
    center_site_idx: Optional[int] = None

    # 1. Surface slab cleaving if requested (e.g. surface=110 or surface=1,1,0)
    if "surface" in mods:
        sval = mods["surface"]
        if "," in sval:
            miller = tuple(int(x.strip()) for x in sval.split(","))
        elif len(sval) == 3 and sval.isdigit():
            miller = (int(sval[0]), int(sval[1]), int(sval[2]))
        else:
            raise ValueError(f"Invalid Miller index '{sval}'. Use e.g. '110' or '1,1,0'.")

        slabgen = SlabGenerator(
            initial_structure=struct,
            miller_index=miller,
            min_slab_size=12.0,
            min_vacuum_size=12.0,
            center_slab=True,
            lll_reduce=True,
        )
        slabs = slabgen.get_slabs(ftol=0.1)
        if not slabs:
            raise RuntimeError(f"SlabGenerator produced no slabs for {cif_path.name} ({miller})")

        # Pick the most stoichiometric/O-terminated surface slab (highest number of surface metal+O atoms, balanced)
        term_idx = int(mods.get("term", "0"))
        slab = slabs[min(term_idx, len(slabs) - 1)]
        # Make lateral supercell large enough so cluster radius rmax does not self-image
        lat_a, lat_b = slab.lattice.a, slab.lattice.b
        na = max(1, int(np.ceil((2.0 * rmax + 2.0) / lat_a)))
        nb = max(1, int(np.ceil((2.0 * rmax + 2.0) / lat_b)))
        slab.make_supercell([na, nb, 1])
        work_struct = slab
        title_parts.append(f"({''.join(map(str, miller))}) surface")

    # 2. Single-atom doping substitution if requested (e.g. dope=Mn->Ir)
    if "dope" in mods:
        dope_spec = mods["dope"]
        if "->" in dope_spec:
            host_el, dopant_el = [s.strip() for s in dope_spec.split("->", 1)]
        else:
            host_el, dopant_el = dope_spec.strip(), absorber

        host_indices = [i for i, site in enumerate(work_struct) if site.specie.symbol == host_el]
        if not host_indices:
            raise ValueError(f"Host element '{host_el}' not found in structure for doping.")

        if "surface" in mods:
            # Choose a host metal site in the topmost surface layer (highest z-coordinate)
            # Optional `site_rank` selects which distinct top-layer coordination site (e.g. octahedral vs tetrahedral in spinels)
            z_vals = np.array([work_struct[i].coords[2] for i in host_indices])
            z_max = float(z_vals.max())
            top_candidates = [idx for idx, zv in zip(host_indices, z_vals) if zv >= z_max - 2.2]
            # Sort by descending z, and prefer higher O-coordination (octahedral site) unless site_rank overrides
            def site_priority(idx: int) -> Tuple[int, float]:
                neigh = work_struct.get_neighbors(work_struct[idx], 2.35)
                n_o = sum(1 for n in neigh if n.specie.symbol == "O")
                return (-n_o, -float(work_struct[idx].coords[2]))

            top_candidates.sort(key=site_priority)
            site_rank = int(mods.get("site_rank", "0"))
            target_idx = top_candidates[min(site_rank, len(top_candidates) - 1)]
        else:
            target_idx = host_indices[int(mods.get("site_rank", "0")) % len(host_indices)]

        work_struct = work_struct.copy()
        work_struct.replace(target_idx, dopant_el)
        center_site_idx = target_idx
        title_parts.append(f"single-atom {dopant_el}@{host_el}")
    else:
        # Locate absorber site
        abs_indices = [i for i, site in enumerate(work_struct) if site.specie.symbol == absorber]
        if not abs_indices:
            raise ValueError(f"Absorber '{absorber}' not found in {cif_path.name}.")
        center_site_idx = abs_indices[int(mods.get("site_rank", "0")) % len(abs_indices)]

    # Extract spherical cluster around center_site_idx within rmax
    center_site = work_struct[center_site_idx]
    center_coords = center_site.coords
    neighbors = work_struct.get_neighbors(center_site, rmax + 1e-4)

    cluster: List[Tuple[float, float, float, str]] = [(0.0, 0.0, 0.0, center_site.specie.symbol)]
    for nb in neighbors:
        rel = nb.coords - center_coords
        cluster.append((float(rel[0]), float(rel[1]), float(rel[2]), nb.specie.symbol))

    cluster.sort(key=lambda item: item[0] ** 2 + item[1] ** 2 + item[2] ** 2)
    return cluster, " | ".join(title_parts)


def build_cluster_from_source(
    source: str,
    absorber: str,
    rmax: float = 6.0,
    absorber_site_index: Optional[int] = None,
) -> Tuple[List[Tuple[float, float, float, str]], str]:
    """Build a spherical atomic cluster centered at (0, 0, 0) for FEFF6.

    Supports:
    - Live Crystallography Open Database queries:
        'cod:9008463'
        'cod_search:Fe2 O3;sg=R -3 c'
        'cod_search:O2 Ti;sg=P 42/m n m|surface=110|dope=Ti->Fe'
        'cod_search:Ce O2;sg=F m -3 m|surface=111|dope=Ce->Cu'
    - Synthetic pair model syntax: 'pair:Ni-N@1.90' or 'pair:Pt-O@2.02'
    - Built-in foil keys (e.g., 'Ni_fcc', 'Pt_fcc', or bare element symbol 'Ni', 'Pt')
    - External structure files (.cif, .vasp, POSCAR, CONTCAR, .xyz, .pdb), also supporting `|surface=...|dope=...`

    Returns: ([(x, y, z, symbol), ...], title_str) with absorber at index 0 at (0, 0, 0).
    """
    base_src, mods = _parse_structure_modifiers(source)

    # 1. Synthetic pair model
    if base_src.lower().startswith("pair:"):
        return _build_synthetic_pair_cluster(base_src, absorber)

    # 2. On-demand COD database fetch (no pre-stored CIFs!)
    if base_src.lower().startswith(("cod:", "cod_search:")):
        cif_path, meta = resolve_cod_query(base_src)
        return _build_pymatgen_surface_and_dope_cluster(
            cif_path=cif_path,
            absorber=absorber,
            rmax=rmax,
            mods=mods,
            base_title=meta.get("source", base_src),
        )

    # 3. Built-in crystal key or element name
    if base_src in BUILTIN_FOILS:
        spec = BUILTIN_FOILS[base_src]
        atoms = bulk(spec.element, spec.crystal_structure, a=spec.a, c=spec.c, cubic=False)
        title = spec.description
        return _extract_spherical_cluster(atoms, absorber, rmax, absorber_site_index), title

    if base_src in ELEMENT_DEFAULT_FOIL:
        spec = BUILTIN_FOILS[ELEMENT_DEFAULT_FOIL[base_src]]
        atoms = bulk(spec.element, spec.crystal_structure, a=spec.a, c=spec.c, cubic=False)
        title = spec.description
        return _extract_spherical_cluster(atoms, absorber, rmax, absorber_site_index), title

    # 4. External structure file (CIF, POSCAR, XYZ, etc.)
    p = Path(base_src)
    if not p.exists():
        raise FileNotFoundError(
            f"Structure '{source}' not found (neither a COD query, built-in crystal, nor an existing CIF/POSCAR/XYZ file)."
        )
    if mods or p.suffix.lower() == ".cif":
        return _build_pymatgen_surface_and_dope_cluster(
            cif_path=p,
            absorber=absorber,
            rmax=rmax,
            mods=mods,
            base_title=f"Structure from {p.name}",
        )
    atoms = ase_read(str(p))
    title = f"Structure from {p.name}"
    return _extract_spherical_cluster(atoms, absorber, rmax, absorber_site_index), title


def _build_synthetic_pair_cluster(spec_str: str, absorber: str) -> Tuple[List[Tuple[float, float, float, str]], str]:
    """Create a symmetric 6-coordinate octahedral cluster for clean single-scattering FEFF6 amplitude/phase.

    Syntax: 'pair:Ni-N@1.95' or 'pair:Pt-O@2.00' or 'pair:N@1.95'
    """
    body = spec_str.split(":", 1)[1].strip()
    if "@" in body:
        pair_part, r_str = body.split("@", 1)
        r_bond = float(r_str)
    else:
        pair_part = body
        r_bond = 2.00
    if "-" in pair_part:
        abs_el, scat_el = [s.strip() for s in pair_part.split("-", 1)]
        absorber = abs_el or absorber
    else:
        scat_el = pair_part.strip()

    # Place absorber at origin + 6 octahedral scatterers (well-separated at r_bond)
    # Note: degeneracy is 6 in FEFF, and during Sample fitting we normalize by degeneracy (N_eff = CN / degen)
    # so the fitted CN is always the true physical coordination number!
    coords = [
        (0.0, 0.0, 0.0, absorber),
        (r_bond, 0.0, 0.0, scat_el),
        (-r_bond, 0.0, 0.0, scat_el),
        (0.0, r_bond, 0.0, scat_el),
        (0.0, -r_bond, 0.0, scat_el),
        (0.0, 0.0, r_bond, scat_el),
        (0.0, 0.0, -r_bond, scat_el),
    ]
    return coords, f"Synthetic octahedral {absorber}-{scat_el} model (R={r_bond:.3f} A)"


def _extract_spherical_cluster(
    atoms: ASEAtoms,
    absorber: str,
    rmax: float,
    absorber_site_index: Optional[int] = None,
) -> List[Tuple[float, float, float, str]]:
    """Extract all atoms within rmax of an absorber atom (handling periodic supercells or non-periodic XYZ)."""
    symbols = atoms.get_chemical_symbols()
    if absorber_site_index is not None:
        center_idx = absorber_site_index
    else:
        matches = [i for i, s in enumerate(symbols) if s == absorber]
        if not matches:
            raise ValueError(f"Absorber element '{absorber}' not found in structure (contains: {sorted(set(symbols))}).")
        center_idx = matches[0]

    positions = atoms.get_positions()
    center_pos = positions[center_idx].copy()

    has_pbc = any(atoms.pbc) and np.linalg.det(atoms.cell.array) > 1e-3
    cluster: List[Tuple[float, float, float, str]] = []

    if has_pbc:
        cell = atoms.cell.array
        # Determine required supercell repeats along each lattice vector
        inv_cell = np.linalg.inv(cell)
        # Height of unit cell perpendicular to each face
        heights = 1.0 / np.linalg.norm(inv_cell, axis=0)
        reps = [int(np.ceil(rmax / h)) + 1 for h in heights]

        shifts = np.mgrid[
            -reps[0]:reps[0] + 1,
            -reps[1]:reps[1] + 1,
            -reps[2]:reps[2] + 1,
        ].reshape(3, -1).T
        cart_shifts = shifts @ cell

        for i, (pos, sym) in enumerate(zip(positions, symbols)):
            rel = pos - center_pos
            all_pos = rel[None, :] + cart_shifts
            dists = np.linalg.norm(all_pos, axis=1)
            mask = dists <= rmax + 1e-4
            for pt, d in zip(all_pos[mask], dists[mask]):
                cluster.append((float(pt[0]), float(pt[1]), float(pt[2]), sym))
    else:
        for pos, sym in zip(positions, symbols):
            rel = pos - center_pos
            if float(np.linalg.norm(rel)) <= rmax + 1e-4:
                cluster.append((float(rel[0]), float(rel[1]), float(rel[2]), sym))

    # Sort by distance from origin so absorber is strictly first
    cluster.sort(key=lambda item: item[0] ** 2 + item[1] ** 2 + item[2] ** 2)
    return cluster


def write_feff6_inp(
    output_path: str | Path,
    cluster: List[Tuple[float, float, float, str]],
    absorber: str,
    edge: str = "K",
    rmax: float = 5.5,
    title: str = "Generated by xas_autofit",
    s02: float = 1.0,
) -> Path:
    """Write a valid FEFF6 input file (`feff.inp`) from an atomic cluster."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    hole = EDGE_TO_FEFF_HOLE.get(edge.upper(), 1)
    if absorber not in ATOMIC_NUMBERS:
        raise ValueError(f"Unknown absorber element: {absorber}")

    # Assign potential indices: 0 = absorber core, 1..N = unique species in cluster
    unique_species: List[str] = []
    for x, y, z, sym in cluster[1:]:
        if sym not in unique_species:
            unique_species.append(sym)
    if not unique_species:
        unique_species.append(absorber)

    ipot_map = {sym: idx + 1 for idx, sym in enumerate(unique_species)}

    lines = [
        f" TITLE {title}",
        "",
        f" HOLE      {hole}   {s02:.4f}",
        "",
        " *         mphase,mpath,mfeff,mchi",
        " CONTROL   1      1     1     1",
        " PRINT     1      0     0     0",
        "",
        f" RMAX      {rmax:.3f}",
        " CRITERIA  4.0    2.5",
        " NLEG      4",
        "",
        " POTENTIALS",
        " *   ipot   Z   tag",
        f"    0    {ATOMIC_NUMBERS[absorber]:3d}   {absorber}",
    ]
    for sym, ipot in ipot_map.items():
        lines.append(f"    {ipot}    {ATOMIC_NUMBERS[sym]:3d}   {sym}")

    lines.append("")
    lines.append(" ATOMS")
    lines.append(" *   x          y          z      ipot  tag           distance")
    for idx, (x, y, z, sym) in enumerate(cluster):
        r = float(np.sqrt(x * x + y * y + z * z))
        ipot = 0 if idx == 0 else ipot_map[sym]
        lines.append(f"  {x:10.5f} {y:10.5f} {z:10.5f}  {ipot:3d}   {sym:<6s}      {r:8.5f}")
    lines.append(" END")
    lines.append("")

    out.write_text("\n".join(lines), encoding="ascii")
    return out
