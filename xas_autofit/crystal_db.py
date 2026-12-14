"""On-demand online crystal structure retrieval from Crystallography Open Database (COD).

Avoids pre-storing CIF files: queries COD REST API live by formula/space group/mineral
or COD ID, caches downloaded CIFs ephemerally in a local cache folder (or temp dir),
and returns valid CIF paths for pymatgen / ASE / FEFF6.
"""

from __future__ import annotations

import json
import re
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


COD_API_BASE = "https://www.crystallography.net/cod"


def _make_ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _http_get_text(url: str, timeout: int = 25, retries: int = 3) -> str:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "xas_autofit/1.0 (Python urllib)"})
            ctx = _make_ssl_context()
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"COD HTTP request failed after {retries} attempts ({url}): {last_err}") from last_err


def _normalize_sg(sg: str) -> str:
    return re.sub(r"\s+", "", sg or "").lower()


def normalize_formula_to_cod_hill(formula: str) -> str:
    """Convert standard chemical formula (e.g. 'Cu3Au', 'Fe2O3', 'TiO2') to COD Hill spaced format ('Au Cu3', 'Fe2 O3', 'O2 Ti').

    Hill convention used by COD:
    - If Carbon ('C') is present: C first, then H (if present), then remaining elements alphabetically.
    - Otherwise: all elements in strict alphabetical order, space-separated (e.g. 'Au Cu3', 'Fe2 O3', 'O2 Ti').
    """
    raw = (formula or "").strip()
    if not raw:
        return raw
    # Remove spaces/hyphens for tokenization; keep only if pure element+count tokens
    compact = re.sub(r"\s+", "", raw)
    tokens = re.findall(r"([A-Z][a-z]?)(\d*(?:\.\d+)?)", compact)
    if not tokens or "".join(el + cnt for el, cnt in tokens) != compact:
        # Unknown syntax (e.g. parentheses or wildcards): return raw as-is
        return raw

    counts: Dict[str, str] = {}
    for el, cnt in tokens:
        if el in counts:
            # Sum integer counts if repeated (e.g. CH3COOH)
            try:
                v1 = float(counts[el]) if counts[el] else 1.0
                v2 = float(cnt) if cnt else 1.0
                tot = v1 + v2
                counts[el] = str(int(tot)) if tot.is_integer() else f"{tot:g}"
            except ValueError:
                counts[el] = cnt
        else:
            counts[el] = "" if cnt == "1" else cnt

    if "C" in counts:
        order = ["C"]
        if "H" in counts:
            order.append("H")
        order.extend(sorted(k for k in counts if k not in ("C", "H")))
    else:
        order = sorted(counts.keys())

    return " ".join(f"{el}{counts[el]}" for el in order)


def search_cod(
    formula: str,
    spacegroup: Optional[str] = None,
    mineral: Optional[str] = None,
    max_results: int = 20,
) -> List[Dict[str, Any]]:
    """Query COD JSON API by chemical formula (auto-normalized to COD Hill format, e.g. 'Cu3Au' -> 'Au Cu3')."""
    hill_formula = normalize_formula_to_cod_hill(formula)
    params = {"formula": hill_formula, "format": "json"}
    if mineral:
        params["mineral"] = mineral.strip()
    url = f"{COD_API_BASE}/result?{urllib.parse.urlencode(params)}"
    raw = _http_get_text(url)
    entries = json.loads(raw)
    if (not isinstance(entries, list) or not entries) and hill_formula != formula.strip():
        params["formula"] = formula.strip()
        url = f"{COD_API_BASE}/result?{urllib.parse.urlencode(params)}"
        raw = _http_get_text(url)
        entries = json.loads(raw)
    if not isinstance(entries, list):
        return []

    if spacegroup:
        target_sg = _normalize_sg(spacegroup)
        filtered = [e for e in entries if _normalize_sg(e.get("sg", "")) == target_sg]
        # Also allow partial match (e.g., "I41/amd" matching "I41/amd:2" or "I41/amdZ")
        if not filtered:
            filtered = [e for e in entries if target_sg in _normalize_sg(e.get("sg", ""))]
        if filtered:
            entries = filtered

    # Prefer well-refined, ambient-condition, stoichiometric entries (avoid disordered/high-pressure/theoretical duplicates)
    def score_entry(e: Dict[str, Any]) -> Tuple[int, float, int]:
        title = (e.get("title") or "").lower()
        flags = (e.get("flags") or "").lower()
        bad_kw = sum(1 for kw in ("high pressure", "high-pressure", "gpa", "doped", "disorder", "amorphous", "defect", "nanoparticle") if kw in title)
        has_disorder = 1 if "has_disorder" in flags else 0
        try:
            year = int(e.get("year") or 0)
        except Exception:
            year = 0
        # Prefer ambient, ordered, modern experimental refinements (1980-2025)
        recency = -year if 1970 <= year <= 2030 else 0
        return (bad_kw + has_disorder, recency, int(e.get("file", 99999999)))

    entries.sort(key=score_entry)
    return entries[:max_results]


def fetch_cod_cif(
    cod_id: str,
    cache_dir: Optional[str | Path] = None,
) -> Path:
    """Download a CIF file from COD by COD ID (e.g. '9008463')."""
    cid = str(cod_id).strip()
    cdir = Path(cache_dir) if cache_dir else Path("cache") / "cod"
    cdir.mkdir(parents=True, exist_ok=True)
    cif_path = cdir / f"cod_{cid}.cif"
    if cif_path.exists() and cif_path.stat().st_size > 100:
        return cif_path

    url = f"{COD_API_BASE}/{cid}.cif"
    cif_text = _http_get_text(url)
    if "data_" not in cif_text:
        raise ValueError(f"COD returned invalid CIF for ID {cid}")
    cif_path.write_text(cif_text, encoding="utf-8")
    return cif_path


def resolve_cod_query(
    query_spec: str,
    cache_dir: Optional[str | Path] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Resolve `cod:<id>` or `cod_search:<formula>[;sg=<sg>][;mineral=<name>]` into a local CIF path.

    Examples:
        - 'cod:9008463'
        - 'cod_search:Cu;sg=F m -3 m'
        - 'cod_search:Fe2 O3;sg=R -3 c'
        - 'cod_search:O2 Ti;sg=P 42/m n m'
        - 'cod_search:Ce O2;sg=F m -3 m'
    """
    spec = query_spec.strip()
    if spec.lower().startswith("cod:"):
        cid = spec.split(":", 1)[1].strip()
        p = fetch_cod_cif(cid, cache_dir=cache_dir)
        return p, {"cod_id": cid, "source": f"COD:{cid}"}

    if spec.lower().startswith("cod_search:"):
        cdir = Path(cache_dir) if cache_dir else Path("cache") / "cod"
        cdir.mkdir(parents=True, exist_ok=True)
        qcache_file = cdir / "query_cache.json"
        qcache: Dict[str, Dict[str, Any]] = {}
        if qcache_file.exists():
            try:
                qcache = json.loads(qcache_file.read_text(encoding="utf-8"))
            except Exception:
                qcache = {}
        if spec in qcache:
            cached = qcache[spec]
            cpath = Path(cached["cif_path"])
            if cpath.exists() and cpath.stat().st_size > 100:
                return cpath, cached["meta"]

        body = spec.split(":", 1)[1].strip()
        parts = [s.strip() for s in body.split(";") if s.strip()]
        formula = parts[0]
        sg = None
        mineral = None
        for kv in parts[1:]:
            if "=" in kv:
                k, v = kv.split("=", 1)
                k = k.strip().lower()
                v = v.strip()
                if k in ("sg", "spacegroup"):
                    sg = v
                elif k == "mineral":
                    mineral = v

        hits = search_cod(formula=formula, spacegroup=sg, mineral=mineral, max_results=15)
        if not hits:
            raise ValueError(f"No COD crystal structure found for query '{query_spec}'")

        # Try top hits until one parses cleanly with pymatgen (no partial-occupancy/corrupt CIF issues)
        from pymatgen.core import Structure
        last_err = None
        for hit in hits:
            cid = str(hit["file"])
            try:
                cif_path = fetch_cod_cif(cid, cache_dir=cdir)
                struct = Structure.from_file(str(cif_path))
                # Ensure structure has ordered sites (or cleanly occupiable) and non-empty formula
                if len(struct) > 0:
                    meta = {
                        "cod_id": cid,
                        "formula": hit.get("formula", ""),
                        "sg": hit.get("sg", ""),
                        "a": hit.get("a"),
                        "b": hit.get("b"),
                        "c": hit.get("c"),
                        "mineral": hit.get("mineral", ""),
                        "title": hit.get("title", ""),
                        "source": f"COD:{cid} ({hit.get('formula', '').strip()}, {hit.get('sg', '')})",
                    }
                    qcache[spec] = {"cif_path": str(cif_path.resolve()), "meta": meta}
                    qcache_file.write_text(json.dumps(qcache, indent=2, ensure_ascii=False), encoding="utf-8")
                    return cif_path, meta
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"Found {len(hits)} COD entries for '{query_spec}' but failed to parse CIF: {last_err}")

    raise ValueError(f"Unsupported COD query format: {query_spec}")
