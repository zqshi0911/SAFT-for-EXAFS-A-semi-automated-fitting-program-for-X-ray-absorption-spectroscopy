"""End-to-end self-contained automated test suite for xas_autofit.

Synthesizes realistic FEFF6-based Cu K-edge mu(E) and |chi(R)| fixtures in a
temporary directory so the full test suite passes cleanly on any machine without
requiring external experimental datasets.
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xas_autofit.autofit import AutoEXAFSFitter
from xas_autofit.cli import _parse_path_arg
from xas_autofit.config import (
    ETOK,
    FitConfig,
    PathSpec,
    check_demeter_environment,
    load_user_settings,
    save_user_settings,
)
from xas_autofit.crystal_db import normalize_formula_to_cod_hill
from xas_autofit.demeter_bridge import DemeterBridge
from xas_autofit.feff_engine import (
    eval_feff_path_chi,
    preview_feff_paths,
    run_feff6_for_structure,
    xftf_ifeffit,
)
from xas_autofit.parser import inspect_xas_file
from xas_autofit.principles import hamilton_f_test, plan_anti_overfit_constraints, rayleigh_resolution
from xas_autofit.structures import build_cluster_from_source, write_feff6_inp
from xas_autofit.web.server import create_server


def make_synthetic_cu_xmu(tmp_dir: Path) -> Path:
    """Generate a physically realistic synthetic Cu K-edge mu(E) file using FEFF6 Cu_fcc."""
    feff_dir = tmp_dir / "_synth_feff"
    _, fpaths = run_feff6_for_structure("Cu_fcc", absorber="Cu", edge="K", work_dir=feff_dir, rmax=4.2)
    p1 = fpaths[0]

    e0 = 8978.9
    e_pre = np.linspace(e0 - 150.0, e0 - 15.0, 55)
    e_edge = np.linspace(e0 - 14.0, e0 + 35.0, 100)
    k_post = np.linspace(3.0, 14.2, 225)
    e_post = e0 + (k_post ** 2) / ETOK
    energy = np.unique(np.concatenate([e_pre, e_edge, e_post]))

    # Smooth edge jump + FEFF6 EXAFS oscillation (S0^2 = 0.85, CN = 12, delr = 0.0, sigma^2 = 0.006)
    step_fn = 0.5 + np.arctan((energy - e0) / 2.2) / np.pi
    mu0 = 0.25 + 1.05 * step_fn * np.exp(-0.00025 * np.maximum(0.0, energy - e0))

    k_all = np.sqrt(np.maximum(0.0, ETOK * (energy - e0)))
    chi = eval_feff_path_chi(
        p1,
        k_grid=k_all,
        amp_factor=12.0 * 0.85,
        e0_shift=0.0,
        delr=0.0,
        sigma2=0.006,
    )
    # Taper EXAFS smoothly above E0
    taper = np.clip((k_all - 1.5) / 1.5, 0.0, 1.0)
    mu = mu0 + 1.05 * step_fn * taper * chi

    out_file = tmp_dir / "synthetic_cu_foil.dat"
    lines = [
        "# Synthetic Cu K-edge XAS test scan",
        "# Energy  mu_trans",
    ]
    for ev, mv in zip(energy, mu):
        lines.append(f"{ev:12.4f}  {mv:12.6f}")
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_file


def make_synthetic_rmag(tmp_dir: Path) -> Path:
    """Generate a synthetic Athena-style |chi(R)| magnitude table for Cu K-edge."""
    feff_dir = tmp_dir / "_synth_feff_rmag"
    _, fpaths = run_feff6_for_structure("Cu_fcc", absorber="Cu", edge="K", work_dir=feff_dir, rmax=4.2)
    k = np.arange(0.0, 16.0, 0.05)
    chi = eval_feff_path_chi(fpaths[0], k, amp_factor=12.0 * 0.85, e0_shift=0.0, delr=0.0, sigma2=0.006)
    r_grid, chir = xftf_ifeffit(k, chi, kmin=3.0, kmax=12.0, dk=1.0, kweight=3)
    mask = r_grid <= 6.0

    out_file = tmp_dir / "synthetic_cu_rmag.dat"
    lines = [
        "# Demeter.output_filetype: magnitude of chi(R)",
        "# Element.symbol: Cu",
        "# Element.edge: K",
        "# r  Cu_foil_rmag",
    ]
    for rv, mv in zip(r_grid[mask], np.abs(chir[mask])):
        lines.append(f"{rv:10.6f}  {mv:12.6f}")
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_file


def test_parsers(cu_xmu: Path, cu_rmag: Path) -> None:
    cu = inspect_xas_file(cu_xmu)
    assert cu.data_kind == "xmu"
    assert cu.element == "Cu" and cu.edge == "K"
    assert 8975.0 < cu.e0_est < 8983.0
    assert cu.kmax_est > 13.5

    rm = inspect_xas_file(cu_rmag)
    assert rm.data_kind == "chi_r_mag"
    assert rm.element == "Cu" and rm.edge == "K"
    assert "Cu_foil_rmag" in rm.columns
    print("[PASS] test_parsers")


def test_structure_and_pair_generator(tmp_dir: Path) -> None:
    cl1, _ = build_cluster_from_source("Cu_fcc", "Cu", rmax=5.0)
    assert len(cl1) > 20 and cl1[0][3] == "Cu"
    cl2, _ = build_cluster_from_source("pair:Fe-N@1.95", "Fe")
    assert len(cl2) == 7 and cl2[0][3] == "Fe" and cl2[1][3] == "N"
    inp = write_feff6_inp(tmp_dir / "pair_feff.inp", cl2, absorber="Fe", edge="K")
    assert inp.exists() and "POTENTIALS" in inp.read_text()
    print("[PASS] test_structure_and_pair_generator")


def test_athena_prj_roundtrip(tmp_dir: Path, cu_xmu: Path) -> None:
    """Verify full fit -> Athena .prj export -> inspect & re-fit roundtrip."""
    fitter = AutoEXAFSFitter(calibration_file=tmp_dir / "cal.json")
    first = fitter.run(FitConfig(
        data_file=str(cu_xmu),
        mode="foil",
        name="Cu_Foil_Init",
        element="Cu",
        edge="K",
        structure="Cu_fcc",
        output_dir=str(tmp_dir / "init_out"),
        save_demeter_projects=True,
    ))
    prj_file = Path(first.output_files["athena_prj"])
    assert prj_file.exists()

    info = fitter.inspect(prj_file)
    assert info.data_kind == "athena_prj"
    assert len(info.prj_groups) >= 1

    res = fitter.run(FitConfig(
        data_file=str(prj_file),
        mode="foil",
        name="Cu_PRJ_RoundTrip",
        element="Cu",
        edge="K",
        structure="Cu_fcc",
        prj_group=info.prj_groups[0],
        output_dir=str(tmp_dir / "prj_out"),
        save_demeter_projects=False,
    ))
    assert res.r_factor < 0.02
    assert 0.75 <= res.s02 <= 0.95
    assert 2.53 <= res.paths[0].r_fit <= 2.58
    print(f"[PASS] test_athena_prj_roundtrip (R-factor={res.r_factor:.5f}, S02={res.s02:.4f})")


def test_web_api_endpoints(tmp_dir: Path, cu_xmu: Path, cu_rmag: Path) -> None:
    ws_dir = tmp_dir / "web_ws"
    ws_dir.mkdir(parents=True, exist_ok=True)
    ws_xmu = ws_dir / "cu_foil.dat"
    ws_rmag = ws_dir / "cu_rmag.dat"
    shutil.copy2(cu_xmu, ws_xmu)
    shutil.copy2(cu_rmag, ws_rmag)

    server = create_server(host="127.0.0.1", port=0, workspace_root=ws_dir, calibration_file="calibrations.json")
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1. GET /
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "XAS AutoFit" in html
            assert "previewKCanvas" in html and "previewRCanvas" in html
            assert "autoWindowReasonBox" in html
            assert "settingsModal" in html and "demeterEnvBtn" in html

        # 2. GET /api/meta
        with urllib.request.urlopen(f"{base}/api/meta") as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            assert len(meta["structures"]) >= 20
            assert any("cu_foil.dat" in f["label"] for f in meta["files"])
            assert "env" in meta and isinstance(meta["env"], dict)
            assert meta["env"]["ok"] is True
            assert meta["env"]["perl_exe"] and meta["env"]["feff6_exe"]

        # 2b. GET /api/settings & POST /api/settings (non-destructive validation)
        with urllib.request.urlopen(f"{base}/api/settings") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["ok"] is True
            assert st["env"]["ok"] is True
            assert isinstance(st["settings"], dict)

        invalid_demeter = str(tmp_dir / "nonexistent_demeter_dir")
        for save_flag in (False, True):
            req_st = urllib.request.Request(
                f"{base}/api/settings",
                data=json.dumps({"demeter_base": invalid_demeter, "save": save_flag}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_st) as resp:
                st_res = json.loads(resp.read().decode("utf-8"))
                assert st_res["ok"] is True
                assert st_res["saved"] is False
                assert st_res["env"]["ok"] is False

        with urllib.request.urlopen(f"{base}/api/settings") as resp:
            st_after = json.loads(resp.read().decode("utf-8"))
            assert st_after["env"]["ok"] is True

        # 2c. POST /api/data/preview (raw xmu & chi_r_mag)
        req_prev_xmu = urllib.request.Request(
            f"{base}/api/data/preview",
            data=json.dumps({
                "file_path": str(ws_xmu),
                "kweight": 2,
                "rbkg": 1.0,
                "target_reffs": [2.56],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_prev_xmu) as resp:
            dp_xmu = json.loads(resp.read().decode("utf-8"))
            assert dp_xmu["ok"] is True
            assert dp_xmu["data_kind"] == "xmu"
            assert dp_xmu["element"] == "Cu" and dp_xmu["edge"] == "K"
            assert dp_xmu["recommended"]["k_reason"] and dp_xmu["recommended"]["r_reason"]
            assert dp_xmu["recommended"]["n_idp"] > 5.0
            assert len(dp_xmu["curves"]["k"]) > 50 and len(dp_xmu["curves"]["chir_mag"]) > 50
            assert len(dp_xmu["curves"]["chir_re"]) == len(dp_xmu["curves"]["r"])
            assert len(dp_xmu["ft_peaks"]) >= 1

        req_prev_rmag = urllib.request.Request(
            f"{base}/api/data/preview",
            data=json.dumps({"file_path": str(ws_rmag), "kweight": 3}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_prev_rmag) as resp:
            dp_rmag = json.loads(resp.read().decode("utf-8"))
            assert dp_rmag["ok"] is True
            assert dp_rmag["data_kind"] == "chi_r_mag"
            assert dp_rmag["curves"]["k"] == []
            assert len(dp_rmag["curves"]["r"]) > 50 and len(dp_rmag["curves"]["chir_mag"]) > 50
            assert dp_rmag["recommended"]["k_reason"] and dp_rmag["recommended"]["r_reason"]

        # 3. POST /api/inspect
        req = urllib.request.Request(
            f"{base}/api/inspect",
            data=json.dumps({"file_path": str(ws_xmu)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            ins = json.loads(resp.read().decode("utf-8"))
            assert ins["ok"] is True
            assert ins["element"] == "Cu" and ins["edge"] == "K"

        # 4. POST /api/paths/preview
        req2 = urllib.request.Request(
            f"{base}/api/paths/preview",
            data=json.dumps({
                "structure_source": "Cu_fcc",
                "absorber": "Cu",
                "edge": "K",
                "rmax": 4.5,
                "rmin_win": 1.6,
                "rmax_win": 3.0,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2) as resp:
            prev = json.loads(resp.read().decode("utf-8"))
            assert prev["ok"] is True
            assert len(prev["paths"]) >= 1
            p1 = prev["paths"][0]
            assert p1["scatterer"] == "Cu" and abs(p1["reff"] - 2.5561) < 0.02
            assert p1["amp_ratio"] == 100.0
            assert p1["in_r_window"] is True

        # 5. POST /api/fit/preflight
        req3 = urllib.request.Request(
            f"{base}/api/fit/preflight",
            data=json.dumps({
                "data_file": str(ws_xmu),
                "mode": "sample",
                "kmin": 3.0,
                "kmax": 12.0,
                "rmin": 1.2,
                "rmax": 3.2,
                "auto_constrain": True,
                "paths": [
                    {"label": "Cu-O", "structure_source": "pair:Cu-O@1.95", "path_index": 1, "scatterer": "O", "approx_r": 1.95},
                    {"label": "Cu-Cu", "structure_source": "Cu_fcc", "path_index": 1, "scatterer": "Cu", "approx_r": 2.56},
                    {"label": "Cu-Au", "structure_source": "pair:Cu-Au@2.65", "path_index": 1, "scatterer": "Au", "approx_r": 2.65},
                ],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3) as resp:
            pf = json.loads(resp.read().decode("utf-8"))
            assert pf["ok"] is True
            assert pf["n_idp"] > 10.0
            assert pf["n_varys_planned"] <= pf["dof_budget"]
            assert len(pf["rayleigh_warnings"]) >= 1

        # 6. POST /api/fit (must NOT auto-save) -> POST /api/fit/save (manual save)
        save_test_name = "_Test_WebManualSave"
        save_dir = ws_dir / "results" / save_test_name
        req4 = urllib.request.Request(
            f"{base}/api/fit",
            data=json.dumps({
                "data_file": str(ws_xmu),
                "mode": "foil",
                "name": save_test_name,
                "structure": "Cu_fcc",
                "smart_fit": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req4) as resp:
            fres = json.loads(resp.read().decode("utf-8"))
            assert fres["ok"] is True
            assert fres["saved"] is False
            assert fres["fit_id"]
            assert not save_dir.exists(), "Web /api/fit should NOT auto-save to results/!"
            assert len(fres["result"]["constraints_summary"]) >= 3

        req5 = urllib.request.Request(
            f"{base}/api/fit/save",
            data=json.dumps({
                "fit_id": fres["fit_id"],
                "save_name": save_test_name,
                "save_calibration": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req5) as resp:
            sres = json.loads(resp.read().decode("utf-8"))
            assert sres["ok"] is True and sres["saved"] is True
            assert save_dir.exists() and "report_xlsx" in sres["output_files"]

        print("[PASS] test_web_api_endpoints")
    finally:
        server.shutdown()
        server.server_close()


def test_anti_overfit_principles() -> None:
    paths = [
        PathSpec(label="Cu-O", scatterer="O"),
        PathSpec(label="Cu-Cu", scatterer="Cu"),
        PathSpec(label="Cu-Au", scatterer="Au"),
        PathSpec(label="Cu-Fe", scatterer="Fe"),
    ]
    constrained, notes = plan_anti_overfit_constraints(
        mode="sample", paths=paths, feff_labels=["Cu-O", "Cu-Cu", "Cu-Au", "Cu-Fe"],
        cn_fixed_flags=[False, False, False, False],
        kmin=3.0, kmax=12.0, rmin=1.2, rmax=3.2, max_dof_ratio=0.75,
    )
    assert len(notes) >= 1
    assert all(p.share_sigma2_group is not None for p in constrained)

    f_val, p_val = hamilton_f_test(0.03458, 6, 0.00313, 8, 11.2)
    assert f_val > 10.0 and p_val < 0.05
    assert 0.17 < rayleigh_resolution(3.0, 12.0) < 0.18
    print(f"[PASS] test_anti_overfit_principles (F={f_val:.2f}, p={p_val:.4f})")


def test_path_preview_and_formula_norm() -> None:
    assert normalize_formula_to_cod_hill("Cu3Au") == "Au Cu3"
    assert normalize_formula_to_cod_hill("Fe2O3") == "Fe2 O3"
    assert normalize_formula_to_cod_hill("TiO2") == "O2 Ti"
    assert normalize_formula_to_cod_hill("CeO2") == "Ce O2"
    assert normalize_formula_to_cod_hill("CuO") == "Cu O"
    assert normalize_formula_to_cod_hill("O2 Ti") == "O2 Ti"

    ps = _parse_path_arg("Cu-Au:cod:9008463:1:share_ss=ss_all")
    assert ps.label == "Cu-Au" and ps.structure_source == "cod:9008463" and ps.path_index == 1 and ps.share_sigma2_group == "ss_all"
    ps2 = _parse_path_arg("Fe-Ti:cod_search:TiO2;sg=P42/mnm|surface=110|dope=Ti->Fe:3:sigma2=0.010")
    assert ps2.structure_source == "cod_search:TiO2;sg=P42/mnm|surface=110|dope=Ti->Fe" and ps2.path_index == 3 and ps2.sigma2_fixed == 0.010

    prev = preview_feff_paths("Cu_fcc", absorber="Cu", edge="K", rmax=4.5, rmin_win=1.6, rmax_win=3.2)
    assert prev["n_cluster_atoms"] > 20
    assert prev["paths"][0]["scatterer"] == "Cu"
    assert prev["paths"][0]["degen"] == 12.0
    assert prev["paths"][0]["amp_ratio"] == 100.0
    print(f"[PASS] test_path_preview_and_formula_norm ({len(prev['paths'])} paths previewed)")


def test_demeter_settings_and_env(tmp_dir: Path) -> None:
    cfg_path = tmp_dir / "settings.json"
    assert load_user_settings(cfg_path) == {}

    cfg_path.write_text("{not valid json", encoding="utf-8")
    assert load_user_settings(cfg_path) == {}

    saved = save_user_settings({"demeter_base": ' "C:\\Strawberry\\DemeterPerl" ', "theme": "dark"}, path=cfg_path)
    assert saved["demeter_base"] == r"C:\Strawberry\DemeterPerl"
    assert saved["theme"] == "dark"
    assert load_user_settings(cfg_path) == saved

    cleared = save_user_settings({"demeter_base": "   "}, path=cfg_path)
    assert "demeter_base" not in cleared and cleared["theme"] == "dark"

    env_ok = check_demeter_environment()
    assert env_ok["ok"] is True
    assert env_ok["demeter_base"] and env_ok["perl_exe"] and env_ok["feff6_exe"]
    assert env_ok["source"] in {"override", "settings.json", "DEMETER_BASE", "PATH", "default_search"}
    assert "ready" in env_ok["message"].lower()

    bad_dir = str(tmp_dir / "missing_demeter")
    env_bad = check_demeter_environment(override=bad_dir)
    assert env_bad["ok"] is False
    assert env_bad["perl_exe"] is None and env_bad["feff6_exe"] is None
    assert "DEMETER_BASE" in env_bad["message"]

    bridge = DemeterBridge(demeter_base=bad_dir)
    assert bridge.is_available() is False
    fitter = AutoEXAFSFitter(demeter_base=bad_dir, calibration_file=tmp_dir / "cal.json")
    assert fitter.bridge.is_available() is False
    fitter.set_demeter_base(env_ok["demeter_base"])
    assert fitter.bridge.is_available() is True
    print(f"[PASS] test_demeter_settings_and_env (Demeter {env_ok.get('demeter_version') or '?'} via {env_ok['source']})")


def test_preview_spectra_and_window_explanations(tmp_dir: Path, cu_xmu: Path, cu_rmag: Path) -> None:
    fitter = AutoEXAFSFitter(calibration_file=tmp_dir / "cal.json")

    prev_cu = fitter.preview_spectra(cu_xmu, kweight=2, rbkg=1.0)
    assert prev_cu["data_kind"] == "xmu"
    assert prev_cu["element"] == "Cu" and prev_cu["edge"] == "K"
    assert 8975.0 < prev_cu["e0"] < 8983.0
    assert prev_cu["kmax_data"] > 13.0
    rec = prev_cu["recommended"]
    assert rec["kmin"] >= 2.5 and rec["kmax"] > rec["kmin"]
    assert rec["rmin"] >= 1.0 and rec["rmax"] > rec["rmin"]
    assert "k_min=" in rec["k_reason"] and "k_max=" in rec["k_reason"]
    assert "r_min=" in rec["r_reason"] and "r_max=" in rec["r_reason"]
    assert rec["n_idp"] > 5.0 and 0.1 < rec["rayleigh_dr"] < 0.3
    assert len(prev_cu["ft_peaks"]) >= 1
    assert len(prev_cu["curves"]["k"]) > 50 and len(prev_cu["curves"]["chi"]) == len(prev_cu["curves"]["k"])
    assert len(prev_cu["curves"]["r"]) > 50 and len(prev_cu["curves"]["chir_mag"]) == len(prev_cu["curves"]["r"])
    assert len(prev_cu["curves"]["chir_re"]) == len(prev_cu["curves"]["r"])

    prev_paths = fitter.preview_spectra(cu_xmu, kweight=2, rbkg=1.0, target_reffs=[1.95, 2.85])
    rec_p = prev_paths["recommended"]
    assert "1.95" in rec_p["r_reason"] and "2.85" in rec_p["r_reason"]
    assert rec_p["rmax"] >= rec["rmax"]

    prev_rm = fitter.preview_spectra(cu_rmag, kweight=3)
    assert prev_rm["data_kind"] == "chi_r_mag"
    assert prev_rm["element"] == "Cu" and prev_rm["edge"] == "K"
    assert prev_rm["curves"]["k"] == [] and prev_rm["curves"]["chi"] == []
    assert len(prev_rm["curves"]["r"]) > 50 and len(prev_rm["curves"]["chir_mag"]) == len(prev_rm["curves"]["r"])
    assert prev_rm["recommended"]["k_reason"] and prev_rm["recommended"]["r_reason"]
    print(f"[PASS] test_preview_spectra_and_window_explanations (Cu k=[{rec['kmin']},{rec['kmax']}], R=[{rec['rmin']},{rec['rmax']}])")


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory(prefix="xas_test_") as td:
        tp = Path(td)
        cu_xmu = make_synthetic_cu_xmu(tp)
        cu_rmag = make_synthetic_rmag(tp)
        test_demeter_settings_and_env(tp)
        test_parsers(cu_xmu, cu_rmag)
        test_structure_and_pair_generator(tp)
        test_path_preview_and_formula_norm()
        test_anti_overfit_principles()
        test_preview_spectra_and_window_explanations(tp, cu_xmu, cu_rmag)
        test_athena_prj_roundtrip(tp, cu_xmu)
        test_web_api_endpoints(tp, cu_xmu, cu_rmag)
    print("\nALL TESTS PASSED!")
