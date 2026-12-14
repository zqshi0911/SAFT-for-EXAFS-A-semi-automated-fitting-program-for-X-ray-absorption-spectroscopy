"""Lightweight zero-dependency HTTP/JSON server for the xas_autofit interactive Web GUI."""

from __future__ import annotations

import atexit
import json
import mimetypes
import re
import shutil
import tempfile
import threading
import traceback
import urllib.parse
import uuid
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..autofit import AutoEXAFSFitter, CalibrationStore
from ..config import (
    FitConfig,
    PathSpec,
    check_demeter_environment,
    load_user_settings,
    save_user_settings,
)
from ..principles import (
    count_free_variables,
    estimate_n_idp,
    plan_anti_overfit_constraints,
    rayleigh_resolution,
)
from ..reporting import export_fit_reports, plot_fit_figure
from ..structures import list_builtin_structures


WEB_DIR = Path(__file__).resolve().parent


def _discover_workspace_files(root: Path) -> List[Dict[str, str]]:
    """Find candidate XAS data files and structure files in the workspace."""
    data_files: List[Dict[str, str]] = []
    skip_dirs = {".git", "__pycache__", "xas_autofit", "results", "node_modules", ".venv"}
    for p in sorted(root.rglob("*")):
        if any(part in skip_dirs for part in p.parts):
            continue
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        ext = p.suffix.lower()
        # Include test/ files (even without extension) and common XAS/structure extensions
        is_in_test = "test" in [part.lower() for part in p.parts]
        if is_in_test or ext in {".dat", ".txt", ".xdi", ".nor", ".chi", ".prj", ".csv", ".cif", ".xyz", ".vasp"}:
            kind = "structure" if ext in {".cif", ".xyz", ".vasp"} else "xas"
            data_files.append({"label": rel, "path": str(p.resolve()), "kind": kind})
    return data_files


class XASWebAppState:
    def __init__(
        self,
        workspace_root: Path,
        demeter_base: Optional[str] = None,
        calibration_file: str = "calibrations.json",
    ):
        self.workspace_root = workspace_root.resolve()
        self.demeter_base = demeter_base
        self.calibration_file = str((self.workspace_root / calibration_file).resolve())
        self.upload_dir = (self.workspace_root / "uploads").resolve()
        self.results_dir = (self.workspace_root / "results").resolve()
        self.scratch_dir = Path(tempfile.mkdtemp(prefix="xas_web_scratch_")).resolve()
        atexit.register(lambda d=self.scratch_dir: shutil.rmtree(d, ignore_errors=True))
        self.fitter = AutoEXAFSFitter(demeter_base=demeter_base, calibration_file=self.calibration_file)
        self.pending_fits: Dict[str, Dict[str, Any]] = {}
        self.pending_order: List[str] = []
        self.lock = threading.Lock()

    def register_pending(self, fit_id: str, entry: Dict[str, Any]) -> None:
        self.pending_fits[fit_id] = entry
        self.pending_order.append(fit_id)
        # Prune older unsaved scratch runs beyond 8 to keep disk tidy
        while len(self.pending_order) > 8:
            old_id = self.pending_order.pop(0)
            old = self.pending_fits.pop(old_id, None)
            if old and old.get("scratch_path"):
                shutil.rmtree(old["scratch_path"], ignore_errors=True)


def make_handler(state: XASWebAppState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output concise
            pass

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed_url = urllib.parse.urlparse(self.path)
            path = parsed_url.path
            qs = urllib.parse.parse_qs(parsed_url.query)

            if path == "/" or path == "/index.html":
                html = (WEB_DIR / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/meta":
                files = _discover_workspace_files(state.workspace_root)
                cals = CalibrationStore(state.calibration_file).load_all()
                self._send_json({
                    "workspace": str(state.workspace_root),
                    "files": files,
                    "structures": list_builtin_structures(),
                    "calibrations": cals,
                    "env": check_demeter_environment(state.demeter_base),
                })
                return

            if path == "/api/settings":
                self._send_json({
                    "ok": True,
                    "env": check_demeter_environment(state.demeter_base),
                    "settings": load_user_settings(),
                })
                return

            if path == "/api/calibrations":
                self._send_json({"calibrations": CalibrationStore(state.calibration_file).load_all()})
                return

            if path == "/api/file":
                req_file = qs.get("path", [""])[0]
                if not req_file:
                    self._send_json({"error": "Missing path parameter"}, 400)
                    return
                fp = Path(req_file).resolve()
                # Security: only serve files inside workspace_root or web scratch_dir
                allowed = False
                for base_dir in (state.workspace_root, state.scratch_dir):
                    try:
                        fp.relative_to(base_dir)
                        allowed = True
                        break
                    except ValueError:
                        continue
                if not allowed:
                    self._send_json({"error": "Access outside workspace is not allowed"}, 403)
                    return
                if not fp.exists() or not fp.is_file():
                    self._send_json({"error": "File not found"}, 404)
                    return
                ctype, _ = mimetypes.guess_type(str(fp))
                data = fp.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                if qs.get("download", ["0"])[0] == "1":
                    self.send_header("Content-Disposition", f'attachment; filename="{fp.name}"')
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json({"error": f"Not found: {path}"}, 404)

        def do_POST(self) -> None:
            parsed_url = urllib.parse.urlparse(self.path)
            path = parsed_url.path

            try:
                if path == "/api/settings":
                    body = self._read_json()
                    raw_base = body.get("demeter_base")
                    demeter_base = raw_base.strip() if isinstance(raw_base, str) else raw_base
                    if demeter_base == "":
                        demeter_base = None
                    do_save = body.get("save", True) is not False

                    env = check_demeter_environment(demeter_base)
                    did_save = False
                    if do_save and (env.get("ok") or demeter_base is None):
                        with state.lock:
                            settings = save_user_settings({"demeter_base": demeter_base or ""})
                            state.demeter_base = demeter_base
                            state.fitter.set_demeter_base(demeter_base)
                            env = check_demeter_environment(state.demeter_base)
                        did_save = True
                    else:
                        settings = load_user_settings()

                    self._send_json({
                        "ok": True,
                        "saved": did_save,
                        "env": env,
                        "settings": settings,
                    })
                    return

                if path == "/api/data/preview":
                    body = self._read_json()
                    fpath = (body.get("file_path") or "").strip()
                    if not fpath:
                        self._send_json({"ok": False, "error": "file_path is required"}, 400)
                        return
                    raw_reffs = body.get("target_reffs")
                    target_reffs: Optional[List[float]] = None
                    if isinstance(raw_reffs, list):
                        parsed_reffs = [float(x) for x in raw_reffs if x is not None and x != ""]
                        if parsed_reffs:
                            target_reffs = parsed_reffs
                    with state.lock:
                        prev = state.fitter.preview_spectra(
                            file_path=fpath,
                            column_mode=body.get("column_mode", "auto"),
                            signal_column=(body.get("signal_column") or "").strip() or None,
                            prj_group=(body.get("prj_group") or "").strip() or None,
                            e0=_opt_float(body.get("e0")),
                            rbkg=float(body.get("rbkg") or 1.0),
                            kmin=_opt_float(body.get("kmin")),
                            kmax=_opt_float(body.get("kmax")),
                            dk=float(body.get("dk") or 1.0),
                            kweight=int(body.get("kweight") or 2),
                            target_reffs=target_reffs,
                        )
                    self._send_json({"ok": True, **prev})
                    return

                if path == "/api/upload":
                    body = self._read_json()
                    fname = Path(body.get("filename", "uploaded_data.txt")).name
                    content = body.get("content", "")
                    is_b64 = bool(body.get("base64", False))
                    state.upload_dir.mkdir(parents=True, exist_ok=True)
                    dest = state.upload_dir / fname
                    if is_b64:
                        import base64
                        dest.write_bytes(base64.b64decode(content))
                    else:
                        dest.write_text(content, encoding="utf-8")
                    self._send_json({"ok": True, "path": str(dest), "filename": fname})
                    return

                if path == "/api/inspect":
                    body = self._read_json()
                    fpath = body.get("file_path", "").strip()
                    if not fpath:
                        self._send_json({"error": "file_path is required"}, 400)
                        return
                    info = state.fitter.inspect(fpath)
                    # Build lightweight preview curve
                    preview: Dict[str, Any] = {}
                    if info.x_array is not None:
                        step = max(1, len(info.x_array) // 350)
                        preview["x"] = info.x_array[::step].tolist()
                        rec_col = info.recommended_signal_col
                        if rec_col and rec_col in info.y_columns:
                            preview["y"] = info.y_columns[rec_col][::step].tolist()
                        elif info.y_columns:
                            first_key = next(iter(info.y_columns))
                            preview["y"] = info.y_columns[first_key][::step].tolist()
                    self._send_json({
                        "ok": True,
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
                        "preview": preview,
                    })
                    return

                if path == "/api/cod/search":
                    body = self._read_json()
                    formula = (body.get("formula") or "").strip()
                    if not formula:
                        self._send_json({"ok": False, "error": "请输入化学式 (例如 Cu3Au, Fe2O3, TiO2, CeO2)"}, 400)
                        return
                    sg = (body.get("spacegroup") or "").strip() or None
                    mineral = (body.get("mineral") or "").strip() or None
                    limit = int(body.get("limit") or 15)
                    res = state.fitter.search_crystals(
                        formula=formula,
                        spacegroup=sg,
                        mineral=mineral,
                        max_results=limit,
                    )
                    self._send_json({"ok": True, **res})
                    return

                if path == "/api/paths/preview":
                    body = self._read_json()
                    src = (body.get("structure_source") or "").strip()
                    absorber = (body.get("absorber") or "").strip()
                    if not src or not absorber:
                        self._send_json({"ok": False, "error": "需要指定 structure_source 与 absorber 元素"}, 400)
                        return
                    edge = (body.get("edge") or "K").strip().upper()
                    rmax = float(body.get("rmax") or 5.0)
                    rmin_win = _opt_float(body.get("rmin_win"))
                    rmax_win = _opt_float(body.get("rmax_win"))
                    with state.lock:
                        prev = state.fitter.preview_paths(
                            structure_source=src,
                            absorber=absorber,
                            edge=edge,
                            rmax=rmax,
                            rmin_win=rmin_win,
                            rmax_win=rmax_win,
                        )
                    self._send_json({"ok": True, **prev})
                    return

                if path == "/api/fit/preflight":
                    body = self._read_json()
                    cfg = _build_fit_config_from_api(body, state)
                    kmin = cfg.kmin if cfg.kmin is not None else 3.0
                    kmax = cfg.kmax if cfg.kmax is not None else 12.0
                    rmin = cfg.rmin if cfg.rmin is not None else 1.2
                    rmax = cfg.rmax if cfg.rmax is not None else 3.2
                    n_idp = estimate_n_idp(kmin, kmax, rmin, rmax)
                    rayleigh_dr = rayleigh_resolution(kmin, kmax)
                    cn_flags = [(cfg.mode == "foil") or (p.cn_fixed is not None) for p in cfg.paths]
                    n_varys_raw = count_free_variables(cfg.mode, cfg.paths, cn_flags) if cfg.paths else 0
                    feff_labels = [p.label for p in cfg.paths]
                    notes: List[str] = []
                    n_varys_planned = n_varys_raw
                    if cfg.paths and cfg.auto_constrain:
                        planned_paths, notes = plan_anti_overfit_constraints(
                            mode=cfg.mode,
                            paths=list(cfg.paths),
                            feff_labels=feff_labels,
                            cn_fixed_flags=cn_flags,
                            kmin=kmin,
                            kmax=kmax,
                            rmin=rmin,
                            rmax=rmax,
                            max_dof_ratio=cfg.max_dof_ratio,
                        )
                        n_varys_planned = count_free_variables(cfg.mode, planned_paths, cn_flags)

                    # Check pairwise R spacing against Rayleigh resolution
                    reffs = sorted(
                        [(p.approx_r, p.label) for p in cfg.paths if p.approx_r is not None],
                        key=lambda x: x[0],
                    )
                    rayleigh_warnings: List[str] = []
                    for i in range(len(reffs) - 1):
                        dr_pair = abs(reffs[i + 1][0] - reffs[i][0])
                        if dr_pair < rayleigh_dr:
                            rayleigh_warnings.append(
                                f"{reffs[i][1]} ({reffs[i][0]:.2f} Å) 与 {reffs[i+1][1]} ({reffs[i+1][0]:.2f} Å) 间距 "
                                f"ΔR={dr_pair:.2f} Å < 瑞利分辨率 δR={rayleigh_dr:.2f} Å（建议共享 σ² 或检验是否过拟合）"
                            )

                    self._send_json({
                        "ok": True,
                        "kmin": kmin,
                        "kmax": kmax,
                        "rmin": rmin,
                        "rmax": rmax,
                        "n_idp": round(n_idp, 2),
                        "dof_budget": round(n_idp * cfg.max_dof_ratio, 2),
                        "n_varys_raw": n_varys_raw,
                        "n_varys_planned": n_varys_planned,
                        "rayleigh_dr": round(rayleigh_dr, 3),
                        "auto_constraint_notes": notes,
                        "rayleigh_warnings": rayleigh_warnings,
                    })
                    return

                if path == "/api/fit":
                    body = self._read_json()
                    fit_id = uuid.uuid4().hex[:10]
                    scratch_path = state.scratch_dir / fit_id
                    scratch_path.mkdir(parents=True, exist_ok=True)
                    cfg = _build_fit_config_from_api(body, state, output_dir_override=str(scratch_path))
                    cfg.auto_save_calibration = False  # Never auto-save until user explicitly clicks Save
                    with state.lock:
                        res = state.fitter.run(cfg)
                        # Render lightweight preview figure in scratch dir (NOT in results/)
                        preview_png = scratch_path / "preview_4panel.png"
                        try:
                            plot_fit_figure(res, preview_png, dpi=180)
                        except Exception:
                            preview_png = None
                        state.register_pending(fit_id, {
                            "result": res,
                            "cfg": cfg,
                            "scratch_path": scratch_path,
                            "saved": False,
                        })
                    summary = res.to_summary_dict()
                    summary["output_files"] = {}  # Not permanently saved yet
                    summary["preview_png"] = str(preview_png) if preview_png and preview_png.exists() else None
                    summary["curves"] = res.curves
                    summary["path_curves"] = res.path_curves
                    summary["demeter_log"] = res.demeter_log
                    cals = CalibrationStore(state.calibration_file).load_all()
                    self._send_json({
                        "ok": True,
                        "fit_id": fit_id,
                        "saved": False,
                        "result": summary,
                        "calibrations": cals,
                    })
                    return

                if path == "/api/fit/save":
                    body = self._read_json()
                    fit_id = (body.get("fit_id") or "").strip()
                    pending = state.pending_fits.get(fit_id)
                    if not pending:
                        self._send_json({"ok": False, "error": "找不到待保存的拟合会话（可能已过期），请重新运行拟合。"}, 404)
                        return

                    res = pending["result"]
                    cfg: FitConfig = pending["cfg"]
                    save_name = (body.get("save_name") or res.fit_name or fit_id).strip()
                    safe_save_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", save_name) or fit_id
                    save_pdf = bool(body.get("save_pdf", False))
                    save_cal = body.get("save_calibration")
                    if save_cal is None:
                        save_cal = (res.mode == "foil" or (res.mode == "rmag" and not res.s02_is_fixed))

                    dest_dir = (state.results_dir / safe_save_name).resolve()
                    dest_dir.mkdir(parents=True, exist_ok=True)

                    with state.lock:
                        res.fit_name = save_name
                        copied_files: Dict[str, str] = {}
                        for k, fp in list(res.output_files.items()):
                            src_p = Path(fp)
                            if src_p.exists() and src_p.is_file():
                                # Rename scratch artifacts cleanly with save_name
                                suffix = src_p.suffix
                                if k == "demeter_log":
                                    dst_p = dest_dir / f"{safe_save_name}_demeter.log"
                                else:
                                    dst_p = dest_dir / f"{safe_save_name}{suffix}"
                                shutil.copy2(src_p, dst_p)
                                copied_files[k] = str(dst_p)
                        res.output_files = copied_files
                        export_fit_reports(res, output_dir=dest_dir, save_pdf=save_pdf)

                        cal_saved_key = None
                        if save_cal and not res.s02_is_fixed:
                            cal_key = (body.get("calibration_name") or cfg.calibration_name or f"{res.element}_{res.edge}").strip()
                            CalibrationStore(state.calibration_file).save_calibration(
                                cal_key,
                                {
                                    "key": cal_key,
                                    "element": res.element,
                                    "edge": res.edge,
                                    "s02": res.s02,
                                    "s02_err": res.s02_err,
                                    "r_factor": res.r_factor,
                                    "r_fit_1st": res.paths[0].r_fit if res.paths else None,
                                    "sigma2_1st": res.paths[0].sigma2 if res.paths else None,
                                    "e0_shift": res.e0_shift,
                                    "foil_file": res.data_file,
                                    "structure": res.structure_info,
                                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                                },
                            )
                            cal_saved_key = cal_key
                        pending["saved"] = True

                    cals = CalibrationStore(state.calibration_file).load_all()
                    self._send_json({
                        "ok": True,
                        "saved": True,
                        "save_dir": str(dest_dir),
                        "output_files": res.output_files,
                        "calibration_saved": cal_saved_key,
                        "calibrations": cals,
                    })
                    return

                self._send_json({"error": f"Unknown endpoint: {path}"}, 404)
            except Exception as exc:
                self._send_json(
                    {"ok": False, "error": str(exc), "traceback": traceback.format_exc()},
                    status=500,
                )

    return Handler


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def _build_fit_config_from_api(
    body: Dict[str, Any],
    state: XASWebAppState,
    output_dir_override: Optional[str] = None,
) -> FitConfig:
    raw_paths = body.get("paths") or []
    paths: List[PathSpec] = []
    for p in raw_paths:
        src = (p.get("structure_source") or "").strip() or None
        if not src and p.get("scatterer"):
            el = body.get("element") or "Ni"
            r0 = float(p.get("approx_r") or 2.0)
            src = f"pair:{el}-{p['scatterer']}@{r0:.3f}"
        paths.append(
            PathSpec(
                label=p.get("label") or f"Path_{len(paths) + 1}",
                structure_source=src,
                path_index=int(p.get("path_index") or 1),
                scatterer=(p.get("scatterer") or "").strip() or None,
                approx_r=_opt_float(p.get("approx_r")),
                cn_fixed=_opt_float(p.get("cn_fixed")),
                cn_init=float(p.get("cn_init") or 4.0),
                r_shift_init=float(p.get("r_shift_init") or 0.0),
                sigma2_init=float(p.get("sigma2_init") or 0.005),
                sigma2_fixed=_opt_float(p.get("sigma2_fixed")),
                share_e0=bool(p.get("share_e0", True)),
                share_sigma2_group=(p.get("share_sigma2_group") or "").strip() or None,
                share_delr_group=(p.get("share_delr_group") or "").strip() or None,
            )
        )

    kw_list = body.get("kweights") or [1, 2, 3]
    kw_list = [int(w) for w in kw_list]

    return FitConfig(
        data_file=body["data_file"],
        mode=body.get("mode", "foil"),
        name=(body.get("name") or "").strip() or None,
        element=(body.get("element") or "").strip() or None,
        edge=(body.get("edge") or "").strip() or None,
        column_mode=body.get("column_mode", "auto"),
        signal_column=(body.get("signal_column") or "").strip() or None,
        prj_group=(body.get("prj_group") or "").strip() or None,
        e0=_opt_float(body.get("e0")),
        rbkg=float(body.get("rbkg") or 1.0),
        kmin=_opt_float(body.get("kmin")),
        kmax=_opt_float(body.get("kmax")),
        dk=float(body.get("dk") or 1.0),
        rmin=_opt_float(body.get("rmin")),
        rmax=_opt_float(body.get("rmax")),
        kweights=kw_list,
        s02_fixed=_opt_float(body.get("s02_fixed")),
        calibration_name=(body.get("calibration_name") or "").strip() or None,
        structure=(body.get("structure") or "").strip() or None,
        n_shells=int(body.get("n_shells") or 1),
        paths=paths,
        rmag_kweight=int(body.get("rmag_kweight") or 3),
        rmag_kmin=float(body.get("rmag_kmin") or 3.0),
        rmag_kmax=float(body.get("rmag_kmax") or 12.0),
        output_dir=output_dir_override or str(state.results_dir),
        save_demeter_projects=bool(body.get("save_demeter_projects", True)),
        global_presearch=bool(body.get("global_presearch", True)),
        auto_constrain=bool(body.get("auto_constrain", True)),
        smart_fit=bool(body.get("smart_fit", True)),
        max_dof_ratio=float(body.get("max_dof_ratio") or 0.75),
        demeter_base=state.demeter_base,
    )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    workspace_root: Optional[Path] = None,
    demeter_base: Optional[str] = None,
    calibration_file: str = "calibrations.json",
) -> ThreadingHTTPServer:
    root = (workspace_root or Path.cwd()).resolve()
    state = XASWebAppState(root, demeter_base=demeter_base, calibration_file=calibration_file)
    return ThreadingHTTPServer((host, port), make_handler(state))


def launch_web_gui(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    demeter_base: Optional[str] = None,
    calibration_file: str = "calibrations.json",
) -> None:
    server = create_server(
        host=host,
        port=port,
        workspace_root=Path.cwd(),
        demeter_base=demeter_base,
        calibration_file=calibration_file,
    )
    url = f"http://{host}:{port}"
    print(f"\n  xas_autofit Interactive Web GUI running at: {url}")
    print("  Press Ctrl+C to stop.\n")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down xas_autofit Web GUI...")
    finally:
        server.server_close()
