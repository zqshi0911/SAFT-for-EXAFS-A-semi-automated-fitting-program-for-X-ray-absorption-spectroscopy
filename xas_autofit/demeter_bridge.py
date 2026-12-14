"""Python bridge to Demeter 0.9.26 (Athena / Artemis / IFEFFIT / FEFF6) via demeter_runner.pl."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import build_demeter_env, find_demeter_base, find_perl_executable


RUNNER_SCRIPT = Path(__file__).resolve().parent / "scripts" / "demeter_runner.pl"


class DemeterBridge:
    """Executes structured preprocessing and EXAFS fitting tasks on Demeter/IFEFFIT.

    Initialization is resilient when Demeter is not yet configured so that Web GUI
    startup and Settings dialogs open cleanly; resolution is enforced on demand
    whenever a Demeter action is executed.
    """

    def __init__(self, demeter_base: Optional[str] = None):
        self._demeter_base_override: Optional[str] = None
        self.base: Optional[Path] = None
        self.perl_exe: Optional[Path] = None
        self.env: Optional[Dict[str, str]] = None
        self.set_demeter_base(demeter_base)

    @property
    def demeter_base(self) -> Optional[str]:
        if self._demeter_base_override:
            return self._demeter_base_override
        return str(self.base) if self.base is not None else None

    @demeter_base.setter
    def demeter_base(self, value: Optional[str]) -> None:
        self.set_demeter_base(value)

    def set_demeter_base(self, demeter_base: Optional[str] = None) -> Optional[Path]:
        """Update `demeter_base` dynamically without restarting the process.

        Never raises if Demeter is not yet installed/configured; returns the
        resolved `Path` when available or `None` otherwise.
        """
        cleaned = str(demeter_base).strip().strip('"').strip("'") if demeter_base else None
        self._demeter_base_override = cleaned or None
        self.base = None
        self.perl_exe = None
        self.env = None
        try:
            return self._resolve(strict=True)
        except FileNotFoundError:
            return None

    def _resolve(self, strict: bool = True) -> Optional[Path]:
        """Resolve Demeter base, Perl executable, and subprocess env."""
        try:
            base = find_demeter_base(self._demeter_base_override)
            perl_exe = find_perl_executable(base)
            env = build_demeter_env(base)
        except FileNotFoundError:
            self.base = None
            self.perl_exe = None
            self.env = None
            if strict:
                raise
            return None
        self.base = base
        self.perl_exe = perl_exe
        self.env = env
        return base

    def is_available(self) -> bool:
        """Return True if Demeter can currently be resolved and invoked."""
        return self._resolve(strict=False) is not None

    def _run(self, payload: Dict[str, Any], timeout: int = 180) -> Dict[str, Any]:
        # Re-resolve when no explicit override is pinned (picks up settings.json edits live)
        # or if not yet resolved at init time.
        if self._demeter_base_override is None or self.base is None or self.perl_exe is None or self.env is None:
            self._resolve(strict=True)

        with tempfile.TemporaryDirectory(prefix="xas_demeter_") as tmpdir:
            req_path = Path(tmpdir) / "request.json"
            res_path = Path(tmpdir) / "response.json"
            req_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            proc = subprocess.run(
                [str(self.perl_exe), str(RUNNER_SCRIPT), str(req_path), str(res_path)],
                env=self.env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )

            if not res_path.exists():
                raise RuntimeError(
                    f"Demeter runner did not produce response JSON (exit={proc.returncode}).\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            result = json.loads(res_path.read_text(encoding="utf-8"))
            if not result.get("ok"):
                raise RuntimeError(f"Demeter error: {result.get('error', 'Unknown error')}")
            return result

    def inspect_prj(self, prj_file: str | Path) -> List[str]:
        res = self._run({
            "action": "inspect_prj",
            "file": str(Path(prj_file).resolve()).replace("\\", "/"),
        })
        return list(res.get("groups", []))

    def inspect_prj_detailed(self, prj_file: str | Path) -> List[Dict[str, Any]]:
        res = self._run({
            "action": "inspect_prj",
            "file": str(Path(prj_file).resolve()).replace("\\", "/"),
        })
        return list(res.get("group_details", []))

    def preprocess(
        self,
        data_cfg: Dict[str, Any],
        save_prj: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        cfg = dict(data_cfg)
        cfg["file"] = str(Path(cfg["file"]).resolve()).replace("\\", "/")
        payload: Dict[str, Any] = {
            "action": "preprocess",
            "data": cfg,
        }
        if save_prj:
            Path(save_prj).parent.mkdir(parents=True, exist_ok=True)
            payload["save_prj"] = str(Path(save_prj).resolve()).replace("\\", "/")
        return self._run(payload)

    def fit(
        self,
        data_cfg: Dict[str, Any],
        paths_cfg: List[Dict[str, Any]],
        gds_cfg: List[Dict[str, Any]],
        fit_name: str = "xas_autofit",
        plot_kweight: int = 2,
        save_prj: Optional[str | Path] = None,
        save_fpj: Optional[str | Path] = None,
        save_log: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        dcfg = dict(data_cfg)
        dcfg["file"] = str(Path(dcfg["file"]).resolve()).replace("\\", "/")

        norm_paths = []
        for p in paths_cfg:
            pc = dict(p)
            pc["feff_inp"] = str(Path(pc["feff_inp"]).resolve()).replace("\\", "/")
            pc["feff_dir"] = str(Path(pc["feff_dir"]).resolve()).replace("\\", "/")
            norm_paths.append(pc)

        payload: Dict[str, Any] = {
            "action": "fit",
            "fit_name": fit_name,
            "plot_kweight": int(plot_kweight),
            "data": dcfg,
            "paths": norm_paths,
            "gds": gds_cfg,
        }
        if save_prj:
            Path(save_prj).parent.mkdir(parents=True, exist_ok=True)
            payload["save_prj"] = str(Path(save_prj).resolve()).replace("\\", "/")
        if save_fpj:
            Path(save_fpj).parent.mkdir(parents=True, exist_ok=True)
            payload["save_fpj"] = str(Path(save_fpj).resolve()).replace("\\", "/")
        if save_log:
            Path(save_log).parent.mkdir(parents=True, exist_ok=True)
            payload["save_log"] = str(Path(save_log).resolve()).replace("\\", "/")

        return self._run(payload)
