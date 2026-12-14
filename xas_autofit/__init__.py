"""
xas_autofit: Automated Synchrotron XAS / EXAFS Fitting Program.

Hybrid architecture combining:
- Demeter 0.9.26 / IFEFFIT / FEFF6 for exact Athena/Artemis-compatible
  preprocessing, scattering path calculation, Levenberg-Marquardt fitting,
  and native .prj / .fpj export.
- Python (NumPy/SciPy/ASE/Pymatgen/Matplotlib) for intelligent format detection,
  global-to-local optimization, Foil S0^2 calibration -> Sample CN fitting,
  |chi(R)| magnitude fitting, automated physical diagnostics, and interactive Web GUI.
"""

__version__ = "1.0.0"
