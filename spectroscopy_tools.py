"""
spectroscopy_tools.py
---------------------
Streamlined helper library for graduate-level ATR-FTIR kinetics & equilibrium
analysis of the aqueous tetrathionate + sulfite reaction:

    S4O6^2- + SO3^2-  <==>  S2O3^2- + S3O6^2-

Keeps Jupyter notebooks focused on physical chemistry, stoichiometry, and
kinetic modeling while encapsulating file I/O, sparse-matrix baselines,
spectral deconvolution, reversible ODE fitting, and publication plotting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit, nnls
from scipy.sparse.linalg import spsolve

AVOGADRO = 6.02214076e23

# Canonical species metadata
SPECIES_ORDER = ["Tetra", "Sulfite", "STS", "Tri"]
SPECIES_LABELS = {
    "Tetra":   "Tetrathionate (S4O6 2-)",
    "Sulfite": "Sulfite (SO3 2-)",
    "STS":     "Thiosulfate (S2O3 2-)",
    "Tri":     "Trithionate (S3O6 2-)",
}
SULFUR_COUNT = {
    "Tetra":   4,
    "Sulfite": 1,
    "STS":     2,
    "Tri":     3,
}
SPECIES_COLORS = {
    "Tetra":   "#1f77b4",
    "Sulfite": "#ff7f0e",
    "STS":     "#2ca02c",
    "Tri":     "#9467bd",
}


# -------------------------------------------------------------------------
# Numeric Compatibility Helpers
# -------------------------------------------------------------------------
def integrate_trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integration compatible with both NumPy 1.x and 2.x."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


# -------------------------------------------------------------------------
# Data Loading & Synthetic Fallback
# -------------------------------------------------------------------------
def load_spectrum(
    filepath: str | Path,
    wn_min: float = 850.0,
    wn_max: float = 1350.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a two-column ATR-FTIR CSV spectrum (wavenumber, absorbance).
    Automatically handles optional header rows, trims to [wn_min, wn_max],
    and returns arrays sorted in ascending wavenumber order.
    """
    filepath = Path(filepath)
    try:
        df = pd.read_csv(filepath, header=None)
        wn = pd.to_numeric(df.iloc[:, 0], errors="coerce")
        ab = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        valid = wn.notna() & ab.notna()
        wn_arr = wn[valid].to_numpy(dtype=float)
        ab_arr = ab[valid].to_numpy(dtype=float)
    except Exception as exc:
        raise ValueError(f"Could not parse spectrum file '{filepath}': {exc}") from exc

    order = np.argsort(wn_arr)
    wn_arr, ab_arr = wn_arr[order], ab_arr[order]
    mask = (wn_arr >= wn_min) & (wn_arr <= wn_max)
    return wn_arr[mask], ab_arr[mask]


def _gaussian(x: np.ndarray, amp: float, mu: float, sigma: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _generate_demo_dataset(
    standard_conc: float = 0.25,
    n_scans: int = 40,
    dt_sec: float = 16.0,
    seed: int = 2026,
) -> Tuple[np.ndarray, Dict[str, Dict], List[Tuple[float, np.ndarray, np.ndarray]]]:
    """
    Generate a physically realistic synthetic ATR-FTIR dataset for testing
    the notebook before real experimental CSVs are placed in `data/`.
    Uses representative S-O stretching bands (850-1350 cm^-1) and an exact
    reversible second-order kinetic trajectory (K_eq ~ 6.5).
    """
    rng = np.random.default_rng(seed)
    wn_grid = np.linspace(850.0, 1350.0, 501)

    # Pure 0.25 M reference band shapes (approximate aqueous S-O stretches)
    pure_bands = {
        "Tetra": (
            _gaussian(wn_grid, 0.22, 1020.0, 14.0)
            + _gaussian(wn_grid, 0.31, 1225.0, 18.0)
        ),
        "Sulfite": (
            _gaussian(wn_grid, 0.26, 932.0, 16.0)
            + _gaussian(wn_grid, 0.14, 965.0, 15.0)
        ),
        "STS": (
            _gaussian(wn_grid, 0.20, 998.0, 13.0)
            + _gaussian(wn_grid, 0.34, 1120.0, 15.0)
        ),
        "Tri": (
            _gaussian(wn_grid, 0.21, 1042.0, 14.0)
            + _gaussian(wn_grid, 0.29, 1210.0, 17.0)
        ),
    }

    ref_library: Dict[str, Dict] = {}
    for sp in SPECIES_ORDER:
        y_ref = pure_bands[sp] + rng.normal(0.0, 0.0006, size=len(wn_grid))
        ref_library[sp] = {
            "label": SPECIES_LABELS[sp],
            "wn": wn_grid.copy(),
            "y": y_ref,
            "conc_M": standard_conc,
        }

    # Simulate reversible 2nd-order kinetics: A + B <==> C + D
    c0 = 0.125  # 20 uL + 20 uL equimolar mix of 0.25 M stocks -> 0.125 M each
    kf_true = 0.038   # M^-1 s^-1
    Keq_true = 6.5
    kb_true = kf_true / Keq_true

    times_s = np.arange(n_scans) * dt_sec
    sol = solve_ivp(
        lambda t, y: [kf_true * (c0 - y[0]) ** 2 - kb_true * y[0] ** 2],
        (0.0, times_s[-1]),
        [0.0],
        t_eval=times_s,
        rtol=1e-9,
        atol=1e-11,
    )
    x_t = sol.y[0]

    # Small mixing artifact on scan 0-1 (common in manual ATR pipetting)
    x_norm = (wn_grid - wn_grid.mean()) / (wn_grid.max() - wn_grid.min())
    rxn_spectra = []
    for i, t_s in enumerate(times_s):
        mix_factor = 0.86 if i == 0 else (0.96 if i == 1 else 1.0)
        c_tetra = max((c0 - x_t[i]) * mix_factor, 0.0)
        c_sulfite = max((c0 - x_t[i]) * mix_factor, 0.0)
        c_sts = x_t[i] * mix_factor
        c_tri = x_t[i] * mix_factor

        y_mix = (
            (c_tetra / standard_conc) * pure_bands["Tetra"]
            + (c_sulfite / standard_conc) * pure_bands["Sulfite"]
            + (c_sts / standard_conc) * pure_bands["STS"]
            + (c_tri / standard_conc) * pure_bands["Tri"]
        )
        # Slow ATR baseline drift over time + detector noise
        drift = (0.015 + 0.0005 * i) + 0.012 * x_norm + 0.018 * (x_norm ** 2)
        y_obs = y_mix + drift + rng.normal(0.0, 0.0012, size=len(wn_grid))
        rxn_spectra.append((float(t_s), wn_grid.copy(), y_obs))

    return wn_grid, ref_library, rxn_spectra


def load_dataset(
    data_dir: str | Path = "data",
    ref_files: Optional[Dict[str, str]] = None,
    rxn_pattern: str = "*Rxn2*.csv",
    standard_conc: float = 0.25,
    dt_sec: float = 16.0,
    wn_min: float = 850.0,
    wn_max: float = 1350.0,
    allow_demo_fallback: bool = True,
) -> Tuple[np.ndarray, Dict[str, Dict], List[Tuple[float, np.ndarray, np.ndarray]]]:
    """
    Load reference standard CSVs and time-resolved reaction CSVs from `data_dir`.

    Parameters
    ----------
    data_dir : str or Path
        Folder containing your experimental CSV files.
    ref_files : dict, optional
        Explicit mapping e.g. {"Tetra": "Tetra_0.25M.csv", "Sulfite": "Sulfite_0.25M.csv", ...}.
        If omitted, the loader auto-detects standard CSVs by filename keywords.
    rxn_pattern : str
        Glob pattern matching time-resolved reaction scans (default: '*Rxn2*.csv').
    standard_conc : float
        Concentration of reference standards in mol/L (default: 0.25 M).
    dt_sec : float
        Time interval between consecutive ATR-FTIR scans in seconds (default: 16.0 s).
    allow_demo_fallback : bool
        If True and no CSVs are found, loads a synthetic ATR-FTIR dataset so the
        notebook can be tested immediately.

    Returns
    -------
    wn_grid : np.ndarray
        Common wavenumber axis (cm^-1).
    ref_library : dict
        Dictionary keyed by species short name ('Tetra', 'Sulfite', 'STS', 'Tri').
    rxn_spectra : list of (time_sec, wn, absorbance)
        Ordered list of time-resolved reaction scans.
    """
    data_path = Path(data_dir)
    rxn_paths = sorted(data_path.glob(rxn_pattern)) if data_path.exists() else []

    if not rxn_paths:
        if allow_demo_fallback:
            print(
                f"[DEMO MODE] No reaction CSVs matching '{rxn_pattern}' found in '{data_path}'.\n"
                "Loaded synthetic ATR-FTIR dataset so you can test the full workflow immediately.\n"
                "Upload your real CSVs to `data/` and re-run this cell to analyze experimental data."
            )
            return _generate_demo_dataset(standard_conc=standard_conc, dt_sec=dt_sec)
        raise FileNotFoundError(f"No reaction CSVs matching '{rxn_pattern}' found in '{data_path}'.")

    # Locate reference files either explicitly or by keyword
    all_csvs = sorted(p for p in data_path.glob("*.csv") if p not in rxn_paths)
    keyword_map = {
        "Tetra":   ["tetra", "s4o6"],
        "Sulfite": ["sulfite", "so3"],
        "STS":     ["thio", "sts", "s2o3"],
        "Tri":     ["tri", "s3o6"],
    }

    resolved_refs: Dict[str, Path] = {}
    if ref_files:
        for sp, fname in ref_files.items():
            resolved_refs[sp] = data_path / fname
    else:
        for sp, kws in keyword_map.items():
            for p in all_csvs:
                low = p.name.lower()
                if any(k in low for k in kws) and p not in resolved_refs.values():
                    resolved_refs[sp] = p
                    break

    if not resolved_refs:
        raise FileNotFoundError(
            f"Found {len(rxn_paths)} reaction scans in '{data_path}', but could not auto-detect "
            "reference standard CSVs. Pass `ref_files={'Tetra': '...', ...}` explicitly."
        )

    # Use the first reaction scan's wavenumber grid as the master axis
    wn_grid, _ = load_spectrum(rxn_paths[0], wn_min=wn_min, wn_max=wn_max)

    ref_library: Dict[str, Dict] = {}
    for sp in SPECIES_ORDER:
        if sp not in resolved_refs:
            continue
        wn_r, y_r = load_spectrum(resolved_refs[sp], wn_min=wn_min, wn_max=wn_max)
        y_interp = np.interp(wn_grid, wn_r, y_r)
        ref_library[sp] = {
            "label": SPECIES_LABELS[sp],
            "wn": wn_grid.copy(),
            "y": y_interp,
            "conc_M": standard_conc,
        }

    rxn_spectra: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for idx, p in enumerate(rxn_paths):
        wn_i, y_i = load_spectrum(p, wn_min=wn_min, wn_max=wn_max)
        rxn_spectra.append((idx * dt_sec, wn_i, y_i))

    print(
        f"[EXPERIMENTAL DATA LOADED] {len(rxn_spectra)} reaction scans and "
        f"{len(ref_library)} reference standards ({list(ref_library.keys())}) from '{data_path}'."
    )
    return wn_grid, ref_library, rxn_spectra


# -------------------------------------------------------------------------
# Part 1: Preprocessing (Baselines, Smoothing, Peak Fitting)
# -------------------------------------------------------------------------
def make_messy_spectrum(
    wn: np.ndarray,
    y_clean: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Add synthetic cubic baseline drift and detector noise for baseline testing."""
    rng = np.random.default_rng(seed)
    x_norm = (wn - wn.mean()) / (wn.max() - wn.min())
    drift = 0.04 + 0.05 * x_norm + 0.08 * (x_norm ** 2) - 0.03 * (x_norm ** 3)
    return y_clean + drift + rng.normal(0.0, 0.0025, size=len(wn))


def baseline_poly(
    wn: np.ndarray,
    y: np.ndarray,
    anchor_regions: Sequence[Tuple[float, float]],
    degree: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a polynomial baseline strictly through user-specified peak-free anchor intervals."""
    mask = np.zeros(len(wn), dtype=bool)
    for lo, hi in anchor_regions:
        mask |= (wn >= min(lo, hi)) & (wn <= max(lo, hi))
    if mask.sum() <= degree:
        raise ValueError("Not enough points inside `anchor_regions` for the chosen polynomial degree.")
    coeffs = np.polyfit(wn[mask], y[mask], deg=degree)
    return np.polyval(coeffs, wn), mask


def baseline_asls(
    y: np.ndarray,
    lam: float = 1e6,
    p: float = 0.005,
    niter: int = 15,
) -> np.ndarray:
    """
    Asymmetric Least Squares (AsLS) baseline estimation (Eilers & Boelens, 2005).
    `lam` controls smoothness (typically 1e2 - 1e8); `p` controls asymmetry (0.001 - 0.1).
    """
    L = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(L, L - 2), format="csc")
    D_term = lam * (D @ D.T)
    w = np.ones(L)
    z = np.zeros(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L, format="csc")
        z = spsolve(W + D_term, w * y)
        w = p * (y > z) + (1.0 - p) * (y <= z)
    return np.asarray(z, dtype=float)


def smooth_gaussian(y: np.ndarray, sigma: float) -> np.ndarray:
    """Apply 1D Gaussian smoothing (sigma=0 returns the unsmoothed spectrum)."""
    return y.copy() if sigma <= 0 else gaussian_filter1d(y, sigma=sigma)


def fit_single_gaussian(
    wn: np.ndarray,
    y: np.ndarray,
    fit_min: float,
    fit_max: float,
    center_guess: float,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Fit a single Gaussian band inside [fit_min, fit_max]."""
    mask = (wn >= fit_min) & (wn <= fit_max)
    wn_sub, y_sub = wn[mask], y[mask]
    p0 = [float(np.max(y_sub)), center_guess, 15.0]
    bounds = ([0.0, fit_min, 1.0], [np.inf, fit_max, 150.0])
    popt, _ = curve_fit(_gaussian, wn_sub, y_sub, p0=p0, bounds=bounds)
    area = float(popt[0] * popt[2] * np.sqrt(2.0 * np.pi))
    fit_curve = _gaussian(wn, *popt)
    return popt, area, fit_curve


# -------------------------------------------------------------------------
# Part 2: Spectral Deconvolution (Classical Least Squares / NNLS)
# -------------------------------------------------------------------------
def _prepare_reference_matrix(
    wn_grid: np.ndarray,
    ref_library: Dict[str, Dict],
    baseline_method: str = "asls",
    lam: float = 1e6,
    p: float = 0.005,
    anchor_regions: Optional[Sequence[Tuple[float, float]]] = None,
    poly_degree: int = 2,
) -> Tuple[List[str], np.ndarray]:
    """Baseline-correct all pure standards identically and stack into columns."""
    species = list(ref_library.keys())
    cols = []
    for sp in species:
        y_ref = np.interp(wn_grid, ref_library[sp]["wn"], ref_library[sp]["y"])
        if baseline_method == "asls":
            b_ref = baseline_asls(y_ref, lam=lam, p=p)
        elif baseline_method == "poly":
            anchors = anchor_regions or [(850, 890), (1300, 1350)]
            b_ref, _ = baseline_poly(wn_grid, y_ref, anchors, degree=poly_degree)
        else:
            b_ref = np.zeros_like(y_ref)
        cols.append(y_ref - b_ref)
    return species, np.column_stack(cols)


def unmix_spectrum(
    wn_rxn: np.ndarray,
    y_rxn: np.ndarray,
    ref_library: Dict[str, Dict],
    wn_grid: Optional[np.ndarray] = None,
    baseline_method: str = "asls",
    lam: float = 1e6,
    p: float = 0.005,
    anchor_regions: Optional[Sequence[Tuple[float, float]]] = None,
    poly_degree: int = 2,
    non_negative: bool = True,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, float]:
    """
    Deconvolve a mixture ATR-FTIR spectrum into linear weights of the pure
    reference standards over the full wavenumber window.

    Returns
    -------
    weights : dict
        Fractional spectral weight of each reference standard (multiply by
        standard concentration to obtain molarity).
    y_corr : np.ndarray
        Baseline-corrected measured spectrum on `wn_grid`.
    y_fit : np.ndarray
        Reconstructed linear-combination spectrum.
    rmse : float
        Root-mean-square residual of the spectral fit.
    """
    if wn_grid is None:
        first_sp = next(iter(ref_library))
        wn_grid = ref_library[first_sp]["wn"]

    y_interp = np.interp(wn_grid, wn_rxn, y_rxn)
    if baseline_method == "asls":
        base = baseline_asls(y_interp, lam=lam, p=p)
    elif baseline_method == "poly":
        anchors = anchor_regions or [(850, 890), (1300, 1350)]
        base, _ = baseline_poly(wn_grid, y_interp, anchors, degree=poly_degree)
    else:
        base = np.zeros_like(y_interp)
    y_corr = y_interp - base

    species, ref_matrix = _prepare_reference_matrix(
        wn_grid,
        ref_library,
        baseline_method=baseline_method,
        lam=lam,
        p=p,
        anchor_regions=anchor_regions,
        poly_degree=poly_degree,
    )

    if non_negative:
        w_vec, _ = nnls(ref_matrix, y_corr)
    else:
        w_vec, _, _, _ = np.linalg.lstsq(ref_matrix, y_corr, rcond=None)

    y_fit = ref_matrix @ w_vec
    rmse = float(np.sqrt(np.mean((y_corr - y_fit) ** 2)))
    weights = {sp: float(w) for sp, w in zip(species, w_vec)}
    return weights, y_corr, y_fit, rmse


# -------------------------------------------------------------------------
# Part 3: EquimolarAvg (2) Exact Normalization & Kinetics Pipeline
# -------------------------------------------------------------------------
def build_equimolar_avg2_table(
    raw_df: pd.DataFrame,
    dt_sec: float = 16.0,
    c_std_sts: float = 0.5,
    c_std_sulfite: float = 0.5,
    c_std_tetra: float = 0.25,
    c_std_tri: float = 0.25,
    c_target_sts: float = 0.25,
    norm_sulfite: float = 1.0,
    c_init_tetra: float = 0.5,
    c_target_tri: float = 0.25,
    c_synth_init: float = 0.25,
    avogadro: float = AVOGADRO,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Reproduce the exact column calculations of the `EquimolarAvg (2)` tab in
    `24-0123_Tetra_Sulfite_Rxn.xlsx`.

    Accepts `raw_df` containing either:
      - Raw spectral weights: `STS_w`, `Sulfite_w`, `Tetra_w`, `Tri_w`
        (e.g., from `unmix_spectrum`), OR
      - Pre-averaged columns from the workbook (`STS_M_raw`, `Sulfite_M_raw`,
        `Tri_M_raw`, plus `Tetra_w`).

    Returns
    -------
    out_df : pd.DataFrame
        Full table matching columns A–Y of `EquimolarAvg (2)`.
    norm_factors : dict
        Row-27 normalization factors (`STS`, `Sulfite`, `Tetra`, `Tri`).
    """
    n = len(raw_df)
    scan_num = np.arange(1, n + 1, dtype=int)
    time_s = scan_num * float(dt_sec)
    rxn_time_min = (time_s - time_s[0]) / 60.0

    # Raw spectral weights (Columns D–G)
    w_sts = raw_df["STS_w"].to_numpy(dtype=float) if "STS_w" in raw_df else np.full(n, np.nan)
    w_sulf = raw_df["Sulfite_w"].to_numpy(dtype=float) if "Sulfite_w" in raw_df else np.full(n, np.nan)
    w_tetra = raw_df["Tetra_w"].to_numpy(dtype=float) if "Tetra_w" in raw_df else np.full(n, np.nan)
    w_tri = raw_df["Tri_w"].to_numpy(dtype=float) if "Tri_w" in raw_df else np.full(n, np.nan)

    # Raw molarities (Columns L–O)
    # Equimolar (1)-(4) baseline-subtract STS & Tri at scan 1;
    # EquimolarAvg (2) baseline-subtracts Tetra at the final scan: =(F_i - $F$25)*0.25
    if "STS_M_raw" in raw_df:
        sts_raw = raw_df["STS_M_raw"].to_numpy(dtype=float)
    else:
        sts_raw = (w_sts - w_sts[0]) * c_std_sts

    if "Sulfite_M_raw" in raw_df:
        sulf_raw = raw_df["Sulfite_M_raw"].to_numpy(dtype=float)
    else:
        sulf_raw = w_sulf * c_std_sulfite

    if "Tetra_w" in raw_df:
        tetra_raw = (w_tetra - w_tetra[-1]) * c_std_tetra
    else:
        t_tmp = raw_df["Tetra_M_raw"].to_numpy(dtype=float)
        tetra_raw = t_tmp - t_tmp[-1]

    if "Tri_M_raw" in raw_df:
        tri_raw = raw_df["Tri_M_raw"].to_numpy(dtype=float)
    else:
        tri_raw = (w_tri - w_tri[0]) * c_std_tri

    # Normalization factors (Row 27: L27, M27, N27, O27)
    norm_sts = float(c_target_sts / sts_raw[-1])
    norm_sulf = float(norm_sulfite)
    norm_tetra = float(c_init_tetra / tetra_raw[0])
    norm_tri = float(c_target_tri / tri_raw[-1])

    norm_factors = {
        "STS": norm_sts,
        "Sulfite": norm_sulf,
        "Tetra": norm_tetra,
        "Tri": norm_tri,
    }

    # Normalized molarities (Columns P–S)
    sts_norm = sts_raw * norm_sts
    sulf_norm = sulf_raw * norm_sulf
    tetra_norm = tetra_raw * norm_tetra
    tri_norm = tri_raw * norm_tri

    # Number densities in molec/cm^3 (Columns T–W): =M * 6.022E+23 / 1000
    molec_factor = avogadro / 1000.0
    sts_molec = sts_norm * molec_factor
    sulf_molec = sulf_norm * molec_factor
    tetra_molec = tetra_norm * molec_factor
    tri_molec = tri_norm * molec_factor

    # Synthetic Decay (Column Y): =0.25 - P
    synth_decay = c_synth_init - sts_norm

    out_df = pd.DataFrame({
        "Scan #": scan_num,
        "Time (s)": time_s,
        "Reaction Time (min)": rxn_time_min,
        "STS 0.25 M": w_sts,
        "Sulfite 0.25 M": w_sulf,
        "Tetra 0.25 M": w_tetra,
        "Tri 0.125 M": w_tri,
        "water.0": raw_df["water.0"].to_numpy(dtype=float) if "water.0" in raw_df else np.nan,
        "res1": raw_df["res1"].to_numpy(dtype=float) if "res1" in raw_df else (
            raw_df["RMSE"].to_numpy(dtype=float) if "RMSE" in raw_df else np.nan
        ),
        "res2": raw_df["res2"].to_numpy(dtype=float) if "res2" in raw_df else np.nan,
        "res3": raw_df["res3"].to_numpy(dtype=float) if "res3" in raw_df else np.nan,
        "STS_raw (M)": sts_raw,
        "Sulfite_raw (M)": sulf_raw,
        "Tetra_raw (M)": tetra_raw,
        "Tri_raw (M)": tri_raw,
        "STS (M)": sts_norm,
        "Sulfite (M)": sulf_norm,
        "Tetra (M)": tetra_norm,
        "Tri (M)": tri_norm,
        "STS (molec/cm3)": sts_molec,
        "Sulfite(molec/cm3)": sulf_molec,
        "Tetra(molec/cm3)": tetra_molec,
        "Tri (molec/cm3)": tri_molec,
        "Synth Decay": synth_decay,
    })

    return out_df, norm_factors


def load_equimolar_avg2_from_excel(
    filepath: str | Path = "24-0123_Tetra_Sulfite_Rxn.xlsx",
    sheet_name: str = "EquimolarAvg (2)",
    n_scans: int = 24,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Read the raw averaged inputs from `EquimolarAvg (2)` and pass them through
    `build_equimolar_avg2_table` to verify exact numerical parity with Excel.
    """
    df_xls = pd.read_excel(filepath, sheet_name=sheet_name, nrows=n_scans)
    raw_df = pd.DataFrame({
        "STS_w": df_xls["STS 0.25 M"],
        "Sulfite_w": df_xls["Sulfite 0.25 M"],
        "Tetra_w": df_xls["Tetra 0.25 M"],
        "Tri_w": df_xls["Tri 0.125 M"],
        "water.0": df_xls["water.0"],
        "res1": df_xls["res1"],
        "res2": df_xls["res2"],
        "res3": df_xls["res3"],
        "STS_M_raw": df_xls["STS (M)"],
        "Sulfite_M_raw": df_xls["Sulfite (M)"],
        "Tri_M_raw": df_xls["Tri (M)"],
    })
    return build_equimolar_avg2_table(raw_df)


def fit_equimolar_avg2_kinetics(
    df: pd.DataFrame,
    start_scan: int = 1,
    end_scan: Optional[int] = None,
    c_init_M: float = 0.25,
    avogadro: float = AVOGADRO,
    fit_method: str = "excel_exp",
    k_1st_min_override: Optional[float] = None,
) -> Dict[str, float | np.ndarray]:
    """
    Reproduce the kinetics summary block (Rows 31–33) of `EquimolarAvg (2)`:
      - Fits 1st-order decay to `Synth Decay` vs. `Reaction Time (min)`
        (excluding non-positive `Synth Decay` points, e.g., final scan = 0).
      - `k 1st order (1/s)`       = k_1st_min / 60
      - `[]i (molec/cm3)`         = c_init_M * 6.022e23 / 1000
      - `k 2nd order (cm3/molec/s)` = k_1st_s / conc_i_molec_cm3

    Parameters
    ----------
    fit_method : {'excel_exp', 'nonlinear_exp'}
        'excel_exp' matches Excel's exponential trendline (OLS on ln(y) vs. t).
        'nonlinear_exp' fits y = A * exp(k * t) via nonlinear least squares.
    k_1st_min_override : float, optional
        Pass -0.107 to replicate the exact hardcoded M31 cell in EquimolarAvg (2).
    """
    if end_scan is None:
        end_scan = int(df["Scan #"].max())

    sub = df[(df["Scan #"] >= start_scan) & (df["Scan #"] <= end_scan)].copy()
    t_min = sub["Reaction Time (min)"].to_numpy(dtype=float)
    y_val = sub["Synth Decay"].to_numpy(dtype=float)

    # Excel exponential trendlines ignore y <= 0 (such as Scan 24 where Synth Decay = 0)
    pos = y_val > 0
    t_fit = t_min[pos]
    y_fit_obs = y_val[pos]

    if len(t_fit) < 2:
        raise ValueError("Need at least 2 scans with positive `Synth Decay` to fit.")

    if fit_method == "excel_exp":
        ln_y = np.log(y_fit_obs)
        slope_min, intercept = np.polyfit(t_fit, ln_y, 1)
        A_fit = float(np.exp(intercept))
        k_1st_min = float(slope_min)
        r2 = float(np.corrcoef(t_fit, ln_y)[0, 1] ** 2)
    elif fit_method == "nonlinear_exp":
        def _exp_decay(t, A, k):
            return A * np.exp(k * t)

        popt, _ = curve_fit(_exp_decay, t_fit, y_fit_obs, p0=[float(y_fit_obs[0]), -0.5])
        A_fit, k_1st_min = float(popt[0]), float(popt[1])
        y_hat = _exp_decay(t_fit, A_fit, k_1st_min)
        ss_res = float(np.sum((y_fit_obs - y_hat) ** 2))
        ss_tot = float(np.sum((y_fit_obs - np.mean(y_fit_obs)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    else:
        raise ValueError("`fit_method` must be 'excel_exp' or 'nonlinear_exp'.")

    if k_1st_min_override is not None:
        k_1st_min = float(k_1st_min_override)

    # Exact Row 31–33 Excel formulas
    k_1st_s = k_1st_min / 60.0                          # M31: =k_1st_min / 60  (1/s)
    conc_i_molec_cm3 = c_init_M * avogadro / 1000.0     # M32: =0.25*6.022E+23/1000 (molec/cm3)
    k_2nd_cm3_molec_s = k_1st_s / conc_i_molec_cm3      # M33: =M31/M32 (cm3/molec/s)

    t_curve = np.linspace(float(t_min.min()), float(t_min.max()), 200)
    y_curve = A_fit * np.exp(k_1st_min * t_curve)

    return {
        "t_min": t_fit,
        "y_obs": y_fit_obs,
        "t_curve": t_curve,
        "y_curve": y_curve,
        "A_fit": A_fit,
        "k_1st_min": k_1st_min,
        "k_1st_s": k_1st_s,
        "conc_i_M": float(c_init_M),
        "conc_i_molec_cm3": conc_i_molec_cm3,
        "k_2nd_cm3_molec_s": k_2nd_cm3_molec_s,
        "r2": r2,
    }


def kinetics_summary_table(kin_res: Dict) -> pd.DataFrame:
    """Format Rows 31–33 of `EquimolarAvg (2)` as a clean display DataFrame."""
    return pd.DataFrame([
        {"Parameter": "k 1st order", "Value": kin_res["k_1st_s"],           "Units": "1/s"},
        {"Parameter": "[]i",         "Value": kin_res["conc_i_molec_cm3"],  "Units": "molec/cm3"},
        {"Parameter": "k 2nd order", "Value": kin_res["k_2nd_cm3_molec_s"], "Units": "cm3/molec/s"},
    ])


# -------------------------------------------------------------------------
# Plotting Helpers Matching `EquimolarAvg (2)` Charts 0 & 1
# -------------------------------------------------------------------------
def plot_equimolar_avg2_kinetics(df: pd.DataFrame, kin_res: Dict) -> None:
    """
    Reproduce the two scatter charts from `EquimolarAvg (2)`:
      - Left (Chart 0):  Normalized concentrations in molec/cm^3 vs. Reaction Time (min)
      - Right (Chart 1): Synth Decay (0.25 - STS_norm) vs. Reaction Time (min) + exp fit
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    t_min = df["Reaction Time (min)"]
    series_map = [
        ("Sulfite(molec/cm3)", "Sulfite", SPECIES_COLORS["Sulfite"]),
        ("Tri (molec/cm3)",    "Tri",     SPECIES_COLORS["Tri"]),
        ("STS (molec/cm3)",    "STS",     SPECIES_COLORS["STS"]),
        ("Tetra(molec/cm3)",   "Tetra",   SPECIES_COLORS["Tetra"]),
    ]
    for col, label, color in series_map:
        ax1.plot(t_min, df[col], "o", ms=5, color=color, label=label)

    ax1.set_title("EquimolarAvg (2): Concentrations (molec/cm³)")
    ax1.set_xlabel("Reaction Time (min)")
    ax1.set_ylabel("Concentration (molec/cm³)")
    ax1.legend(frameon=True)
    ax1.grid(alpha=0.3)

    # Chart 1: Synth Decay vs. Reaction Time (min)
    ax2.plot(t_min, df["Synth Decay"], "o", color="#1f77b4", ms=5, label="Synth Decay (0.25 - STS)")
    ax2.plot(
        kin_res["t_curve"],
        kin_res["y_curve"],
        "r--",
        lw=2.0,
        label=(
            f"y = {kin_res['A_fit']:.4f} exp({kin_res['k_1st_min']:.4f} t)\n"
            f"R² = {kin_res['r2']:.4f}"
        ),
    )
    info_text = (
        f"k 1st order = {kin_res['k_1st_s']:.4e} 1/s\n"
        f"[]i = {kin_res['conc_i_molec_cm3']:.4e} molec/cm³\n"
        f"k 2nd order = {kin_res['k_2nd_cm3_molec_s']:.4e} cm³/molec/s"
    )
    ax2.text(
        0.97, 0.55, info_text,
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f9f9f9", edgecolor="gray"),
    )
    ax2.set_title("EquimolarAvg (2): Synth Decay")
    ax2.set_xlabel("Reaction Time (min)")
    ax2.set_ylabel("Synth Decay (M)")
    ax2.legend(fontsize=8.5, loc="upper right")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# -------------------------------------------------------------------------
# Excel Export Matching `EquimolarAvg (2)` Exact Layout & Live Formulas
# -------------------------------------------------------------------------
def export_equimolar_avg2_excel(
    df: pd.DataFrame,
    kin_res: Dict,
    filename: str = "Sulfur_Kinetics_EquimolarAvg2.xlsx",
    sheet_name: str = "EquimolarAvg (2)",
    dt_sec: float = 16.0,
    c_std_tetra: float = 0.25,
    c_target_sts: float = 0.25,
    norm_sulfite: float = 1.0,
    c_init_tetra: float = 0.5,
    c_target_tri: float = 0.25,
    c_synth_init: float = 0.25,
) -> Path:
    """
    Export an `.xlsx` workbook matching the exact columns (A–Y), live Excel
    formulas, Row 27 `Norm` block, and Rows 31–33 kinetics summary of
    `EquimolarAvg (2)`.
    """
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name

    # Row 1 headers matching EquimolarAvg (2) columns A–Y (X left blank)
    headers = {
        "A": "Scan #",
        "B": "Time (s)",
        "C": "Reaction Time (min)",
        "D": "STS 0.25 M",
        "E": "Sulfite 0.25 M",
        "F": "Tetra 0.25 M",
        "G": "Tri 0.125 M",
        "H": "water.0",
        "I": "res1",
        "J": "res2",
        "K": "res3",
        "L": "STS (M)",
        "M": "Sulfite (M)",
        "N": "Tetra (M)",
        "O": "Tri (M)",
        "P": "STS (M)",
        "Q": "Sulfite (M)",
        "R": "Tetra (M)",
        "S": "Tri (M)",
        "T": "STS (molec/cm3)",
        "U": "Sulfite(molec/cm3)",
        "V": "Tetra(molec/cm3)",
        "W": "Tri (molec/cm3)",
        "Y": "Synth Decay",
    }
    for col_letter, title in headers.items():
        ws[f"{col_letter}1"] = title

    n = len(df)
    last_row = n + 1        # Row 25 when n = 24
    norm_row = last_row + 2 # Row 27 when n = 24
    k_row = norm_row + 4    # Row 31 when n = 24

    for idx in range(n):
        r = idx + 2
        row = df.iloc[idx]
        ws[f"A{r}"] = int(row["Scan #"])
        ws[f"B{r}"] = f"=A{r}*{dt_sec:g}"
        ws[f"C{r}"] = f"=(B{r}-$B$2)/60"

        for col_letter, df_col in [
            ("D", "STS 0.25 M"), ("E", "Sulfite 0.25 M"),
            ("F", "Tetra 0.25 M"), ("G", "Tri 0.125 M"),
            ("H", "water.0"), ("I", "res1"), ("J", "res2"), ("K", "res3"),
            ("L", "STS_raw (M)"), ("M", "Sulfite_raw (M)"), ("O", "Tri_raw (M)"),
        ]:
            val = row[df_col]
            ws[f"{col_letter}{r}"] = None if pd.isna(val) else float(val)

        # Live formulas matching EquimolarAvg (2)
        ws[f"N{r}"] = f"=(F{r}-$F${last_row})*{c_std_tetra:g}"
        ws[f"P{r}"] = f"=L{r}*L${norm_row}"
        ws[f"Q{r}"] = f"=M{r}*M${norm_row}"
        ws[f"R{r}"] = f"=N{r}*N${norm_row}"
        ws[f"S{r}"] = f"=O{r}*O${norm_row}"
        ws[f"T{r}"] = f"=P{r}*6.022E+23/1000"
        ws[f"U{r}"] = f"=Q{r}*6.022E+23/1000"
        ws[f"V{r}"] = f"=R{r}*6.022E+23/1000"
        ws[f"W{r}"] = f"=S{r}*6.022E+23/1000"
        ws[f"Y{r}"] = f"={c_synth_init:g}-P{r}"

    # Row 27: Norm factors
    ws[f"C{norm_row}"] = "Norm"
    ws[f"L{norm_row}"] = f"={c_target_sts:g}/L{last_row}"
    ws[f"M{norm_row}"] = norm_sulfite
    ws[f"N{norm_row}"] = f"={c_init_tetra:g}/N2"
    ws[f"O{norm_row}"] = f"={c_target_tri:g}/O{last_row}"

    # Rows 31–33: Kinetics summary block
    ws[f"L{k_row}"]     = "k 1st order"
    ws[f"M{k_row}"]     = f"={kin_res['k_1st_min']}/60"
    ws[f"N{k_row}"]     = "1/s"

    ws[f"L{k_row + 1}"] = "[]i"
    ws[f"M{k_row + 1}"] = f"={kin_res['conc_i_M']:g}*6.022E+23/1000"
    ws[f"N{k_row + 1}"] = "molec/cm3"

    ws[f"L{k_row + 2}"] = "k 2nd order"
    ws[f"M{k_row + 2}"] = f"=M{k_row}/M{k_row + 1}"
    ws[f"N{k_row + 2}"] = "cm3/molec/s"

    ws.freeze_panes = "A2"
    out_path = Path(filename)
    wb.save(out_path)
    print(f"Exported EquimolarAvg (2)-format workbook: {out_path.resolve()}")
    return out_path

# -------------------------------------------------------------------------
# Publication-Quality Plotting Helpers
# -------------------------------------------------------------------------
def plot_reference_spectra(ref_library: Dict[str, Dict]) -> None:
    """Plot all pure reference spectra on a standard inverted-wavenumber IR axis."""
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for sp, info in ref_library.items():
        ax.plot(
            info["wn"],
            info["y"],
            linewidth=2.0,
            color=SPECIES_COLORS.get(sp, None),
            label=f"{info['label']} ({info['conc_M']:.2f} M)",
        )
    ax.set_title("Pure Sulfur Oxyanion ATR-FTIR Reference Standards")
    ax.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax.set_ylabel("Absorbance (a.u.)")
    ax.invert_xaxis()
    ax.legend(frameon=True)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_baseline_comparison(
    wn: np.ndarray,
    y_messy: np.ndarray,
    base_poly: np.ndarray,
    anchor_mask: np.ndarray,
    base_asls: np.ndarray,
    poly_degree: int,
    lam: float,
    p: float,
    y_true: Optional[np.ndarray] = None,
) -> None:
    """Side-by-side comparison of estimated baselines and corrected spectra."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    ax1.plot(wn, y_messy, color="gray", alpha=0.8, label="Raw Spectrum + Drift")
    ax1.scatter(wn[anchor_mask], y_messy[anchor_mask], s=12, color="tab:orange", alpha=0.5, label="Poly Anchors")
    ax1.plot(wn, base_poly, "--", color="tab:orange", lw=2, label=f"Polynomial (deg={poly_degree})")
    ax1.plot(wn, base_asls, "-", color="tab:blue", lw=2, label=f"AsLS (lam={lam:.0e}, p={p})")
    ax1.set_title("Estimated Baselines")
    ax1.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax1.set_ylabel("Absorbance (a.u.)")
    ax1.invert_xaxis()
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.3)

    if y_true is not None:
        ax2.plot(wn, y_true, ":", color="black", lw=1.6, label="True Drift-Free Spectrum")
    ax2.plot(wn, y_messy - base_poly, "--", color="tab:orange", lw=1.8, label=f"Poly Corrected (deg={poly_degree})")
    ax2.plot(wn, y_messy - base_asls, "-", color="tab:blue", lw=1.8, label="AsLS Corrected")
    ax2.axhline(0, color="black", lw=0.8, ls=":")
    ax2.set_title("Baseline-Subtracted Spectra")
    ax2.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax2.set_ylabel("Corrected Absorbance (a.u.)")
    ax2.invert_xaxis()
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_smoothing_diagnostics(
    wn: np.ndarray,
    y_corr: np.ndarray,
    sigmas: Sequence[float],
    fit_min: float = 1065.0,
    fit_max: float = 1175.0,
    center_guess: float = 1120.0,
) -> pd.DataFrame:
    """
    Evaluate how Gaussian smoothing alters peak height, FWHM, and integrated
    area; plot overlaid peaks alongside an unsmoothed Gaussian band fit.
    """
    mask = (wn >= fit_min) & (wn <= fit_max)
    wn_z = wn[mask]
    rows = []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for s in sigmas:
        y_s = smooth_gaussian(y_corr, sigma=s)
        y_z = y_s[mask]
        height = float(np.max(y_z))
        above_half = wn_z[y_z >= height / 2.0]
        fwhm = float(above_half[-1] - above_half[0]) if len(above_half) > 1 else np.nan
        area = integrate_trapz(y_z, wn_z)

        rows.append({
            "Sigma (pts)": s,
            "Peak Height (a.u.)": round(height, 4),
            "FWHM (cm^-1)": round(fwhm, 2),
            "Integrated Area": round(area, 4),
        })
        ax1.plot(wn_z, y_z, lw=2.0, label=f"sigma = {s}")

    ax1.set_title("Effect of Gaussian Smoothing on Band Shape")
    ax1.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax1.set_ylabel("Baseline-Corrected Absorbance")
    ax1.invert_xaxis()
    ax1.legend()
    ax1.grid(alpha=0.3)

    popt, area_g, fit_curve = fit_single_gaussian(wn, y_corr, fit_min, fit_max, center_guess)
    ax2.plot(wn_z, y_corr[mask], "o", ms=3, alpha=0.55, label="Unsmoothed Data")
    ax2.plot(wn_z, fit_curve[mask], "k-", lw=2, label=f"Gaussian Fit (center={popt[1]:.1f}, area={area_g:.3f})")
    ax2.plot(wn_z, y_corr[mask] - fit_curve[mask], "r:", lw=1.4, label="Residual")
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_title("Single-Peak Gaussian Fit (Unsmoothed)")
    ax2.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax2.invert_xaxis()
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
    return pd.DataFrame(rows)


def plot_unmix_diagnostics(
    wn_grid: np.ndarray,
    panels: Sequence[Dict],
) -> None:
    """
    Plot measured spectrum, CLS linear reconstruction, and fit residuals
    across selected timepoints (e.g. Start, Middle, End).
    """
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, item in zip(axes, panels):
        y_corr, y_fit = item["y_corr"], item["y_fit"]
        ax.plot(wn_grid, y_corr, color="black", lw=2.0, label="Measured")
        ax.plot(wn_grid, y_fit, "--", color="tab:red", lw=1.8, label="Linear Fit")
        ax.plot(wn_grid, y_corr - y_fit, ":", color="tab:gray", lw=1.3, label=f"Residual (RMSE={item['rmse']:.4f})")
        ax.set_title(f"{item['label']} | Scan {item['scan']:02d} (t={item['time_min']:.2f} min)")
        ax.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Baseline-Corrected Absorbance")
    plt.tight_layout()
    plt.show()


def plot_kinetics_profiles(df: pd.DataFrame) -> None:
    """Plot species concentrations, Total Sulfur mass balance, and reaction quotient Q(t)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))

    for sp in SPECIES_ORDER:
        col = f"{sp}_M"
        if col in df.columns:
            ax1.plot(df["Time_min"], df[col], "o-", ms=4, lw=1.8, color=SPECIES_COLORS[sp], label=SPECIES_LABELS[sp])

    if "Total_S_M" in df.columns:
        ax1.plot(df["Time_min"], df["Total_S_M"], "k--", lw=1.6, label="Total Sulfur Mass Balance")

    ax1.set_title("Time-Resolved Species Concentrations & Sulfur Mass Balance")
    ax1.set_xlabel("Reaction Time (min)")
    ax1.set_ylabel("Concentration (M)")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.3)

    if "Q_rxn" in df.columns and df["Q_rxn"].notna().any():
        ax2.plot(
            df["Time_min"],
            df["Q_rxn"],
            "s-",
            ms=4,
            color="#d62728",
            lw=1.8,
            label="Reaction Quotient Q(t)",
        )
        keq_est = float(df["Q_rxn"].dropna().tail(5).median())
        ax2.axhline(keq_est, color="black", ls="--", lw=1.2, label=f"Plateau Median (~{keq_est:.2f})")
        ax2.legend(fontsize=9)
    else:
        ax2.text(
            0.5, 0.5,
            "Complete TODO 2 to compute\nReaction Quotient Q(t)",
            ha="center", va="center", transform=ax2.transAxes,
            fontsize=11, color="dimgray",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f4f4f4", edgecolor="gray"),
        )
    ax2.set_title("Approach to Chemical Equilibrium: Reaction Quotient Q(t)")
    ax2.set_xlabel("Reaction Time (min)")
    ax2.set_ylabel("Reaction Quotient Q")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_rate_fits(
    df: pd.DataFrame,
    lin_res: Dict,
    rev_res: Optional[Dict] = None,
    species_col: str = "Tetra_M",
) -> None:
    """Compare 1st-order linearization, 2nd-order linearization, and full reversible 2nd-order fit."""
    ncols = 3 if rev_res is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.4))

    t_all = df["Time_s"].to_numpy(dtype=float)
    c_all = np.clip(df[species_col].to_numpy(dtype=float), 1e-6, None)
    t_sel, c_sel = lin_res["t"], lin_res["c"]

    # Panel 1: 1st-order test
    axes[0].plot(t_all, np.log(c_all), "o", color="lightgray", ms=4, label="All Scans")
    axes[0].plot(t_sel, np.log(c_sel), "o", color="tab:blue", ms=5, label="Fit Window")
    axes[0].plot(
        t_sel,
        lin_res["slope_1st"] * t_sel + lin_res["intercept_1st"],
        "r--",
        lw=2,
        label=f"k1={lin_res['k1_s']:.4f} s^-1 (R^2={lin_res['r2_1st']:.3f})",
    )
    axes[0].set_title("1st-Order Test: ln([S4O6 2-]) vs. t")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("ln([S4O6 2-] / M)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Panel 2: 2nd-order early-time test
    axes[1].plot(t_all, 1.0 / c_all, "s", color="lightgray", ms=4, label="All Scans")
    axes[1].plot(t_sel, 1.0 / c_sel, "s", color="tab:orange", ms=5, label="Fit Window")
    axes[1].plot(
        t_sel,
        lin_res["slope_2nd"] * t_sel + lin_res["intercept_2nd"],
        "r--",
        lw=2,
        label=f"kf={lin_res['kf_Ms']:.4f} M^-1 s^-1 (R^2={lin_res['r2_2nd']:.3f})",
    )
    axes[1].set_title("2nd-Order Early-Time Test: 1/[S4O6 2-] vs. t")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("1 / [S4O6 2-] (M^-1)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Panel 3: Full reversible nonlinear fit
    if rev_res is not None:
        axes[2].plot(t_all, c_all, "o", color="lightgray", ms=4, label="Excluded Scan(s)")
        axes[2].plot(rev_res["t"], rev_res["c_obs"], "o", color="tab:green", ms=5, label="Fitted Data")
        axes[2].plot(
            rev_res["t"],
            rev_res["c_pred"],
            "k-",
            lw=2.2,
            label=f"Reversible Fit (kf={rev_res['kf_Ms']:.4f}, kb={rev_res['kb_Ms']:.4f}, R^2={rev_res['r2']:.4f})",
        )
        axes[2].set_title("Full Reversible 2nd-Order ODE Fit")
        axes[2].set_xlabel("Time (s)")
        axes[2].set_ylabel("[S4O6 2-] (M)")
        axes[2].legend(fontsize=7.8)
        axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# -------------------------------------------------------------------------
# Excel Companion Export
# -------------------------------------------------------------------------
def export_to_excel(
    df: pd.DataFrame,
    filename: str = "Sulfur_Kinetics_Output.xlsx",
    sheet_name: str = "Equimolar_Kinetics",
) -> Path:
    """
    Export the Python-computed concentration table to a clean, styled Excel
    workbook so students can inspect numbers or cross-check formulas in Excel.
    """
    out_path = Path(filename)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)
        ws = writer.sheets[sheet_name]
        ws.freeze_panes = "A2"
        for col_cells in ws.columns:
            max_len = max(len(str(c.value or "")) for c in col_cells)
            ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 4, 22)
    print(f"Exported Excel companion file: {out_path.resolve()}")
    return out_path
