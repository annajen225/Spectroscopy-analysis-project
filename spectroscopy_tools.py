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
# Part 3: Kinetics Fitting (Linearizations & Full Reversible 2nd-Order ODE)
# -------------------------------------------------------------------------
def fit_linear_kinetics(
    df: pd.DataFrame,
    start_scan: int,
    end_scan: int,
    species_col: str = "Tetra_M",
) -> Dict[str, float | np.ndarray]:
    """
    Fit 1st-order (ln[A] vs t) and irreversible 2nd-order (1/[A] vs t) linear
    models across scans [start_scan, end_scan].
    """
    if end_scan <= start_scan + 1:
        raise ValueError("Choose `end_scan` at least 2 scans higher than `start_scan`.")

    sub = df.iloc[start_scan : end_scan + 1]
    t = sub["Time_s"].to_numpy(dtype=float)
    c = np.clip(sub[species_col].to_numpy(dtype=float), 1e-6, None)

    m1, b1 = np.polyfit(t, np.log(c), 1)
    r2_1 = float(np.corrcoef(t, np.log(c))[0, 1] ** 2)

    m2, b2 = np.polyfit(t, 1.0 / c, 1)
    r2_2 = float(np.corrcoef(t, 1.0 / c)[0, 1] ** 2)

    return {
        "t": t,
        "c": c,
        "slope_1st": float(m1),
        "intercept_1st": float(b1),
        "k1_s": float(-m1),
        "r2_1st": r2_1,
        "slope_2nd": float(m2),
        "intercept_2nd": float(b2),
        "kf_Ms": float(m2),
        "kf_mol_cm3_s": float(m2 * 1000.0 / AVOGADRO),
        "r2_2nd": r2_2,
    }


def fit_reversible_kinetics(
    df: pd.DataFrame,
    species_col: str = "Tetra_M",
    start_scan: int = 1,
) -> Dict[str, float | np.ndarray]:
    """
    Fit the full equimolar reversible second-order rate law across the entire
    reaction trajectory (scans >= start_scan):

        d[A]/dt = -kf * [A]^2 + kb * (C0 - [A])^2

    Returns fitted C0, kf, kb, implied K_eq = kf / kb, standard errors, R^2,
    and predicted trajectory.
    """
    sub = df.iloc[start_scan:].copy()
    t_data = sub["Time_s"].to_numpy(dtype=float)
    c_data = sub[species_col].to_numpy(dtype=float)
    t0 = t_data[0]

    def _model(t_eval: np.ndarray, c0_eff: float, kf: float, kb: float, x_init: float) -> np.ndarray:
        def rhs(_t, y):
            a = y[0]
            prod = max(c0_eff - a, 0.0)
            return [-kf * a * a + kb * prod * prod]

        sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), [c0_eff - x_init], t_eval=t_eval, rtol=1e-7, atol=1e-9)
        return sol.y[0]

    c0_guess = float(np.max(c_data)) * 1.02
    p0 = [c0_guess, 0.03, 0.005, 0.002]
    bounds = ([0.01, 1e-5, 1e-6, 0.0], [1.0, 10.0, 10.0, c0_guess * 0.5])

    popt, pcov = curve_fit(_model, t_data, c_data, p0=p0, bounds=bounds, maxfev=8000)
    perr = np.sqrt(np.diag(pcov))
    c_pred = _model(t_data, *popt)

    ss_res = float(np.sum((c_data - c_pred) ** 2))
    ss_tot = float(np.sum((c_data - np.mean(c_data)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    c0_fit, kf_fit, kb_fit, _ = popt
    return {
        "t": t_data,
        "c_obs": c_data,
        "c_pred": c_pred,
        "C0_M": float(c0_fit),
        "kf_Ms": float(kf_fit),
        "kf_se": float(perr[1]),
        "kb_Ms": float(kb_fit),
        "kb_se": float(perr[2]),
        "Keq_fit": float(kf_fit / kb_fit),
        "kf_mol_cm3_s": float(kf_fit * 1000.0 / AVOGADRO),
        "kb_mol_cm3_s": float(kb_fit * 1000.0 / AVOGADRO),
        "r2": float(r2),
        "t0": float(t0),
    }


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
