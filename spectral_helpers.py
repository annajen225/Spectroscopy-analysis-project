"""
spectral_helpers.py
===================
Helper functions for ATR-FTIR Spectral Analysis & Reaction Kinetics Assignment.
Reaction: S4O6^2- (Tetra) + SO3^2- (Sulfite) <-> S2O3^2- (STS) + S3O6^2- (Tri)

Students do NOT need to edit or open this file, though it is fully documented
if you want to inspect the underlying numerical methods.
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit, nnls

# Standard plot styling for clear, publication-ready figures
plt.rcParams.update({
    "figure.dpi": 110,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

SPECIES_COLORS = {
    "STS": "#1f77b4",      # Blue  (S2O3^2-)
    "Sulfite": "#ff7f0e",  # Orange (SO3^2-)
    "Tetra": "#2ca02c",    # Green (S4O6^2-)
    "Tri": "#d62728",      # Red   (S3O6^2-)
}

SPECIES_LABELS = {
    "STS": r"Thiosulfate ($\mathrm{S_2O_3^{2-}}$)",
    "Sulfite": r"Sulfite ($\mathrm{SO_3^{2-}}$)",
    "Tetra": r"Tetrathionate ($\mathrm{S_4O_6^{2-}}$)",
    "Tri": r"Trithionate ($\mathrm{S_3O_6^{2-}}$)",
}

# Sulfur atoms per molecule for mass balance
SULFUR_STOICH = {
    "STS": 2,
    "Sulfite": 1,
    "Tetra": 4,
    "Tri": 3,
}


# =============================================================================
# 1. DATA LOADING & ALIGNMENT
# =============================================================================

def load_spectrum_csv(filepath, wn_min=None, wn_max=None):
    """
    Load a two-column ATR-FTIR CSV file (wavenumber, absorbance).
    Automatically handles files with or without a header row and sorts by
    ascending wavenumber.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    wn_min, wn_max : float, optional
        Wavenumber window (cm^-1) to crop the spectrum.

    Returns
    -------
    wavenumber : np.ndarray
    absorbance : np.ndarray
    """
    # Peek at first row to see if it is a header
    df_test = pd.read_csv(filepath, nrows=2, header=None)
    try:
        float(df_test.iloc[0, 0])
        df = pd.read_csv(filepath, header=None)
    except ValueError:
        df = pd.read_csv(filepath)

    # Use first two numeric columns
    wn = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy()
    ab = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy()
    valid = ~(np.isnan(wn) | np.isnan(ab))
    wn, ab = wn[valid], ab[valid]

    # Sort ascending by wavenumber for consistent interpolation/math
    order = np.argsort(wn)
    wn, ab = wn[order], ab[order]

    if wn_min is not None:
        mask = wn >= wn_min
        wn, ab = wn[mask], ab[mask]
    if wn_max is not None:
        mask = wn <= wn_max
        wn, ab = wn[mask], ab[mask]

    return wn, ab


def align_spectrum(wn_src, ab_src, wn_target):
    """Interpolate a spectrum onto a common target wavenumber grid."""
    return np.interp(wn_target, wn_src, ab_src)


def load_reference_library(ref_file_map, wn_min=None, wn_max=None):
    """
    Load all 4 reference spectra and interpolate them onto a shared wavenumber grid.

    Parameters
    ----------
    ref_file_map : dict
        Mapping like {'STS': 'DATASET/STS.csv', 'Sulfite': ..., 'Tetra': ..., 'Tri': ...}
    wn_min, wn_max : float, optional
        Wavenumber range (cm^-1) for analysis.

    Returns
    -------
    wn_grid : np.ndarray
    ref_spectra : dict of {species_name: np.ndarray}
    """
    wn_grid = None
    ref_spectra = {}
    for name, path in ref_file_map.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Reference file for '{name}' not found at: {path}\n"
                "Check your DATASET/ folder and REF_FILES dictionary."
            )
        wn, ab = load_spectrum_csv(path, wn_min=wn_min, wn_max=wn_max)
        if wn_grid is None:
            wn_grid = wn
            ref_spectra[name] = ab
        else:
            ref_spectra[name] = align_spectrum(wn, ab, wn_grid)
    return wn_grid, ref_spectra


def list_reaction_files(dataset_dir="DATASET", pattern="*[0-9][0-9]*.csv", exclude_files=None):
    """
    Return a sorted list of reaction CSV files inside DATASET/,
    excluding any reference files.
    """
    exclude_set = set(os.path.abspath(p) for p in (exclude_files or []))
    candidates = sorted(glob.glob(os.path.join(dataset_dir, pattern)))
    rxn_files = [p for p in candidates if os.path.abspath(p) not in exclude_set]
    return rxn_files


# =============================================================================
# 2. BASELINE CORRECTION (ALS vs. POLYNOMIAL)
# =============================================================================

def baseline_als(y, lam=1e5, p=0.01, niter=15):
    """
    Asymmetric Least Squares (ALS) baseline estimation (Eilers & Boelens, 2005).

    Parameters
    ----------
    y : np.ndarray
        1D absorbance array.
    lam : float
        Smoothness parameter (larger = stiffer/smoother baseline; typical: 1e3 to 1e7).
    p : float
        Asymmetry parameter (smaller = pushes baseline beneath peaks; typical: 0.001 to 0.05).
    niter : int
        Number of reweighting iterations.

    Returns
    -------
    baseline : np.ndarray
    """
    L = len(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
    D = lam * D.dot(D.transpose())
    w = np.ones(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + D
        z = spsolve(Z.tocsc(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def baseline_polynomial(x, y, degree=2, anchor_regions=None):
    """
    Polynomial baseline estimation.

    Parameters
    ----------
    x : np.ndarray
        Wavenumber array.
    y : np.ndarray
        Absorbance array.
    degree : int
        Degree of polynomial (e.g., 1 = linear, 2 = quadratic, 3 = cubic).
    anchor_regions : list of (low, high) tuples, optional
        Wavenumber windows known to be baseline (no peaks). If None, fits
        all points (which demonstrates how peaks pull a naive polynomial upward!).

    Returns
    -------
    baseline : np.ndarray
    """
    if anchor_regions is not None and len(anchor_regions) > 0:
        mask = np.zeros_like(x, dtype=bool)
        for lo, hi in anchor_regions:
            mask |= (x >= lo) & (x <= hi)
        if np.sum(mask) <= degree:
            raise ValueError("Not enough points in anchor_regions for the chosen polynomial degree.")
        coeffs = np.polyfit(x[mask], y[mask], degree)
    else:
        coeffs = np.polyfit(x, y, degree)
    return np.polyval(coeffs, x)


def compare_baselines_plot(wn, y_raw, base_als, base_poly, title="Baseline Correction Comparison: ALS vs. Polynomial"):
    """
    Create a very clear 2-panel comparison plot:
      Top panel: Raw spectrum with ALS and Polynomial baselines overlaid.
      Bottom panel: Baseline-subtracted spectra from both methods.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)

    # Top: Raw + Baselines
    axes[0].plot(wn, y_raw, color="black", lw=1.6, label="Raw Spectrum")
    axes[0].plot(wn, base_als, color="#1f77b4", lw=2.0, ls="--", label="ALS Baseline")
    axes[0].plot(wn, base_poly, color="#d62728", lw=2.0, ls=":", label="Polynomial Baseline")
    axes[0].set_ylabel("Absorbance (a.u.)")
    axes[0].set_title(title, fontweight="bold")
    axes[0].legend(frameon=True)

    # Bottom: Corrected spectra
    corr_als = y_raw - base_als
    corr_poly = y_raw - base_poly
    axes[1].axhline(0, color="gray", lw=1.0, ls="-")
    axes[1].plot(wn, corr_als, color="#1f77b4", lw=1.8, label="ALS-Corrected")
    axes[1].plot(wn, corr_poly, color="#d62728", lw=1.8, alpha=0.85, label="Polynomial-Corrected")
    axes[1].set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    axes[1].set_ylabel("Corrected Absorbance (a.u.)")
    axes[1].set_title("Resulting Baseline-Subtracted Spectra", fontweight="bold")
    axes[1].legend(frameon=True)

    # Standard FTIR convention: high wavenumber on the left
    axes[1].invert_xaxis()
    plt.tight_layout()
    plt.show()
    return corr_als, corr_poly


# =============================================================================
# 3. GAUSSIAN SMOOTHING & MULTI-GAUSSIAN PEAK FITTING
# =============================================================================

def smooth_gaussian(y, sigma=2.0):
    """Apply a 1D Gaussian smoothing filter (standard in FTIR preprocessing)."""
    return gaussian_filter1d(y, sigma=sigma)


def multi_gaussian(x, *params):
    """
    Sum of N Gaussian peaks:
    params = [amp1, center1, sigma1, amp2, center2, sigma2, ...]
    """
    y = np.zeros_like(x, dtype=float)
    for i in range(0, len(params), 3):
        amp, ctr, wid = params[i], params[i + 1], params[i + 2]
        y += amp * np.exp(-0.5 * ((x - ctr) / wid) ** 2)
    return y


def fit_gaussian_peaks(wn, y, initial_guesses, maxfev=20000):
    """
    Fit a sum of Gaussian peaks to a spectrum using non-linear least squares.

    Parameters
    ----------
    wn : np.ndarray
        Wavenumber array.
    y : np.ndarray
        Baseline-corrected absorbance array.
    initial_guesses : list of tuples
        [(amplitude, center_cm-1, width_sigma), ...] for each peak.

    Returns
    -------
    y_fit : np.ndarray
        Total fitted spectrum.
    components : list of np.ndarray
        Individual Gaussian peak curves.
    peak_table : pd.DataFrame
        Table of fitted Amplitude, Center (cm^-1), Sigma, FWHM (cm^-1), and Peak Area.
    """
    p0 = []
    lower = []
    upper = []
    wn_lo, wn_hi = float(np.min(wn)), float(np.max(wn))
    for amp, ctr, wid in initial_guesses:
        p0.extend([amp, ctr, wid])
        lower.extend([0.0, wn_lo, 1.0])
        upper.extend([np.inf, wn_hi, 200.0])

    popt, pcov = curve_fit(multi_gaussian, wn, y, p0=p0, bounds=(lower, upper), maxfev=maxfev)
    y_fit = multi_gaussian(wn, *popt)

    components = []
    rows = []
    for idx in range(0, len(popt), 3):
        amp, ctr, wid = popt[idx], popt[idx + 1], popt[idx + 2]
        comp = amp * np.exp(-0.5 * ((wn - ctr) / wid) ** 2)
        components.append(comp)
        fwhm = 2.35482 * wid
        area = amp * wid * np.sqrt(2 * np.pi)
        rows.append({
            "Peak #": idx // 3 + 1,
            "Center (cm^-1)": round(ctr, 2),
            "Amplitude (a.u.)": round(amp, 5),
            "Sigma (cm^-1)": round(wid, 2),
            "FWHM (cm^-1)": round(fwhm, 2),
            "Area (a.u.*cm^-1)": round(area, 4),
        })

    return y_fit, components, pd.DataFrame(rows)


def plot_gaussian_fit(wn, y_data, y_fit, components, title="Gaussian Peak Deconvolution"):
    """Plot spectrum, total Gaussian fit, individual peaks, and residuals."""
    residuals = y_data - y_fit
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.plot(wn, y_data, color="black", lw=1.6, label="Experimental (Smoothed)")
    ax1.plot(wn, y_fit, color="#d62728", lw=2.0, ls="--", label="Total Gaussian Fit")
    for i, comp in enumerate(components, start=1):
        ax1.fill_between(wn, 0, comp, alpha=0.25, label=f"Peak {i}")
    ax1.set_ylabel("Absorbance (a.u.)")
    ax1.set_title(title, fontweight="bold")
    ax1.legend(frameon=True, ncol=2)

    ax2.axhline(0, color="gray", lw=1.0)
    ax2.plot(wn, residuals, color="#555555", lw=1.2)
    ax2.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax2.set_ylabel("Residual")
    ax2.invert_xaxis()

    plt.tight_layout()
    plt.show()


# =============================================================================
# 4. SPECTRAL DECONVOLUTION (CLASSICAL LEAST SQUARES) & CONCENTRATIONS
# =============================================================================

def deconvolve_spectrum(y_sample, ref_spectra, species_order=("STS", "Sulfite", "Tetra", "Tri"),
                        include_offset=True, non_negative=False):
    """
    Perform Classical Least Squares (CLS) linear combination fitting:
        y_sample ≈ sum_i (w_i * ref_i) [+ constant_offset]

    Matches the spectral deconvolution approach behind the Equimolar (2) Excel tab.

    Parameters
    ----------
    y_sample : np.ndarray
        Measured reaction spectrum (on the same wavenumber grid as ref_spectra).
    ref_spectra : dict
        {species_name: np.ndarray} reference spectra.
    species_order : tuple of str
        Order of species columns in the design matrix.
    include_offset : bool
        If True, includes a constant baseline offset term (recommended).
    non_negative : bool
        If True, constrains weights >= 0 (NNLS). If False, uses unconstrained OLS
        (matching standard Excel/software linear regression, where small negative
        weights at t=0 reflect noise/baseline mismatch).

    Returns
    -------
    result : dict
        Contains 'weights' (dict), 'y_fit', 'residuals', 'ssr', 'rmse', 'mae'.
    """
    cols = [ref_spectra[sp] for sp in species_order]
    if include_offset:
        cols.append(np.ones_like(y_sample))
    X = np.column_stack(cols)

    if non_negative:
        coeffs, _ = nnls(X, y_sample)
    else:
        coeffs, _, _, _ = np.linalg.lstsq(X, y_sample, rcond=None)

    y_fit = X @ coeffs
    residuals = y_sample - y_fit
    ssr = float(np.sum(residuals ** 2))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))

    weights = {sp: float(coeffs[i]) for i, sp in enumerate(species_order)}
    if include_offset:
        weights["offset"] = float(coeffs[-1])

    return {
        "weights": weights,
        "y_fit": y_fit,
        "residuals": residuals,
        "ssr": ssr,
        "rmse": rmse,
        "mae": mae,
    }


def weights_to_concentrations(weights, ref_concs, tri_t0_weight=0.0):
    """
    Convert spectral fit weights to molar concentrations (M), matching Equimolar (2):
      [STS]     = w_STS     * C_ref_STS
      [Sulfite] = w_Sulfite * C_ref_Sulfite
      [Tetra]   = w_Tetra   * C_ref_Tetra
      [Tri]     = (w_Tri - w_Tri_t0) * C_ref_Tri
    """
    concs = {}
    for sp, c_ref in ref_concs.items():
        if sp == "Tri":
            concs[sp] = (weights[sp] - tri_t0_weight) * c_ref
        else:
            concs[sp] = weights[sp] * c_ref
    return concs


def compute_sulfur_balance(concs):
    """
    Compute sulfur contribution from each species and Total Sulfur (M),
    matching columns P-T in Equimolar (2):
      Total S = 2*[STS] + 1*[Sulfite] + 4*[Tetra] + 3*[Tri]
    """
    s_dict = {f"S - {sp}": SULFUR_STOICH[sp] * concs[sp] for sp in SULFUR_STOICH}
    s_dict["Total S (M)"] = sum(s_dict.values())
    return s_dict


def plot_deconvolution_fit(wn, y_sample, fit_result, ref_spectra,
                           species_order=("STS", "Sulfite", "Tetra", "Tri"),
                           title="Spectral Deconvolution Fit"):
    """Plot experimental reaction spectrum, CLS fit, weighted components, and residuals."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.plot(wn, y_sample, color="black", lw=1.8, label="Experimental Spectrum")
    ax1.plot(wn, fit_result["y_fit"], color="#444444", lw=1.8, ls="--", label="CLS Total Fit")

    for sp in species_order:
        w = fit_result["weights"][sp]
        ax1.plot(
            wn, w * ref_spectra[sp],
            color=SPECIES_COLORS[sp], lw=1.4, alpha=0.85,
            label=f"{SPECIES_LABELS[sp]} (w={w:.3f})"
        )

    ax1.set_ylabel("Absorbance (a.u.)")
    ax1.set_title(f"{title}  |  RMSE = {fit_result['rmse']:.5f}", fontweight="bold")
    ax1.legend(frameon=True, fontsize=9, ncol=2)

    ax2.axhline(0, color="gray", lw=1.0)
    ax2.plot(wn, fit_result["residuals"], color="#666666", lw=1.2)
    ax2.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax2.set_ylabel("Residual")
    ax2.invert_xaxis()

    plt.tight_layout()
    plt.show()


# =============================================================================
# 5. KINETICS PLOTTING & RATE / EQUILIBRIUM FITTING (K TAB)
# =============================================================================

def plot_concentration_profiles(df, time_col="Reaction Time (min)",
                                title="Equimolar Reaction Kinetics (ATR-FTIR)"):
    """Plot Concentration (M) vs. Time for all 4 species + Total Sulfur balance."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]}
    )

    for sp in ("STS", "Sulfite", "Tetra", "Tri"):
        col = f"{sp} (M)"
        ax1.plot(
            df[time_col], df[col],
            marker="o", markersize=4.5, lw=1.8,
            color=SPECIES_COLORS[sp], label=SPECIES_LABELS[sp]
        )

    ax1.set_ylabel("Concentration (M)")
    ax1.set_title(title, fontweight="bold")
    ax1.legend(frameon=True, ncol=2)

    if "Total S (M)" in df.columns:
        ax2.plot(df[time_col], df["Total S (M)"], marker="s", markersize=4, lw=1.6, color="black", label="Total S (M)")
        mean_s = df["Total S (M)"].mean()
        ax2.axhline(mean_s, color="gray", ls="--", lw=1.2, label=f"Mean = {mean_s:.3f} M")
        ax2.set_ylabel("Total S (M)")
        ax2.set_xlabel(time_col)
        ax2.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    plt.show()


def fit_exponential_kinetics(t_min, conc, mode="decay"):
    """
    Fit a pseudo-first-order exponential approach to equilibrium:
      decay  (reactant): C(t) = C_eq + (C_0 - C_eq) * exp(-k_f * t)
      growth (product) : C(t) = C_eq * (1 - exp(-k_f * t)) + C_0_offset

    Returns
    -------
    params : dict with 'k_min' (1/min), 'k_sec' (1/s), 'C_eq', 'C_0', 'r_squared'
    c_fit : np.ndarray
    """
    t = np.asarray(t_min, dtype=float)
    c = np.asarray(conc, dtype=float)

    if mode == "decay":
        def model(t_, c_eq, delta_c, k_):
            return c_eq + delta_c * np.exp(-k_ * t_)
        p0 = [c[-1], max(c[0] - c[-1], 0.01), 0.5]
        bounds = ([-0.1, 0.0, 0.0], [2.0, 2.0, 20.0])
    else:
        def model(t_, c_eq, delta_c, k_):
            return c_eq - delta_c * np.exp(-k_ * t_)
        p0 = [c[-1], max(c[-1] - c[0], 0.01), 0.5]
        bounds = ([-0.1, 0.0, 0.0], [2.0, 2.0, 20.0])

    popt, _ = curve_fit(model, t, c, p0=p0, bounds=bounds, maxfev=10000)
    c_fit = model(t, *popt)

    ss_res = np.sum((c - c_fit) ** 2)
    ss_tot = np.sum((c - np.mean(c)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    k_min = float(popt[2])
    return {
        "k_min": k_min,
        "k_sec": k_min / 60.0,
        "C_eq": float(popt[0]),
        "delta_C": float(popt[1]),
        "r_squared": float(r2),
    }, c_fit
