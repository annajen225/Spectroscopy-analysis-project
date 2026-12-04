"""
atr_ftir_helpers.py
-------------------
Backend helper functions for the Graduate ATR-FTIR Disproportionation Kinetics Lab:
    S4O6^2- (Tetra) + SO3^2- (Sulfite)  <->  S2O3^2- (STS) + S3O6^2- (Tri)

Students import this module and call its functions without needing to write
low-level numerical optimization, sparse-matrix algebra, or matplotlib boilerplate.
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

# Consistent publication-style plotting defaults
plt.rcParams.update({
    "figure.dpi": 110,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

SPECIES_STYLES = {
    "Tetra":   {"label": r"Tetrathionate ($\mathrm{S_4O_6^{2-}}$)", "color": "#1f77b4", "marker": "o"},
    "Sulfite": {"label": r"Sulfite ($\mathrm{SO_3^{2-}}$)",         "color": "#ff7f0e", "marker": "s"},
    "STS":     {"label": r"Thiosulfate ($\mathrm{S_2O_3^{2-}}$)",   "color": "#2ca02c", "marker": "^"},
    "Tri":     {"label": r"Trithionate ($\mathrm{S_3O_6^{2-}}$)",   "color": "#d62728", "marker": "D"},
}

AVOGADRO = 6.022e23
M_TO_MOLEC_CM3 = AVOGADRO / 1000.0  # 1 L = 1000 cm^3


# =============================================================================
# 1. DATA LOADING & PREPROCESSING
# =============================================================================

def load_spectrum(filepath):
    """
    Load a 2-column ATR-FTIR CSV file (Wavenumber [cm^-1], Absorbance [a.u.]).
    Handles files with or without headers and sorts by ascending wavenumber.
    """
    # Detect whether the first row is a header
    with open(filepath, "r", encoding="utf-8-sig") as f:
        first_line = f.readline().strip()
    first_token = first_line.replace(",", " ").split()[0]
    try:
        float(first_token)
        header = None
    except ValueError:
        header = 0

    df = pd.read_csv(filepath, header=header, sep=None, engine="python")
    wn = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
    ab = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=float)

    mask = np.isfinite(wn) & np.isfinite(ab)
    wn, ab = wn[mask], ab[mask]
    order = np.argsort(wn)
    return wn[order], ab[order]


def crop_spectrum(wn, absorbance, wn_min=850.0, wn_max=1350.0):
    """Crop spectrum to the sulfur-oxygen (S-O) stretching region."""
    mask = (wn >= wn_min) & (wn <= wn_max)
    return wn[mask], absorbance[mask]


def align_to_grid(wn_src, y_src, wn_target):
    """Interpolate a spectrum onto a common wavenumber grid."""
    if len(wn_src) == len(wn_target) and np.allclose(wn_src, wn_target, atol=1e-4):
        return y_src.copy()
    return np.interp(wn_target, wn_src, y_src)


# =============================================================================
# 2. BASELINE CORRECTION: AsLS vs. POLYNOMIAL
# =============================================================================

def baseline_als(y, lam=1e5, p=0.01, niter=10):
    """
    Asymmetric Least Squares (AsLS) baseline estimation (Eilers & Boelens, 2005).

    Parameters
    ----------
    y : array-like
        Raw absorbance spectrum.
    lam : float
        Smoothness parameter (larger = stiffer/smoother baseline; typical 1e3–1e7).
    p : float
        Asymmetry parameter (0 < p < 1; smaller p forces baseline strictly under
        positive peaks; typical 0.001–0.05).
    niter : int
        Number of reweighting iterations.
    """
    y = np.asarray(y, dtype=float)
    L = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(L - 2, L), format="csc")
    D_term = lam * (D.T @ D)
    w = np.ones(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + D_term
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1.0 - p) * (y <= z)
    return z


def baseline_poly(wn, y, degree=3, anchor_regions=None):
    """
    Polynomial baseline fit.

    Parameters
    ----------
    wn : array-like
        Wavenumber axis (cm^-1).
    y : array-like
        Raw absorbance spectrum.
    degree : int
        Polynomial order (e.g., 1=linear, 2=quadratic, 3=cubic, 5=quintic).
    anchor_regions : list of (low, high) tuples, optional
        If provided, fit the polynomial ONLY to points inside these peak-free
        baseline windows. If None, fits globally to the entire spectrum (which
        demonstrates peak-pull bias!).
    """
    wn = np.asarray(wn, dtype=float)
    y = np.asarray(y, dtype=float)
    # Normalize x to [-1, 1] for numerical stability
    x_norm = 2.0 * (wn - wn.min()) / (wn.max() - wn.min()) - 1.0

    if anchor_regions is not None:
        mask = np.zeros_like(wn, dtype=bool)
        for lo, hi in anchor_regions:
            mask |= (wn >= lo) & (wn <= hi)
        if mask.sum() <= degree:
            raise ValueError("Not enough points in anchor_regions for the chosen polynomial degree.")
        coeffs = np.polyfit(x_norm[mask], y[mask], degree)
    else:
        coeffs = np.polyfit(x_norm, y, degree)

    return np.polyval(coeffs, x_norm)


def plot_baseline_comparison(wn, y_raw, base_als, base_poly,
                             poly_degree=3, als_params=(1e5, 0.01),
                             anchor_regions=None, title="Baseline Subtraction Comparison"):
    """
    Clear 2-panel diagnostic figure comparing AsLS and Polynomial baseline subtraction.
    """
    corr_als = y_raw - base_als
    corr_poly = y_raw - base_poly

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)

    # Top panel: Raw spectrum + fitted baselines
    ax1.plot(wn, y_raw, color="black", lw=1.3, label="Raw Spectrum")
    ax1.plot(wn, base_als, color="#1f77b4", lw=2.0, ls="--",
             label=f"AsLS Baseline ($\\lambda$={als_params[0]:.0e}, p={als_params[1]})")
    poly_lbl = f"Polynomial Baseline (deg={poly_degree}" + (", anchored)" if anchor_regions else ", global)")
    ax1.plot(wn, base_poly, color="#d62728", lw=2.0, ls=":", label=poly_lbl)

    if anchor_regions:
        for idx, (lo, hi) in enumerate(anchor_regions):
            ax1.axvspan(lo, hi, color="gray", alpha=0.15,
                        label="Poly Anchor Windows" if idx == 0 else None)

    ax1.set_ylabel("Absorbance (a.u.)")
    ax1.set_title(title, fontweight="bold")
    ax1.legend(loc="best", frameon=True)

    # Bottom panel: Baseline-corrected spectra overlay
    ax2.axhline(0.0, color="gray", lw=1.0, ls="-")
    ax2.plot(wn, corr_als, color="#1f77b4", lw=1.6, label="Corrected: AsLS")
    ax2.plot(wn, corr_poly, color="#d62728", lw=1.6, ls="--", label="Corrected: Polynomial")
    ax2.fill_between(wn, corr_als, corr_poly, color="purple", alpha=0.12,
                     label="Difference (AsLS vs. Poly)")
    ax2.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax2.set_ylabel("Baseline-Corrected Absorbance")
    ax2.set_title("Resulting Baseline-Corrected Spectra (Watch for Negative Dips / Peak Distortion)")
    ax2.legend(loc="best", frameon=True)
    ax2.invert_xaxis()  # Standard IR spectroscopy convention: high -> low cm^-1

    plt.tight_layout()
    plt.show()
    return corr_als, corr_poly


# =============================================================================
# 3. GAUSSIAN SMOOTHING & MULTI-GAUSSIAN PEAK FITTING
# =============================================================================

def smooth_gaussian(y, sigma=2.0):
    """Apply a 1D Gaussian smoothing filter (standard spectral noise reduction)."""
    return gaussian_filter1d(np.asarray(y, dtype=float), sigma=sigma)


def _multi_gaussian(x, *params):
    """Sum of N Gaussians: params = [amp1, center1, sigma1, amp2, center2, sigma2, ...]."""
    y = np.zeros_like(x, dtype=float)
    for i in range(0, len(params), 3):
        amp, cen, sig = params[i], params[i + 1], params[i + 2]
        y += amp * np.exp(-0.5 * ((x - cen) / sig) ** 2)
    return y


def fit_gaussian_peaks(wn, y, center_guesses, width_guess=15.0):
    """
    Fit a sum of Gaussian peaks to a baseline-corrected spectrum.

    Parameters
    ----------
    wn : array-like
        Wavenumber array (cm^-1).
    y : array-like
        Baseline-corrected (and optionally smoothed) absorbance spectrum.
    center_guesses : list of float
        Initial guesses for peak centers in cm^-1 (e.g., [1015, 1125, 1220]).
    width_guess : float
        Initial Gaussian standard deviation guess in cm^-1.

    Returns
    -------
    y_fit : np.ndarray
        Total fitted spectrum.
    components : list of np.ndarray
        Individual Gaussian component curves.
    peak_table : pd.DataFrame
        Summary table with Center (cm^-1), Amplitude, Sigma, FWHM (cm^-1), and Integrated Area.
    """
    wn = np.asarray(wn, dtype=float)
    y = np.asarray(y, dtype=float)

    p0, lower, upper = [], [], []
    for c in center_guesses:
        nearest_idx = np.argmin(np.abs(wn - c))
        amp_guess = max(float(y[nearest_idx]), 0.005)
        p0.extend([amp_guess, float(c), float(width_guess)])
        lower.extend([0.0, float(c) - 35.0, 2.0])
        upper.extend([np.max(y) * 2.5 + 0.1, float(c) + 35.0, 80.0])

    popt, _ = curve_fit(_multi_gaussian, wn, y, p0=p0, bounds=(lower, upper), maxfev=15000)
    y_fit = _multi_gaussian(wn, *popt)

    components = []
    rows = []
    for k in range(len(center_guesses)):
        amp, cen, sig = popt[3 * k : 3 * k + 3]
        fwhm = 2.35482 * sig
        area = amp * sig * np.sqrt(2.0 * np.pi)
        comp = amp * np.exp(-0.5 * ((wn - cen) / sig) ** 2)
        components.append(comp)
        rows.append({
            "Peak #": k + 1,
            "Center (cm^-1)": round(cen, 2),
            "Amplitude (a.u.)": round(amp, 4),
            "Sigma (cm^-1)": round(sig, 2),
            "FWHM (cm^-1)": round(fwhm, 2),
            "Integrated Area": round(area, 4),
        })

    peak_table = pd.DataFrame(rows)
    return y_fit, components, peak_table


def plot_gaussian_fit(wn, y_raw, y_smooth, y_fit, components, title="Gaussian Smoothing & Peak Deconvolution"):
    """Plot raw vs. smoothed spectrum, individual Gaussian peaks, total fit, and residuals."""
    residuals = y_smooth - y_fit
    rmse = np.sqrt(np.mean(residuals ** 2))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(wn, y_raw, color="lightgray", lw=1.2, label="Baseline-Corrected (Unsmoothed)")
    ax1.plot(wn, y_smooth, color="black", lw=1.6, label="Gaussian-Smoothed Data")
    ax1.plot(wn, y_fit, color="#d62728", lw=2.0, ls="--", label=f"Total Gaussian Fit (RMSE={rmse:.4f})")

    for i, comp in enumerate(components):
        ax1.fill_between(wn, 0, comp, alpha=0.22, label=f"Peak {i+1}")

    ax1.set_ylabel("Absorbance (a.u.)")
    ax1.set_title(title, fontweight="bold")
    ax1.legend(loc="best", ncol=2, frameon=True)

    ax2.axhline(0.0, color="gray", lw=1.0)
    ax2.plot(wn, residuals, color="#1f77b4", lw=1.1)
    ax2.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax2.set_ylabel("Residual")
    ax2.invert_xaxis()

    plt.tight_layout()
    plt.show()


# =============================================================================
# 4. SPECTRAL DECONVOLUTION (CLASSICAL LEAST SQUARES — MATCHES EXCEL WEIGHTS)
# =============================================================================

def deconvolve_spectrum_cls(wn, y_rxn, ref_spectra, species_order=("STS", "Sulfite", "Tetra", "Tri"),
                            non_negative=False, include_linear_baseline=False):
    """
    Solve Beer-Lambert Classical Least Squares (CLS):
        y_rxn(wn) ~ sum_i [ weight_i * ref_i(wn) ]

    Matches the regression weights reported in Columns D-G and residuals in
    Columns I-K of 24-0123_Tetra_Sulfite_Rxn.xlsx.

    Returns
    -------
    weights : dict
        {species_name: scaling_weight}
    y_fit : np.ndarray
        Reconstructed spectrum from linear combination of reference spectra.
    metrics : dict
        {"rmse": ..., "max_abs_res": ..., "r2": ...}
    """
    cols = [align_to_grid(ref_spectra[sp][0], ref_spectra[sp][1], wn) for sp in species_order]
    if include_linear_baseline:
        x_norm = np.linspace(-1.0, 1.0, len(wn))
        cols.extend([np.ones_like(wn), x_norm])

    X = np.column_stack(cols)
    y = np.asarray(y_rxn, dtype=float)

    if non_negative and not include_linear_baseline:
        coeffs, _ = nnls(X, y)
    else:
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    y_fit = X @ coeffs
    res = y - y_fit
    ss_res = np.sum(res ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    weights = {sp: float(coeffs[i]) for i, sp in enumerate(species_order)}
    metrics = {
        "rmse": float(np.sqrt(np.mean(res ** 2))),
        "max_abs_res": float(np.max(np.abs(res))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
    }
    return weights, y_fit, metrics


def plot_single_timepoint_fit(wn, y_rxn, y_fit, ref_spectra, weights, time_min, title_prefix=""):
    """Visualize a single reaction scan decomposed into its 4 reference anion contributions."""
    residuals = y_rxn - y_fit
    rmse = np.sqrt(np.mean(residuals ** 2))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(wn, y_rxn, color="black", lw=1.8, label="Measured Reaction Spectrum")
    ax1.plot(wn, y_fit, color="crimson", lw=1.8, ls="--", label=f"CLS Reconstruction (RMSE={rmse:.4f})")

    for sp, w in weights.items():
        ref_y = align_to_grid(ref_spectra[sp][0], ref_spectra[sp][1], wn)
        st = SPECIES_STYLES[sp]
        ax1.fill_between(wn, 0, w * ref_y, color=st["color"], alpha=0.20,
                         label=f"{sp} (weight={w:.3f})")

    ax1.set_ylabel("Absorbance (a.u.)")
    ax1.set_title(f"{title_prefix}Spectral Deconvolution at t = {time_min:.2f} min", fontweight="bold")
    ax1.legend(loc="best", ncol=2, frameon=True)

    ax2.axhline(0.0, color="gray", lw=1.0)
    ax2.plot(wn, residuals, color="#444444", lw=1.1)
    ax2.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax2.set_ylabel("Residual")
    ax2.invert_xaxis()

    plt.tight_layout()
    plt.show()


# =============================================================================
# 5. CONCENTRATION CONVERSION & KINETICS PLOTTING (MATCHES EquimolarAvg (2))
# =============================================================================

def weights_to_concentrations_df(results_df, ref_conc, initial_molarity=0.25,
                                 apply_excel_normalization=True, tetra_init_target=None):
    """
    Convert a DataFrame of scan numbers, times, and CLS weights into concentrations
    matching EquimolarAvg (2) in 24-0123_Tetra_Sulfite_Rxn.xlsx.

    Columns added:
      - {sp}_raw_M  : Offset-adjusted molarity (Cols L-O in Excel)
      - {sp}_M      : Normalized molarity (Cols P-S in Excel)
      - {sp}_molec  : Number density in molec/cm^3 (Cols T-W in Excel)
      - Total_S_M   : Total sulfur atom balance (2*STS + Sulfite + 4*Tetra + 3*Tri)
    """
    df = results_df.copy()
    if tetra_init_target is None:
        tetra_init_target = initial_molarity

    # Step 1: Beer-Lambert scaling + t0 / tend offset correction (Matches Excel Cols L-O)
    w_sts_0 = df["STS_w"].iloc[0]
    w_tri_0 = df["Tri_w"].iloc[0]
    w_tet_end = df["Tetra_w"].iloc[-1]

    df["STS_raw_M"]     = (df["STS_w"] - w_sts_0) * ref_conc["STS"]
    df["Sulfite_raw_M"] = df["Sulfite_w"] * ref_conc["Sulfite"]
    df["Tetra_raw_M"]   = (df["Tetra_w"] - w_tet_end) * ref_conc["Tetra"]
    df["Tri_raw_M"]     = (df["Tri_w"] - w_tri_0) * ref_conc["Tri"]

    # Step 2: Boundary normalization (Matches Excel Row 27 -> Cols P-S)
    if apply_excel_normalization:
        norm_sts   = initial_molarity / df["STS_raw_M"].iloc[-1] if df["STS_raw_M"].iloc[-1] != 0 else 1.0
        norm_sulf  = 1.0  # Sulfite is unscaled in EquimolarAvg (2) cell M27
        norm_tetra = tetra_init_target / df["Tetra_raw_M"].iloc[0] if df["Tetra_raw_M"].iloc[0] != 0 else 1.0
        norm_tri   = initial_molarity / df["Tri_raw_M"].iloc[-1] if df["Tri_raw_M"].iloc[-1] != 0 else 1.0
    else:
        norm_sts = norm_sulf = norm_tetra = norm_tri = 1.0

    df["STS_M"]     = df["STS_raw_M"] * norm_sts
    df["Sulfite_M"] = df["Sulfite_raw_M"] * norm_sulf
    df["Tetra_M"]   = df["Tetra_raw_M"] * norm_tetra
    df["Tri_M"]     = df["Tri_raw_M"] * norm_tri

    # Step 3: Molarity -> molecules / cm^3 (Matches Excel Cols T-W)
    for sp in ("STS", "Sulfite", "Tetra", "Tri"):
        df[f"{sp}_molec"] = df[f"{sp}_M"] * M_TO_MOLEC_CM3

    # Step 4: Total sulfur atom conservation check (Matches Equimolar (1) Cols P-T)
    df["Total_S_M"] = (
        2.0 * df["STS_M"]
        + 1.0 * df["Sulfite_M"]
        + 4.0 * df["Tetra_M"]
        + 3.0 * df["Tri_M"]
    )
    return df


def plot_kinetics_profiles(df, unit="molec", title="Equimolar Tetrathionate + Sulfite Reaction Kinetics"):
    """
    Reproduce the primary Concentration vs. Reaction Time (min) figure from EquimolarAvg (2).
    unit: 'molec' (molecules/cm^3, matching Excel chart) or 'M' (mol/L).
    """
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    suffix = "_molec" if unit == "molec" else "_M"
    ylabel = r"Concentration ($\mathrm{molecules/cm^3}$)" if unit == "molec" else "Concentration (M)"

    for sp in ("Tetra", "Sulfite", "STS", "Tri"):
        st = SPECIES_STYLES[sp]
        ax.plot(df["Time_min"], df[f"{sp}{suffix}"],
                color=st["color"], marker=st["marker"], ms=5.5, lw=1.6, label=st["label"])

    ax.axhline(0.0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Reaction Time (min)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.show()


def fit_kinetics_and_plot(df, species="Tetra", t_max_fit_min=3.0, initial_M=0.25):
    """
    Fit early-time decay of reactant using:
      1) Apparent 1st-order exponential decay: C(t) = C0 * exp(-k1 * t)
      2) Equimolar 2nd-order integrated rate law: 1/C(t) = 1/C0 + k2 * t
    Returns a dictionary of fitted rate constants in both M-based and molec/cm^3 units.
    """
    sub = df[(df["Time_min"] <= t_max_fit_min) & (df[f"{species}_M"] > 0.01)].copy()
    t_sec = sub["Time_min"].to_numpy() * 60.0
    c_M = sub[f"{species}_M"].to_numpy()

    # 1st-order exponential fit
    def exp_decay(t, c0, k1):
        return c0 * np.exp(-k1 * t)

    popt_1, _ = curve_fit(exp_decay, t_sec, c_M, p0=[initial_M, 0.01], bounds=(0, np.inf))
    c0_1, k1_s = popt_1

    # 2nd-order linear fit on 1/[A] vs t (s)
    slope_k2, intercept = np.polyfit(t_sec, 1.0 / c_M, 1)
    k2_M_s = float(slope_k2)
    k2_cm3_s = k2_M_s / M_TO_MOLEC_CM3
    k2_from_k1_cm3_s = k1_s / (initial_M * M_TO_MOLEC_CM3)

    # Diagnostic 2-panel plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    t_fine = np.linspace(0, t_sec.max(), 200)

    ax1.scatter(t_sec / 60.0, c_M, color="#1f77b4", s=45, label="Measured Data")
    ax1.plot(t_fine / 60.0, exp_decay(t_fine, c0_1, k1_s), "r--", lw=2,
             label=f"1st-Order Fit: $k_1$ = {k1_s:.4f} $\\mathrm{{s^{{-1}}}}$")
    ax1.set_xlabel("Reaction Time (min)")
    ax1.set_ylabel(f"[{species}] (M)")
    ax1.set_title("Apparent 1st-Order Decay Fit", fontweight="bold")
    ax1.legend()

    ax2.scatter(t_sec, 1.0 / c_M, color="#2ca02c", s=45, label="1 / [Reactant]")
    ax2.plot(t_fine, intercept + k2_M_s * t_fine, "k--", lw=2,
             label=f"2nd-Order Fit: $k_2$ = {k2_M_s:.4f} $\\mathrm{{M^{{-1}}s^{{-1}}}}$")
    ax2.set_xlabel("Reaction Time (s)")
    ax2.set_ylabel(f"1 / [{species}] ($\\mathrm{{M^{{-1}}}}$)")
    ax2.set_title("Equimolar 2nd-Order Linearized Fit", fontweight="bold")
    ax2.legend()

    plt.tight_layout()
    plt.show()

    return {
        "k1_per_s": float(k1_s),
        "k1_per_min": float(k1_s * 60.0),
        "k2_from_k1_cm3_molec_s": float(k2_from_k1_cm3_s),
        "k2_2nd_order_M_s": float(k2_M_s),
        "k2_2nd_order_cm3_molec_s": float(k2_cm3_s),
    }


# =============================================================================
# 6. SYNTHETIC DEMO DATA GENERATOR (FOR IMMEDIATE TESTING BEFORE UPLOADING CSVs)
# =============================================================================

def generate_demo_dataset(out_dir="demo_data", n_scans=24, scan_interval_sec=16.0, seed=42):
    """
    Generate realistic synthetic ATR-FTIR CSV files mimicking the aqueous sulfur
    oxyanion S-O stretching region (850-1350 cm^-1) and equimolar kinetics from
    EquimolarAvg (2), so the professor can test the notebook out of the box.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    wn = np.linspace(850.0, 1350.0, 501)

    def gauss(c, w, a):
        return a * np.exp(-0.5 * ((wn - c) / w) ** 2)

    # Approximate S-O stretching bands for aqueous sulfur oxyanions at 0.25 M
    refs = {
        "Tetra":   gauss(1018, 12, 0.24) + gauss(1224, 18, 0.30),
        "Sulfite": gauss(932,  26, 0.14) + gauss(970,  22, 0.08),
        "STS":     gauss(996,  11, 0.20) + gauss(1122, 16, 0.28),
        "Tri":     gauss(1042, 13, 0.22) + gauss(1204, 17, 0.26),
    }
    for name, y in refs.items():
        pd.DataFrame({"Wavenumber": wn, "Absorbance": y}).to_csv(
            os.path.join(out_dir, f"ref_{name.lower()}_0.25M_subH2O.csv"), index=False
        )

    # Messy spectrum with broad curved water-libration drift + high-frequency noise
    drift = 0.045 + 0.08 * ((wn - 1100.0) / 250.0) ** 2 - 0.03 * ((wn - 1100.0) / 250.0)
    messy = refs["STS"] + 0.6 * refs["Tetra"] + drift + rng.normal(0, 0.006, size=len(wn))
    pd.DataFrame({"Wavenumber": wn, "Absorbance": messy}).to_csv(
        os.path.join(out_dir, "messy_spectrum_example.csv"), index=False
    )

    # Reversible 2nd-order kinetics (kf ~ 0.045 M^-1 s^-1, Keq ~ 25, C0 = 0.25 M)
    c_tet, c_sul, c_sts, c_tri = 0.25, 0.25, 0.0, 0.0
    kf, kb = 0.055, 0.055 / 25.0
    dt = 0.2
    for scan in range(n_scans):
        t_target = scan * scan_interval_sec
        steps = int(round(scan_interval_sec / dt)) if scan > 0 else 0
        for _ in range(steps):
            rate = kf * c_tet * c_sul - kb * c_sts * c_tri
            c_tet -= rate * dt
            c_sul -= rate * dt
            c_sts += rate * dt
            c_tri += rate * dt

        # Linear combination of 0.25 M refs + mild baseline drift + measurement noise
        y_rxn = (
            (c_tet / 0.25) * refs["Tetra"]
            + (c_sul / 0.25) * refs["Sulfite"]
            + (c_sts / 0.25) * refs["STS"]
            + (c_tri / 0.25) * refs["Tri"]
            + 0.005 * ((wn - 1100.0) / 250.0)
            + rng.normal(0, 0.0025, size=len(wn))
        )
        # =============================================================================
# 7. EXACT MATCH FOR TAB 'Equimolar (2)' AND TAB 'K'
# =============================================================================

def compute_equimolar2_time(scan_num):
    """
    Exact timestamp formula from tab 'Equimolar (2)' (Cols A-C):
      - Scan 0       : Time (s) = 0.0
      - Scan n >= 1  : Time (s) = (n - 1) * 30.0 + 7.5
      - Time (min)   : Time (s) / 60.0
    """
    scan_num = int(scan_num)
    t_sec = 0.0 if scan_num == 0 else (scan_num - 1) * 30.0 + 7.5
    return t_sec, t_sec / 60.0


def deconvolve_spectrum_cls_with_water(
    wn, y_rxn, ref_spectra,
    species_order=("STS", "Sulfite", "Tetra", "Tri"),
    water_ref=None,
    non_negative=False,
    include_linear_baseline=False,
):
    """
    Beer-Lambert CLS matching Cols D-H of 'Equimolar (2)'.
    Pass water_ref=(wn_w, ab_w) if you want to include the 'water.0' column (Col H).
    """
    names = list(species_order)
    cols = [align_to_grid(ref_spectra[sp][0], ref_spectra[sp][1], wn) for sp in species_order]

    if water_ref is not None:
        names.append("Water")
        cols.append(align_to_grid(water_ref[0], water_ref[1], wn))

    if include_linear_baseline:
        x_norm = np.linspace(-1.0, 1.0, len(wn))
        cols.extend([np.ones_like(wn), x_norm])

    X = np.column_stack(cols)
    y = np.asarray(y_rxn, dtype=float)

    if non_negative and not include_linear_baseline:
        coeffs, _ = nnls(X, y)
    else:
        coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    y_fit = X @ coeffs
    res = y - y_fit
    ss_res = np.sum(res ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    weights = {name: float(coeffs[i]) for i, name in enumerate(names)}
    metrics = {
        "res1_ss": float(ss_res / len(res)),           # MSE
        "rmse": float(np.sqrt(np.mean(res ** 2))),     # RMS residual
        "max_abs_res": float(np.max(np.abs(res))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
    }
    return weights, y_fit, metrics


def weights_to_concentrations_equimolar2(results_df, ref_conc):
    """
    Exact concentration and sulfur mass-balance formulas from tab 'Equimolar (2)':
      Col L: STS (M)     = STS_w * ref_conc['STS']
      Col M: Sulfite (M) = Sulfite_w * ref_conc['Sulfite']
      Col N: Tetra (M)   = Tetra_w * ref_conc['Tetra']
      Col O: Tri (M)     = (Tri_w - Tri_w[scan 0]) * ref_conc['Tri']
      Cols P-T: S_STS = 2*STS, S_Sulfite = Sulfite, S_Tetra = 4*Tetra, S_Tri = 3*Tri, Total_S = sum
    """
    df = results_df.copy().reset_index(drop=True)
    tri_w0 = df["Tri_w"].iloc[0]

    # Cols L-O: Direct Beer-Lambert molarity (ONLY Tri has Scan 0 subtracted; no endpoint scaling)
    df["STS_M"]     = df["STS_w"] * ref_conc["STS"]
    df["Sulfite_M"] = df["Sulfite_w"] * ref_conc["Sulfite"]
    df["Tetra_M"]   = df["Tetra_w"] * ref_conc["Tetra"]
    df["Tri_M"]     = (df["Tri_w"] - tri_w0) * ref_conc["Tri"]

    # Cols P-T: Sulfur atom mass balance
    df["S_STS"]     = 2.0 * df["STS_M"]
    df["S_Sulfite"] = 1.0 * df["Sulfite_M"]
    df["S_Tetra"]   = 4.0 * df["Tetra_M"]
    df["S_Tri"]     = 3.0 * df["Tri_M"]
    df["Total_S_M"] = df["S_STS"] + df["S_Sulfite"] + df["S_Tetra"] + df["S_Tri"]

    return df


def analyze_k_tab(
    df,
    eq_scan=14,
    eq_window=None,
    t_max_fit_min=3.5,
    initial_M=0.769 / 306.27 / 0.005,
    kf_min_override=None,
    chang_kf_M_s=0.015,
    chang_kb_M_s=0.0017,
    modeled_kf_s=0.02,
    modeled_kb_s=0.0004,
):
    """
    Reproduce the full calculation table in tab 'K' of 24-0123_Tetra_Sulfite_Rxn.xlsx:
      - Rows 1-2  : Equilibrium K from all 4 measured species at equilibrium
      - Rows 6-7  : Stoichiometric K assuming [Sulfite]=[Tetra] and [Tri]=[STS]
      - Rows 13-14: Initial concentration in M and molec/cm^3
      - Rows 16-19: kf (1/min, 1/s, cm^3 molec^-1 s^-1) and kb = kf / K
      - Rows 21-25: Literature comparison (Chang)
      - Rows 28-31: Modeled parameters (kf, kb, K = kf/kb)

    Parameters
    ----------
    eq_scan : int
        Scan # used for equilibrium (default 14 matches Excel Row 15 of EquimolarAvg / ~6.6 min).
    eq_window : tuple of (scan_start, scan_end), optional
        If provided (e.g., (12, 16)), averages concentrations across that scan range instead of a single scan.
    kf_min_override : float, optional
        If None, fits apparent 1st-order decay kf (1/min) to [Tetra] over t <= t_max_fit_min.
        Pass 1.064 to match the exact hard-coded kf in tab 'K' cell B17.
    """
    # 1) Select equilibrium row(s)
    if eq_window is not None:
        sub_eq = df[(df["Scan"] >= eq_window[0]) & (df["Scan"] <= eq_window[1])]
        c_tet = sub_eq["Tetra_M"].mean()
        c_sul = sub_eq["Sulfite_M"].mean()
        c_sts = sub_eq["STS_M"].mean()
        c_tri = sub_eq["Tri_M"].mean()
    else:
        row_eq = df.loc[df["Scan"] == eq_scan].iloc[0]
        c_tet, c_sul, c_sts, c_tri = (
            row_eq["Tetra_M"], row_eq["Sulfite_M"], row_eq["STS_M"], row_eq["Tri_M"]
        )

    # Tab K Row 2 (Measured K) & Row 7 (Stoichiometric K: Sulfite=Tetra, Tri=STS)
    K_measured = (c_tri * c_sts) / (c_tet * c_sul)
    K_stoich   = (c_sts * c_sts) / (c_tet * c_tet)

    # Tab K Rows 13-14: Initial concentration [ ]i
    c_init_M = float(initial_M)
    c_init_molec = c_init_M * M_TO_MOLEC_CM3

    # Tab K Row 17: kf (1/min) via 1st-order exponential fit on early Tetra decay (or override)
    if kf_min_override is not None:
        kf_min = float(kf_min_override)
    else:
        early = df[(df["Time_min"] <= t_max_fit_min) & (df["Tetra_M"] > 0.01)].copy()
        t_m = early["Time_min"].to_numpy()
        y_m = early["Tetra_M"].to_numpy()
        # Fit C(t) = (C0 - Ceq)*exp(-k*t) + Ceq so reversible plateau doesn't bias kf
        def rev_exp(t, amp, k_min, c_eq):
            return amp * np.exp(-k_min * t) + c_eq
        popt, _ = curve_fit(
            rev_exp, t_m, y_m,
            p0=[max(y_m[0] - c_tet, 0.1), 0.5, max(c_tet, 0.01)],
            bounds=([0.0, 0.0, 0.0], [np.inf, np.inf, np.inf]),
            maxfev=10000,
        )
        kf_min = float(popt[1])

    # Tab K Rows 18-19: Convert kf and kb to 1st-order (s^-1) and 2nd-order (cm^3 molec^-1 s^-1 & M^-1 s^-1)
    kf_s = kf_min / 60.0
    kf_2nd_cm3 = kf_s / c_init_molec
    kf_2nd_M_s = kf_s / c_init_M

    kb_s = kf_s / K_measured
    kb_2nd_cm3 = kf_2nd_cm3 / K_measured
    kb_2nd_M_s = kf_2nd_M_s / K_measured

    # Tab K Rows 21-25: Chang literature values
    chang_kf_cm3 = chang_kf_M_s / M_TO_MOLEC_CM3
    chang_kb_cm3 = chang_kb_M_s / M_TO_MOLEC_CM3
    chang_K = chang_kf_M_s / chang_kb_M_s

    # Tab K Rows 28-31: Modeled values
    mod_kf_cm3 = modeled_kf_s / c_init_molec
    mod_kb_cm3 = modeled_kb_s / c_init_molec
    mod_K = modeled_kf_s / modeled_kb_s

    # Formatted summary tables matching Tab 'K'
    eq_table = pd.DataFrame([
        {"Method": "Measured (Tab K Row 2)",      "Tetra (M)": c_tet, "Sulfite (M)": c_sul, "STS (M)": c_sts, "Tri (M)": c_tri, "K_eq": K_measured},
        {"Method": "Stoichiometric (Tab K Row 7)", "Tetra (M)": c_tet, "Sulfite (M)": c_tet, "STS (M)": c_sts, "Tri (M)": c_sts, "K_eq": K_stoich},
    ])

    rate_table = pd.DataFrame([
        {
            "Source": "Experimental (This Run)",
            "kf (1/s)": kf_s,
            "kb (1/s)": kb_s,
            "kf (M^-1 s^-1)": kf_2nd_M_s,
            "kb (M^-1 s^-1)": kb_2nd_M_s,
            "kf (cm^3 molec^-1 s^-1)": kf_2nd_cm3,
            "kb (cm^3 molec^-1 s^-1)": kb_2nd_cm3,
            "K_eq": K_measured,
        },
        {
            "Source": "Literature (Chang)",
            "kf (1/s)": chang_kf_M_s * c_init_M,
            "kb (1/s)": chang_kb_M_s * c_init_M,
            "kf (M^-1 s^-1)": chang_kf_M_s,
            "kb (M^-1 s^-1)": chang_kb_M_s,
            "kf (cm^3 molec^-1 s^-1)": chang_kf_cm3,
            "kb (cm^3 molec^-1 s^-1)": chang_kb_cm3,
            "K_eq": chang_K,
        },
        {
            "Source": "Modeled (Tab K Rows 28-31)",
            "kf (1/s)": modeled_kf_s,
            "kb (1/s)": modeled_kb_s,
            "kf (M^-1 s^-1)": modeled_kf_s / c_init_M,
            "kb (M^-1 s^-1)": modeled_kb_s / c_init_M,
            "kf (cm^3 molec^-1 s^-1)": mod_kf_cm3,
            "kb (cm^3 molec^-1 s^-1)": mod_kb_cm3,
            "K_eq": mod_K,
        },
    ])

    return {
        "eq_table": eq_table,
        "rate_table": rate_table,
        "K_measured": K_measured,
        "K_stoich": K_stoich,
        "c_init_M": c_init_M,
        "c_init_molec": c_init_molec,
        "kf_min": kf_min,
        "kf_s": kf_s,
        "kb_s": kb_s,
        "kf_2nd_M_s": kf_2nd_M_s,
        "kb_2nd_M_s": kb_2nd_M_s,
        "kf_2nd_cm3": kf_2nd_cm3,
        "kb_2nd_cm3": kb_2nd_cm3,
    }


def plot_k_tab_species_panels(df, k_results, initial_M=None, title="Tab 'K' Species Profiles & Reversible Kinetic Model"):
    """
    Reproduce the 4 individual species panels from tab 'K'
    (Thiosulfate, Tetrathionate, Sulfite, Trithionate), overlaying the
    reversible 2nd-order kinetic curve using the extracted (kf, kb) and Chang's (kf, kb).
    """
    t_min = df["Time_min"].to_numpy()
    t_fine_s = np.linspace(0.0, t_min.max() * 60.0, 400)
    c0 = float(df["Tetra_M"].iloc[0]) if initial_M is None else float(initial_M)

    def simulate_reversible(kf_M_s, kb_M_s, c_init):
        dt = t_fine_s[1] - t_fine_s[0]
        tet, sul, sts, tri = c_init, c_init, 0.0, 0.0
        out = {"Tetra": [], "Sulfite": [], "STS": [], "Tri": []}
        for _ in t_fine_s:
            out["Tetra"].append(tet)
            out["Sulfite"].append(sul)
            out["STS"].append(sts)
            out["Tri"].append(tri)
            rate = kf_M_s * tet * sul - kb_M_s * sts * tri
            tet -= rate * dt
            sul -= rate * dt
            sts += rate * dt
            tri += rate * dt
        return {k: np.array(v) for k, v in out.items()}

    sim_exp   = simulate_reversible(k_results["kf_2nd_M_s"], k_results["kb_2nd_M_s"], c0)
    sim_chang = simulate_reversible(0.015, 0.0017, c0)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), sharex=True)
    panel_order = [
        ("STS",     "Thiosulfate ($\\mathrm{S_2O_3^{2-}}$)"),
        ("Tetra",   "Tetrathionate ($\\mathrm{S_4O_6^{2-}}$)"),
        ("Sulfite", "Sulfite ($\\mathrm{SO_3^{2-}}$)"),
        ("Tri",     "Trithionate ($\\mathrm{S_3O_6^{2-}}$)"),
    ]

    for ax, (sp, label) in zip(axes.flat, panel_order):
        st = SPECIES_STYLES[sp]
        ax.scatter(t_min, df[f"{sp}_M"], color=st["color"], marker=st["marker"], s=32, label="Measured (Equimolar 2)")
        ax.plot(t_fine_s / 60.0, sim_exp[sp], color="black", lw=1.8, ls="--", label="Exp. $k_f, k_b$ model")
        ax.plot(t_fine_s / 60.0, sim_chang[sp], color="gray", lw=1.4, ls=":", label="Chang lit. model")
        ax.set_title(label, fontweight="bold")
        ax.set_ylabel("Concentration (M)")
        ax.legend(loc="best", fontsize=8.5, frameon=True)

    axes[1, 0].set_xlabel("Reaction Time (min)")
    axes[1, 1].set_xlabel("Reaction Time (min)")
    fig.suptitle(title, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.show()
        pd.DataFrame({"Wavenumber": wn, "Absorbance": y_rxn}).to_csv(
            os.path.join(out_dir, f"rxn_{scan:02d}.csv"), index=False
        )

    print(f"Generated synthetic demo dataset ({n_scans} scans) in '{out_dir}/'.")
    return out_dir
