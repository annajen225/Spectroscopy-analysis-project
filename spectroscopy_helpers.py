"""
spectroscopy_helpers.py
Backend helper functions for ATR-FTIR Sulfur Oxyanion Kinetics Assignment.
Students do not need to modify this file.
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
from scipy.integrate import solve_ivp

# Consistent, colorblind-friendly styling across all plots
SPECIES_COLORS = {
    "S4O6": "#0072B2",  # Blue (Reactant)
    "SO3":  "#D55E00",  # Vermilion (Reactant)
    "S2O3": "#009E73",  # Green (Product)
    "S3O6": "#CC79A7",  # Purple (Product)
}

SPECIES_LABELS = {
    "S4O6": r"$\mathrm{S_4O_6^{2-}}$ (Tetrathionate)",
    "SO3":  r"$\mathrm{SO_3^{2-}}$ (Sulfite)",
    "S2O3": r"$\mathrm{S_2O_3^{2-}}$ (Thiosulfate)",
    "S3O6": r"$\mathrm{S_3O_6^{2-}}$ (Trithionate)",
}


# ==============================================================================
# 1. DATA LOADING & WINDOWING
# ==============================================================================

def load_spectrum(filepath, wn_min=None, wn_max=None):
    """
    Robustly loads a 2-column FTIR CSV (wavenumber, absorbance).
    Handles optional headers, comma/tab/semicolon delimiters, and sorts ascending.
    """
    # Detect whether first row is header text
    with open(filepath, "r", encoding="utf-8-sig") as f:
        first_line = f.readline().strip()
    sep = "\t" if "\t" in first_line else (";" if ";" in first_line else ",")
    first_token = first_line.split(sep)[0].strip().strip('"').strip("'")
    try:
        float(first_token)
        header = None
    except ValueError:
        header = 0

    df = pd.read_csv(filepath, sep=sep, header=header)
    df = df.iloc[:, :2].apply(pd.to_numeric, errors="coerce").dropna()
    df.columns = ["wavenumber", "absorbance"]
    df = df.sort_values("wavenumber").reset_index(drop=True)

    if wn_min is not None:
        df = df[df["wavenumber"] >= wn_min]
    if wn_max is not None:
        df = df[df["wavenumber"] <= wn_max]

    return df["wavenumber"].to_numpy(), df["absorbance"].to_numpy()


def load_reference_library(dataset_dir, ref_files, wn_min=850, wn_max=1350):
    """Loads all 4 reference spectra onto a common wavenumber grid."""
    refs = {}
    base_wn = None
    for species, filename in ref_files.items():
        path = os.path.join(dataset_dir, filename)
        wn, abs_val = load_spectrum(path, wn_min=wn_min, wn_max=wn_max)
        if base_wn is None:
            base_wn = wn
            refs[species] = abs_val
        else:
            # Interpolate onto exact common grid if minor instrument drift exists
            refs[species] = np.interp(base_wn, wn, abs_val)
    return base_wn, refs


def get_reaction_file_list(dataset_dir, pattern="rxn_*.csv"):
    """Returns sorted list of the 40 reaction filepaths."""
    files = sorted(glob.glob(os.path.join(dataset_dir, pattern)))
    if len(files) == 0:
        raise FileNotFoundError(f"No files matched '{pattern}' inside '{dataset_dir}'.")
    return files


def get_absorbance_at(wn, absorbance, target_wn, half_window=2.0):
    """
    Returns peak absorbance at target_wn.
    Uses local maximum within +/- half_window cm-1 (Excel MAX() equivalent)
    to guard against tiny 1-2 cm-1 spectrometer drift.
    """
    mask = (wn >= target_wn - half_window) & (wn <= target_wn + half_window)
    if not np.any(mask):
        idx = np.argmin(np.abs(wn - target_wn))
        return float(absorbance[idx])
    return float(np.max(absorbance[mask]))


# ==============================================================================
# 2. WATER SUBTRACTION & BASELINE CORRECTION
# ==============================================================================

def subtract_water(wn, abs_mix, wn_h2o, abs_h2o, alpha=1.0):
    """Subtracts scaled H2O spectrum: A_corrected = A_mix - alpha * A_H2O."""
    h2o_interp = np.interp(wn, wn_h2o, abs_h2o)
    return abs_mix - alpha * h2o_interp


def baseline_polynomial(wn, absorbance, degree=2, anchor_regions=None):
    """
    Fits a polynomial baseline.
    If anchor_regions is provided (list of (low, high) wavenumber tuples),
    fits ONLY to those peak-free baseline regions. Otherwise fits all points.
    """
    if anchor_regions is not None:
        mask = np.zeros_like(wn, dtype=bool)
        for lo, hi in anchor_regions:
            mask |= (wn >= lo) & (wn <= hi)
        if np.sum(mask) < degree + 2:
            raise ValueError("Not enough points in anchor_regions for chosen degree.")
        coeffs = np.polyfit(wn[mask], absorbance[mask], degree)
    else:
        coeffs = np.polyfit(wn, absorbance, degree)
    baseline = np.polyval(coeffs, wn)
    return baseline, absorbance - baseline


def baseline_als(absorbance, lam=1e5, p=0.01, niter=10):
    """
    Asymmetric Least Squares (ALS) baseline (Eilers & Boelens, 2005).
    - lam (lambda): smoothness penalty (larger = stiffer/smoother baseline, typically 1e3 to 1e7)
    - p: asymmetry parameter (smaller = baseline hugs the bottom of peaks, typically 0.001 to 0.05)
    """
    L = len(absorbance)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
    D = lam * D.dot(D.transpose()).tocsc()
    w = np.ones(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L).tocsc()
        Z = W + D
        z = spsolve(Z, w * absorbance)
        w = p * (absorbance > z) + (1 - p) * (absorbance < z)
    return z, absorbance - z


def apply_baseline(wn, absorbance, method="als", **kwargs):
    """Unified wrapper so students can switch methods with one string."""
    if method == "none":
        return np.zeros_like(absorbance), absorbance.copy()
    elif method == "als":
        return baseline_als(
            absorbance,
            lam=kwargs.get("lam", 1e5),
            p=kwargs.get("p", 0.01),
            niter=kwargs.get("niter", 10),
        )
    elif method == "poly":
        return baseline_polynomial(
            wn,
            absorbance,
            degree=kwargs.get("degree", 2),
            anchor_regions=kwargs.get("anchor_regions", None),
        )
    else:
        raise ValueError("method must be 'als', 'poly', or 'none'")


# ==============================================================================
# 3. SMOOTHING & GAUSSIAN PEAK FITTING
# ==============================================================================

def gaussian_smooth(absorbance, sigma=1.5):
    """Applies a 1D Gaussian smoothing filter (sigma in data points)."""
    if sigma <= 0:
        return absorbance.copy()
    return gaussian_filter1d(absorbance, sigma=sigma)


def _multi_gaussian(x, *params):
    """Sum of N Gaussians: params = [amp1, center1, sigma1, amp2, center2, sigma2, ...]."""
    y = np.zeros_like(x, dtype=float)
    for i in range(0, len(params), 3):
        amp, cen, wid = params[i], params[i + 1], params[i + 2]
        y += amp * np.exp(-0.5 * ((x - cen) / wid) ** 2)
    return y


def fit_gaussian_peaks(wn, absorbance, initial_centers, initial_width=15.0):
    """
    Fits 1 or more Gaussian peaks to a baseline-corrected spectrum.
    Returns fitted curve, individual peak components, parameter table, and R^2.
    """
    p0 = []
    lower_bounds = []
    upper_bounds = []
    wn_min, wn_max = float(wn.min()), float(wn.max())

    for cen in initial_centers:
        amp_guess = max(get_absorbance_at(wn, absorbance, cen, half_window=5.0), 1e-4)
        p0.extend([amp_guess, cen, initial_width])
        lower_bounds.extend([0.0, max(wn_min, cen - 40.0), 1.0])
        upper_bounds.extend([np.inf, min(wn_max, cen + 40.0), 100.0])

    popt, pcov = curve_fit(
        _multi_gaussian, wn, absorbance, p0=p0,
        bounds=(lower_bounds, upper_bounds), maxfev=10000
    )
    y_fit = _multi_gaussian(wn, *popt)

    # Goodness of fit (R^2)
    ss_res = np.sum((absorbance - y_fit) ** 2)
    ss_tot = np.sum((absorbance - np.mean(absorbance)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot)

    # Extract individual components and table
    components = []
    rows = []
    for idx, i in enumerate(range(0, len(popt), 3)):
        amp, cen, sig = popt[i], popt[i + 1], popt[i + 2]
        fwhm = 2.35482 * sig
        area = amp * sig * np.sqrt(2 * np.pi)
        comp_y = _multi_gaussian(wn, amp, cen, sig)
        components.append(comp_y)
        rows.append({
            "Peak #": idx + 1,
            "Center (cm-1)": round(cen, 2),
            "Height (Abs)": round(amp, 5),
            "FWHM (cm-1)": round(fwhm, 2),
            "Integrated Area": round(area, 4),
        })

    return {
        "y_fit": y_fit,
        "residuals": absorbance - y_fit,
        "components": components,
        "summary": pd.DataFrame(rows),
        "r2": r2,
    }


# ==============================================================================
# 4. QUANTIFICATION: SINGLE-PEAK & CLS DECONVOLUTION
# ==============================================================================

def calc_conc_single_peak(abs_mix_val, abs_ref_val, ref_conc):
    """Beer-Lambert single-peak formula: C = C_ref * (A_mix / A_ref)."""
    return ref_conc * (abs_mix_val / abs_ref_val)



from scipy.optimize import lsq_linear
import numpy as np

def calc_conc_cls(wn, abs_mix, ref_spectra, ref_concs,
                  include_linear_baseline=True):

    species_order = list(ref_spectra.keys())

    # Unit-concentration reference spectra
    columns = [
        ref_spectra[sp] / ref_concs[sp]
        for sp in species_order
    ]

    n_species = len(species_order)

    if include_linear_baseline:
        wn_norm = (wn - wn.mean()) / (wn.max() - wn.min())

        columns.extend([
            np.ones_like(wn),
            wn_norm
        ])

    M = np.column_stack(columns)

    # Species concentrations >= 0
    # Baseline intercept and slope unrestricted
    lower_bounds = np.array(
        [0.0] * n_species +
        ([-np.inf, -np.inf] if include_linear_baseline else [])
    )

    upper_bounds = np.full(M.shape[1], np.inf)

    result = lsq_linear(
        M, abs_mix,
        bounds=(lower_bounds, upper_bounds)
    )

    coeffs = result.x

    concs = {
        sp: float(coeffs[i])
        for i, sp in enumerate(species_order)
    }

    reconstructed = M @ coeffs

    ss_res = np.sum((abs_mix - reconstructed)**2)
    ss_tot = np.sum((abs_mix - np.mean(abs_mix))**2)

    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return concs, reconstructed, r2


# ==============================================================================
# 5. EQUILIBRIUM & REVERSIBLE 2ND-ORDER KINETICS
# ==============================================================================

def calculate_equilibrium_K(df_conc, last_n_points=6):
    """
    Computes K = ([S2O3]*[S3O6]) / ([S4O6]*[SO3]) across the final plateau window.
    Returns mean K, std K, and per-point K series.
    """
    tail = df_conc.tail(last_n_points).copy()
    denom = tail["S4O6"] * tail["SO3"]
    # Guard against noisy zero/negative denominator
    valid = denom > 1e-9
    k_vals = (tail.loc[valid, "S2O3"] * tail.loc[valid, "S3O6"]) / denom[valid]
    return float(k_vals.mean()), float(k_vals.std(ddof=1)), k_vals


def fit_reversible_second_order(times, c_S4O6, c_SO3, c_S2O3, c_S3O6):
    """
    Fits A + B <-> C + D with rate = kf*[A]*[B] - kr*[C]*[D]
    simultaneously to all four species concentration curves.
    """
    y0 = [c_S4O6[0], c_SO3[0], max(c_S2O3[0], 0.0), max(c_S3O6[0], 0.0)]

    def ode_rhs(t, y, kf, kr):
        a, b, c, d = y
        rate = kf * a * b - kr * c * d
        return [-rate, -rate, rate, rate]

    def model_flat(t_eval, kf, kr):
        sol = solve_ivp(
            ode_rhs, [t_eval[0], t_eval[-1]], y0,
            args=(kf, kr), t_eval=t_eval, method="LSODA"
        )
        return np.concatenate(sol.y)

    y_data = np.concatenate([c_S4O6, c_SO3, c_S2O3, c_S3O6])
    popt, pcov = curve_fit(
        model_flat, times, y_data,
        p0=[0.05, 0.005], bounds=([0.0, 0.0], [np.inf, np.inf]), maxfev=5000
    )
    kf, kr = popt
    perr = np.sqrt(np.diag(pcov))

    # Generate smooth fitted trajectories
    t_smooth = np.linspace(times[0], times[-1], 200)
    sol_smooth = solve_ivp(
        ode_rhs, [times[0], times[-1]], y0,
        args=(kf, kr), t_eval=t_smooth, method="LSODA"
    )
    return {
        "kf": kf, "kf_err": perr[0],
        "kr": kr, "kr_err": perr[1],
        "K_kin": kf / kr if kr > 1e-12 else np.inf,
        "t_smooth": t_smooth,
        "curves": {
            "S4O6": sol_smooth.y[0],
            "SO3":  sol_smooth.y[1],
            "S2O3": sol_smooth.y[2],
            "S3O6": sol_smooth.y[3],
        },
    }


# ==============================================================================
# 6. PUBLICATION-QUALITY PLOTTING HELPERS
# ==============================================================================

def plot_reference_spectra(wn, ref_spectra, chosen_peaks=None, title="ATR-FTIR Reference Spectra"):
    """Overlays all 4 anion reference spectra with optional vertical peak markers."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for sp, y in ref_spectra.items():
        ax.plot(wn, y, lw=2, color=SPECIES_COLORS[sp], label=SPECIES_LABELS[sp])
        if chosen_peaks and sp in chosen_peaks:
            pk = chosen_peaks[sp]
            ax.axvline(pk, color=SPECIES_COLORS[sp], ls="--", alpha=0.65, lw=1.4)
            ax.text(pk, y.max() * 1.02, f"{sp}\n{pk}", ha="center", va="bottom",
                    fontsize=8.5, color=SPECIES_COLORS[sp], fontweight="bold")

    ax.invert_xaxis()  # Standard IR spectroscopy convention (high -> low cm-1)
    ax.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)", fontsize=12)
    ax.set_ylabel("Absorbance (a.u.)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.show()


def plot_baseline_comparison(wn, raw_abs, poly_base, poly_corr, als_base, als_corr,
                             poly_degree, als_lam, als_p, title="Baseline Comparison"):
    """
    Crystal-clear 2x2 comparison of Polynomial vs. ALS baseline subtraction.
    Top row: raw spectrum + estimated baseline.
    Bottom row: baseline-corrected spectrum with y=0 reference line.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True)

    # Top-left: Polynomial raw + baseline
    axes[0, 0].plot(wn, raw_abs, color="#333333", lw=1.8, label="Raw Spectrum")
    axes[0, 0].plot(wn, poly_base, color="#D55E00", ls="--", lw=2,
                    label=f"Poly Baseline (deg={poly_degree})")
    axes[0, 0].set_title(f"Polynomial Fit (degree = {poly_degree})", fontweight="bold")
    axes[0, 0].set_ylabel("Absorbance (a.u.)")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.25)

    # Top-right: ALS raw + baseline
    axes[0, 1].plot(wn, raw_abs, color="#333333", lw=1.8, label="Raw Spectrum")
    axes[0, 1].plot(wn, als_base, color="#0072B2", ls="--", lw=2,
                    label=f"ALS Baseline (λ={als_lam:.0e}, p={als_p})")
    axes[0, 1].set_title(f"Asymmetric Least Squares (λ={als_lam:.0e}, p={als_p})", fontweight="bold")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.25)

    # Bottom-left: Polynomial corrected
    axes[1, 0].axhline(0, color="black", lw=0.9, ls=":")
    axes[1, 0].plot(wn, poly_corr, color="#D55E00", lw=1.8, label="Corrected (Poly)")
    axes[1, 0].fill_between(wn, 0, poly_corr, where=(poly_corr < 0),
                            color="red", alpha=0.2, label="Negative artifact")
    axes[1, 0].set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    axes[1, 0].set_ylabel("Corrected Absorbance")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.25)

    # Bottom-right: ALS corrected
    axes[1, 1].axhline(0, color="black", lw=0.9, ls=":")
    axes[1, 1].plot(wn, als_corr, color="#0072B2", lw=1.8, label="Corrected (ALS)")
    axes[1, 1].fill_between(wn, 0, als_corr, where=(als_corr < 0),
                            color="red", alpha=0.2, label="Negative artifact")
    axes[1, 1].set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.25)

    axes[0, 0].invert_xaxis()
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.show()


def plot_smoothing_and_fit(wn, raw_corr, smooth_corr, fit_result, sigma):
    """Plots raw vs. smoothed spectrum alongside Gaussian peak fit and residuals."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6.5), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(wn, raw_corr, color="gray", alpha=0.55, lw=1.3, label="Baseline-Corrected Raw")
    ax1.plot(wn, smooth_corr, color="black", lw=1.8, label=f"Gaussian Smoothed (σ={sigma})")
    ax1.plot(wn, fit_result["y_fit"], color="#D55E00", ls="--", lw=2,
             label=f"Total Gaussian Fit ($R^2$ = {fit_result['r2']:.4f})")

    for idx, comp in enumerate(fit_result["components"]):
        ax1.fill_between(wn, 0, comp, alpha=0.22, label=f"Peak {idx + 1}")

    ax1.set_ylabel("Absorbance (a.u.)")
    ax1.set_title("Gaussian Smoothing & Multi-Peak Fitting", fontweight="bold")
    ax1.legend(ncol=2, fontsize=9)
    ax1.grid(True, alpha=0.25)

    ax2.axhline(0, color="black", lw=0.8, ls=":")
    ax2.plot(wn, fit_result["residuals"], color="#0072B2", lw=1.2)
    ax2.set_xlabel(r"Wavenumber ($\mathrm{cm^{-1}}$)")
    ax2.set_ylabel("Residual")
    ax2.grid(True, alpha=0.25)

    ax1.invert_xaxis()
    plt.tight_layout()
    plt.show()


def plot_kinetics_curves(df_conc, fit_res=None, title="Reaction Kinetics: Concentration vs. Time"):
    """Generates concentration vs. time plot matching Equimolar(2) style, with optional kinetic fit."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    t = df_conc["time_min"]

    for sp in ["S4O6", "SO3", "S2O3", "S3O6"]:
        ax.plot(
            t, df_conc[sp], "o-", ms=5, lw=1.6,
            color=SPECIES_COLORS[sp], label=SPECIES_LABELS[sp]
        )
        if fit_res is not None:
            ax.plot(
                fit_res["t_smooth"], fit_res["curves"][sp], "--", lw=2.2,
                color=SPECIES_COLORS[sp], alpha=0.8
            )
     total_sulfur = (
        4 * df_conc["S4O6"] +
        df_conc["SO3"] +
        2 * df_conc["S2O3"] +
        3 * df_conc["S3O6"]
    )
    ax.plot(t, total_sulfur, "k--", lw=2.2, label="Total Sulfur")

    ax.set_xlabel("Time (min)", fontsize=12)
    ax.set_ylabel("Concentration (M)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.show()
