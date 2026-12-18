import io
import json
import os
import re
import matplotlib.patches as patches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks, savgol_filter
import streamlit as st
import tmm

st.set_page_config(
    page_title="PV Optical & Polariton Suite",
    page_icon="☀️",
    layout="wide",
)

HC_EV_NM = 1239.84198

for key, default in (
    ("nk_excel_bytes", None),
    ("nk_excel_name", "Extracted_nk.xlsx"),
    ("nk_sanity", None),
    ("stack_config", None),
    ("uploaded_nk_cache", {}),
    ("tmm_cube", None),
    ("cho3_fit", None),
):
    if key not in st.session_state:
        st.session_state[key] = default


def render_sanity_box(title, checks):
    """Renders a uniform pass/warn/fail sanity check banner across tabs."""
    has_fail = any(status == "FAIL" for status, _ in checks)
    has_warn = any(status == "WARN" for status, _ in checks)
    lines = []
    for status, msg in checks:
        icon = "✅" if status == "PASS" else ("⚠️" if status == "WARN" else "❌")
        lines.append(f"* {icon} **{status}:** {msg}")
    body = f"**Sanity Check — {title}**\n\n" + "\n".join(lines)
    if has_fail:
        st.error(body)
    elif has_warn:
        st.warning(body)
    else:
        st.success(body)
    return not has_fail


st.title("☀️ PV Optical & Microcavity Polariton Suite")
st.caption(
    "Unified Streamlit Pipeline: [1] Multi-Thickness UV-Vis n, k Fitter → "
    "[2] Stack Builder → [3] 3D TMM & 4-Branch Detector → [4] 3×3 CHO Pure Plotter Studio"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ UV-Vis n, k Fitter",
    "2️⃣ Stack Builder",
    "3️⃣ 3D TMM Simulator",
    "4️⃣ 3×3 CHO Pure Plotter Studio",
])
# ==============================================================================
# MODULE 1: UNIVERSAL GAUSSIAN KRAMERS-KRONIG + TMM UV-VIS FITTER
# ==============================================================================
E_KK_GRID = np.linspace(0.5, 6.0, 1101)
DE_KK = float(E_KK_GRID[1] - E_KK_GRID[0])
_E_col = E_KK_GRID[:, None]
_Ep_row = E_KK_GRID[None, :]
_denom = (_Ep_row**2) - (_E_col**2)
np.fill_diagonal(_denom, np.inf)
KK_KERNEL = (2.0 / np.pi) * (_Ep_row / _denom) * DE_KK


def load_multi_thickness_excel(uploaded_file, sheet_name=0):
    uploaded_file.seek(0)
    raw_df = pd.read_excel(
        uploaded_file, sheet_name=sheet_name, header=None, engine="openpyxl"
    )
    thicknesses, sample_names, valid_col_indices = [], [], []
    for col_idx in range(1, raw_df.shape[1]):
        d_val = pd.to_numeric(raw_df.iloc[0, col_idx], errors="coerce")
        if pd.notna(d_val) and d_val > 0:
            thicknesses.append(float(d_val))
            s_name = str(raw_df.iloc[1, col_idx]).strip()
            if not s_name or s_name.lower() == "nan":
                s_name = f"Film_{col_idx}"
            sample_names.append(s_name)
            valid_col_indices.append(col_idx)

    data_block = raw_df.iloc[4:, [0] + valid_col_indices].copy()
    data_block = data_block.apply(pd.to_numeric, errors="coerce").dropna()
    data_block = data_block.sort_values(by=data_block.columns[0]).drop_duplicates(
        subset=data_block.columns[0]
    )
    wls = data_block.iloc[:, 0].values.astype(float)
    if len(wls) > 0 and np.max(wls) < 50.0:
        wls *= 1000.0
    spectra_matrix = data_block.iloc[:, 1:].values.astype(float)
    return wls, spectra_matrix, np.array(thicknesses), sample_names


def gaussian_kk_nk(wavelengths_nm, osc_params):
    eps_inf = osc_params[0]
    eps2_grid = np.zeros_like(E_KK_GRID)
    for j in range(1, len(osc_params), 3):
        A_j, E0_j, sig_j = osc_params[j], osc_params[j + 1], osc_params[j + 2]
        if A_j > 0.0:
            eps2_grid += A_j * (
                np.exp(-0.5 * ((E_KK_GRID - E0_j) / sig_j) ** 2)
                - np.exp(-0.5 * ((E_KK_GRID + E0_j) / sig_j) ** 2)
            )
    eps1_grid = eps_inf + KK_KERNEL @ eps2_grid
    E_query = HC_EV_NM / wavelengths_nm
    eps1 = np.interp(E_query, E_KK_GRID, eps1_grid)
    eps2 = np.maximum(np.interp(E_query, E_KK_GRID, eps2_grid), 0.0)
    eps_mag = np.sqrt(eps1**2 + eps2**2)
    n = np.sqrt(0.5 * (eps_mag + eps1))
    k = np.sqrt(0.5 * np.maximum(eps_mag - eps1, 0.0))
    return n, k


def simulate_film_on_glass_od(
    wavelengths_nm, n_film, k_film, d_film_nm, baseline_glass=False, n_glass=1.52
):
    n0 = 1.0
    n1 = n_film + 1j * k_film
    n2 = float(n_glass)

    r01 = (n0 - n1) / (n0 + n1)
    r12 = (n1 - n2) / (n1 + n2)
    t01 = 2.0 * n0 / (n0 + n1)
    t12 = 2.0 * n1 / (n1 + n2)

    beta = 2.0 * np.pi * n1 * float(d_film_nm) / wavelengths_nm
    exp_ib = np.exp(1j * beta)
    exp_2ib = exp_ib * exp_ib

    denom = 1.0 + r01 * r12 * exp_2ib
    t_f = (t01 * t12 * exp_ib) / denom
    r_f_back = (r12 + r01 * exp_2ib) / denom

    T_02 = np.real(n2 / n0) * (np.abs(t_f) ** 2)
    R_20 = np.abs(r_f_back) ** 2

    R_ag = ((n2 - n0) / (n2 + n0)) ** 2
    T_ag = 1.0 - R_ag

    T_arr = np.maximum((T_02 * T_ag) / np.maximum(1.0 - R_20 * R_ag, 1e-9), 1e-9)

    if baseline_glass:
        T_blank = (T_ag**2) / (1.0 - R_ag**2)
        T_rel = np.clip(T_arr / T_blank, 1e-9, 1.5)
        return -np.log10(T_rel), T_arr
    return -np.log10(T_arr), T_arr


def compute_baseline_od(wls, b_off, b_slope):
    return b_off + b_slope * ((wls[-1] - wls) / 1000.0)
def build_single_adaptive_oscillators(
    wls_fit, od_meas, d_film, use_blank_glass=False, n_osc=12
):
    tail_len = max(6, len(od_meas) // 12)
    raw_tail = float(np.median(od_meas[-tail_len:]))
    tail_wls, tail_ods = wls_fit[-tail_len:], od_meas[-tail_len:]
    if len(tail_wls) >= 2 and (tail_wls[-1] - tail_wls[0]) > 10.0:
        slope_est = float(
            np.clip(
                (tail_ods[0] - tail_ods[-1])
                / ((tail_wls[-1] - tail_wls[0]) / 1000.0),
                -0.05,
                0.35,
            )
        )
    else:
        slope_est = 0.0

    glass_ref_od = 0.0 if use_blank_glass else 0.075
    b_est = float(np.clip(raw_tail - glass_ref_od, -0.02, 0.20))
    est_base = compute_baseline_od(wls_fit, raw_tail, slope_est)
    od_net = np.maximum(od_meas - est_base, 0.0)
    od_max = max(float(np.max(od_net)), 1e-3)

    e_min_data = HC_EV_NM / float(np.max(wls_fit))
    e_max_data = HC_EV_NM / float(np.min(wls_fit))
    active_mask = od_net > (0.06 * od_max)
    if np.any(active_mask):
        wl_act_min = float(np.min(wls_fit[active_mask]))
        wl_act_max = float(np.max(wls_fit[active_mask]))
    else:
        wl_act_min, wl_act_max = float(np.min(wls_fit)), float(np.max(wls_fit))

    e_onset = HC_EV_NM / wl_act_max
    e_low = max(e_min_data + 0.03, e_onset)
    e_high = min(e_max_data + 0.05, (HC_EV_NM / wl_act_min) + 0.05)

    peak_idxs, _ = find_peaks(od_net, prominence=0.02 * od_max, distance=6)
    feature_energies = [HC_EV_NM / wls_fit[i] for i in peak_idxs]

    if len(od_net) >= 15:
        od_smooth = savgol_filter(od_net, window_length=11, polyorder=3)
        neg_d2 = -np.gradient(np.gradient(od_smooth))
        sh_idxs, _ = find_peaks(neg_d2, prominence=0.05 * np.max(neg_d2), distance=8)
        for idx in sh_idxs:
            e_sh = HC_EV_NM / wls_fit[idx]
            if e_low <= e_sh <= e_high and all(
                abs(e_sh - fe) > 0.06 for fe in feature_energies
            ):
                feature_energies.append(e_sh)

    init_energies = [e for e in feature_energies if e_low <= e <= e_high]
    grid_energies = np.linspace(e_high, e_low, n_osc)
    for ge in grid_energies:
        if len(init_energies) >= n_osc:
            break
        if all(abs(ge - existing) > 0.07 for existing in init_energies):
            init_energies.append(float(ge))

    while len(init_energies) < n_osc:
        init_energies.append(
            float(np.linspace(e_high, e_low, n_osc)[len(init_energies)])
        )
    init_energies = sorted(init_energies[:n_osc], reverse=True)

    k_est_max = max(0.2, (2.303 * od_max * 650.0) / (4.0 * np.pi * d_film))
    amp_scale = float(np.clip(2.0 * 1.9 * k_est_max, 0.5, 5.0))

    p0, lb, ub = [2.85], [2.65], [3.15]
    for e0 in init_energies:
        wl_0 = HC_EV_NM / e0
        local_od = float(np.interp(wl_0, wls_fit, od_net))
        rel_strength = np.clip(local_od / od_max, 0.10, 1.0)
        a_init = amp_scale * rel_strength * 0.65
        sig_init = 0.055 if e0 < 2.3 else 0.11
        e_lb = max(e_onset - 0.02, e0 - 0.16)
        e_ub = min(e_max_data + 0.08, e0 + 0.16)
        if e_lb >= e_ub:
            e_lb = max(e_min_data, e0 - 0.05)
        p0.extend([a_init, e0, sig_init])
        lb.extend([0.00, e_lb, 0.022])
        ub.extend([6.50, e_ub, 0.300])

    p0.extend([b_est, slope_est])
    lb.extend([-0.05, -0.10])
    ub.extend([0.25, 0.45])
    return p0, lb, ub, init_energies, e_onset


def fit_single_film(wls_fit, wls_export, od_meas, d_film, use_blank_glass, n_osc=12):
    n_osc_params = 1 + 3 * n_osc
    p0, lb, ub, _, e_onset = build_single_adaptive_oscillators(
        wls_fit, od_meas, d_film, use_blank_glass=use_blank_glass, n_osc=n_osc
    )
    wl_onset = HC_EV_NM / e_onset
    subgap_mask = wls_fit > (wl_onset + 25.0)

    def residuals(params):
        osc_p = params[:n_osc_params]
        b_off, b_slope = params[n_osc_params], params[n_osc_params + 1]
        n_f, k_f = gaussian_kk_nk(wls_fit, osc_p)
        od_sim, _ = simulate_film_on_glass_od(
            wls_fit, n_f, k_f, d_film, baseline_glass=use_blank_glass
        )
        base_od = compute_baseline_od(wls_fit, b_off, b_slope)
        res_od = (od_sim + base_od) - od_meas
        if np.any(subgap_mask):
            return np.concatenate([res_od, 0.25 * k_f[subgap_mask]])
        return res_od

    opt = least_squares(
        residuals, p0, bounds=(lb, ub), max_nfev=800, ftol=1e-7, xtol=1e-7
    )
    osc_opt = opt.x[:n_osc_params]
    b_off_f, b_slope_f = float(opt.x[n_osc_params]), float(opt.x[n_osc_params + 1])

    n_exp, k_exp = gaussian_kk_nk(wls_export, osc_opt)
    n_grid, k_grid = gaussian_kk_nk(wls_fit, osc_opt)
    od_raw_sim, T_fit_grid = simulate_film_on_glass_od(
        wls_fit, n_grid, k_grid, d_film, baseline_glass=use_blank_glass
    )
    base_fit_grid = compute_baseline_od(wls_fit, b_off_f, b_slope_f)
    od_fit_grid = od_raw_sim + base_fit_grid
    rms_od = float(np.sqrt(np.mean((od_fit_grid - od_meas) ** 2)))
    return {
        "n_export": n_exp,
        "k_export": k_exp,
        "od_fit_grid": od_fit_grid,
        "od_raw_sim": od_raw_sim,
        "base_fit_grid": base_fit_grid,
        "T_fit_grid": T_fit_grid,
        "b_off": b_off_f,
        "b_slope": b_slope_f,
        "rms": rms_od,
    }


def fit_global_films(
    wls_fit, wls_export, od_meas_list, thicknesses, use_blank_glass, n_osc=12
):
    n_osc_params = 1 + 3 * n_osc
    ref_idx = int(np.argmax(thicknesses))
    p0_ref, lb_ref, ub_ref, init_e, e_onset = build_single_adaptive_oscillators(
        wls_fit,
        od_meas_list[ref_idx],
        thicknesses[ref_idx],
        use_blank_glass=use_blank_glass,
        n_osc=n_osc,
    )
    p0 = list(p0_ref[:n_osc_params])
    lb = list(lb_ref[:n_osc_params])
    ub = list(ub_ref[:n_osc_params])

    for od_m, d_f in zip(od_meas_list, thicknesses):
        p0_i, lb_i, ub_i, _, _ = build_single_adaptive_oscillators(
            wls_fit, od_m, d_f, use_blank_glass=use_blank_glass, n_osc=n_osc
        )
        p0.extend(p0_i[n_osc_params:])
        lb.extend(lb_i[n_osc_params:])
        ub.extend(ub_i[n_osc_params:])

    wl_onset = HC_EV_NM / e_onset
    subgap_mask = wls_fit > (wl_onset + 25.0)

    def global_residuals(params):
        osc_p = params[:n_osc_params]
        base_p = params[n_osc_params:]
        n_f, k_f = gaussian_kk_nk(wls_fit, osc_p)
        res_list = []
        for i, d_f in enumerate(thicknesses):
            b_off, b_slope = base_p[2 * i], base_p[2 * i + 1]
            od_sim, _ = simulate_film_on_glass_od(
                wls_fit, n_f, k_f, d_f, baseline_glass=use_blank_glass
            )
            base_od = compute_baseline_od(wls_fit, b_off, b_slope)
            res_list.append((od_sim + base_od) - od_meas_list[i])
        if np.any(subgap_mask):
            res_list.append(0.25 * len(thicknesses) * k_f[subgap_mask])
        return np.concatenate(res_list)

    opt = least_squares(
        global_residuals, p0, bounds=(lb, ub), max_nfev=1200, ftol=1e-7, xtol=1e-7
    )
    osc_opt = opt.x[:n_osc_params]
    base_opt = opt.x[n_osc_params:]

    n_exp, k_exp = gaussian_kk_nk(wls_export, osc_opt)
    n_grid, k_grid = gaussian_kk_nk(wls_fit, osc_opt)
    per_film = []
    for i, d_f in enumerate(thicknesses):
        b_off_f, b_slope_f = float(base_opt[2 * i]), float(base_opt[2 * i + 1])
        od_raw_sim, T_fit_grid = simulate_film_on_glass_od(
            wls_fit, n_grid, k_grid, d_f, baseline_glass=use_blank_glass
        )
        base_fit_grid = compute_baseline_od(wls_fit, b_off_f, b_slope_f)
        od_fit_grid = od_raw_sim + base_fit_grid
        rms_od = float(np.sqrt(np.mean((od_fit_grid - od_meas_list[i]) ** 2)))
        per_film.append({
            "od_fit_grid": od_fit_grid,
            "od_raw_sim": od_raw_sim,
            "base_fit_grid": base_fit_grid,
            "T_fit_grid": T_fit_grid,
            "b_off": b_off_f,
            "b_slope": b_slope_f,
            "rms": rms_od,
        })
    return n_exp, k_exp, per_film, init_e, e_onset
    # ==============================================================================
# PART 3.1/3: MODULE 1 — TAB 1 UV-VIS N, K FITTER CONTROLS & SAMPLE SELECTION
# ==============================================================================
with tab1:
    st.subheader("Multi-Thickness Gaussian Kramers–Kronig + TMM Optical Fitter")
    c1, c2 = st.columns([1, 2])
    with c1:
        uv_file = st.file_uploader(
            "Upload Multi-Thickness UV-Vis Excel (.xlsx)",
            type=["xlsx", "xls"],
            key="uv_uploader",
        )
        sheet_choice_t1 = 0
        if uv_file is not None:
            uv_file.seek(0)
            xl_prev = pd.ExcelFile(uv_file, engine="openpyxl")
            if len(xl_prev.sheet_names) > 1:
                sheet_choice_t1 = st.selectbox(
                    "Select Excel Sheet", xl_prev.sheet_names, key="t1_sheet"
                )
        dtype_t1 = st.radio(
            "Input Data Format",
            ["Absorbance (OD)", "Transmittance (%)", "Transmittance (0–1)"],
            key="t1_dtype",
        )
        blank_glass_t1 = st.checkbox(
            "Baselined with blank glass slide?", value=False, key="t1_bg"
        )
        run_indiv_t1 = st.checkbox(
            "Also fit individual thicknesses separately?", value=True, key="t1_indiv"
        )
        wl_range_t1 = st.slider(
            "Wavelength Fit Range (nm)", 300, 1200, (360, 1150), step=5, key="t1_wl"
        )
        n_osc_t1 = st.slider("Gaussian Oscillators", 6, 18, 12, key="t1_nosc")

    with c2:
        if uv_file is None:
            st.info(
                "Upload a multi-thickness Excel file (Row 1 = Thicknesses in nm, "
                "Row 2 = Sample Names, Row 5+ = Wavelength & Spectra)."
            )
        else:
            wls_raw, vals_mat, thks_all, names_all = load_multi_thickness_excel(
                uv_file, sheet_name=sheet_choice_t1
            )
            sel_samps = st.multiselect(
                "Samples to include:", names_all, default=names_all, key="t1_samps"
            )
            if sel_samps:
                s_idx = [names_all.index(s) for s in sel_samps]
                thks_sub = thks_all[s_idx]
                names_sub = [names_all[i] for i in s_idx]
                vals_sub = vals_mat[:, s_idx]
                st.dataframe(
                    pd.DataFrame({"Sample": names_sub, "Thickness (nm)": thks_sub}).T,
                    use_container_width=True,
                )
# ==============================================================================
# PART 3.2/3: MODULE 1 — TAB 1 OPTIMIZATION, PLOTS, EXCEL EXPORT & SANITY CHECK
# ==============================================================================
                if st.button("🚀 Run n, k Fit", type="primary", key="t1_run"):
                    if dtype_t1 == "Transmittance (%)":
                        od_mat = -np.log10(np.clip(vals_sub / 100.0, 1e-6, 1.0))
                    elif dtype_t1 == "Transmittance (0–1)":
                        od_mat = -np.log10(np.clip(vals_sub, 1e-6, 1.0))
                    else:
                        od_mat = vals_sub

                    wl_min = max(float(wl_range_t1[0]), float(np.min(wls_raw)))
                    wl_max = min(float(wl_range_t1[1]), float(np.max(wls_raw)))
                    wls_fit = np.arange(wl_min, wl_max + 1e-6, 2.0)
                    wls_export = np.arange(wl_min, wl_max + 1.0, 2.0)
                    od_meas_list = [
                        np.interp(wls_fit, wls_raw, od_mat[:, i])
                        for i in range(len(thks_sub))
                    ]

                    with st.spinner("Running Fast Vectorized KK-TMM Optimization..."):
                        n_glob, k_glob, glob_pf, _, e_onset = fit_global_films(
                            wls_fit,
                            wls_export,
                            od_meas_list,
                            thks_sub,
                            use_blank_glass=blank_glass_t1,
                            n_osc=n_osc_t1,
                        )
                        indiv_res = []
                        if run_indiv_t1:
                            indiv_res = [
                                fit_single_film(
                                    wls_fit,
                                    wls_export,
                                    od_m,
                                    d_f,
                                    use_blank_glass=blank_glass_t1,
                                    n_osc=n_osc_t1,
                                )
                                for od_m, d_f in zip(od_meas_list, thks_sub)
                            ]

                    fig1, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.8), dpi=130)
                    cmap = plt.get_cmap("viridis", len(thks_sub))
                    for i, (sn, df_v, odm, rg) in enumerate(
                        zip(names_sub, thks_sub, od_meas_list, glob_pf)
                    ):
                        c = cmap(i)
                        ax1.plot(wls_fit, odm, color=c, lw=2.0, label=f"{sn} ({df_v}nm)")
                        ax1.plot(wls_fit, rg["od_fit_grid"], color=c, ls="--", lw=1.5)
                    ax1.set_title("Measured vs Global Fit OD")
                    ax1.set_xlabel("Wavelength (nm)")
                    ax1.set_ylabel("OD")
                    ax1.grid(True, alpha=0.3)
                    ax1.legend(fontsize=7.5, ncol=2)

                    if run_indiv_t1:
                        for i, (sn, df_v, rind) in enumerate(zip(names_sub, thks_sub, indiv_res)):
                            ax2.plot(wls_export, rind["n_export"], color=cmap(i), lw=1.4, label=f"{sn}")
                    ax2.plot(wls_export, n_glob, color="black", lw=2.4, ls="--", label="Global n(λ)")
                    ax2.set_title("Refractive Index n(λ)")
                    ax2.set_xlabel("Wavelength (nm)")
                    ax2.set_ylabel("n")
                    ax2.grid(True, alpha=0.3)
                    ax2.legend(fontsize=8)

                    if run_indiv_t1:
                        for i, (sn, df_v, rind) in enumerate(zip(names_sub, thks_sub, indiv_res)):
                            ax3.plot(wls_export, rind["k_export"], color=cmap(i), lw=1.4, label=f"{sn}")
                    ax3.plot(wls_export, k_glob, color="black", lw=2.4, ls="--", label="Global k(λ)")
                    ax3.set_title("Extinction Coefficient k(λ)")
                    ax3.set_xlabel("Wavelength (nm)")
                    ax3.set_ylabel("k")
                    ax3.grid(True, alpha=0.3)
                    ax3.legend(fontsize=8)
                    fig1.tight_layout()
                    st.pyplot(fig1)
                    plt.close(fig1)

                    buf_xl = io.BytesIO()
                    with pd.ExcelWriter(buf_xl, engine="openpyxl") as writer:
                        pd.DataFrame({"wavelength": wls_export, "n": n_glob, "k": k_glob}).to_excel(
                            writer, sheet_name="Global_nk", index=False
                        )
                        if run_indiv_t1:
                            comp_d = {"wavelength": wls_export, "n_Global": n_glob, "k_Global": k_glob}
                            for sn, df_v, rind in zip(names_sub, thks_sub, indiv_res):
                                tag = f"{sn}_{df_v:.1f}nm"
                                comp_d[f"n_{tag}"] = rind["n_export"]
                                comp_d[f"k_{tag}"] = rind["k_export"]
                            pd.DataFrame(comp_d).to_excel(writer, sheet_name="nk_Comparison", index=False)

                        for idx_f, (sn, df_v, odm, rg) in enumerate(
                            zip(names_sub, thks_sub, od_meas_list, glob_pf)
                        ):
                            fit_df_dict = {
                                "wavelength": wls_fit,
                                "Measured_OD": odm,
                                "Global_Fitted_OD": rg["od_fit_grid"],
                            }
                            if run_indiv_t1:
                                fit_df_dict["Indiv_Fitted_OD"] = indiv_res[idx_f]["od_fit_grid"]
                            pd.DataFrame(fit_df_dict).to_excel(
                                writer, sheet_name=f"Fit_{sn}_{df_v:.1f}nm"[:31], index=False
                            )

                    bname = os.path.splitext(uv_file.name)[0]
                    max_rms = max(r["rms"] for r in glob_pf)
                    has_bad_nk = bool(np.isnan(n_glob).any() or np.isnan(k_glob).any() or np.min(n_glob) <= 0)
                    st.session_state["nk_excel_bytes"] = buf_xl.getvalue()
                    st.session_state["nk_excel_name"] = f"{bname}_GlobalAndIndividual_nk.xlsx"
                    st.session_state["nk_sanity"] = {
                        "max_rms": max_rms,
                        "has_bad_nk": has_bad_nk,
                        "n_samples": len(thks_sub),
                        "wl_range": (float(wls_export[0]), float(wls_export[-1])),
                    }

            if st.session_state["nk_excel_bytes"] is not None:
                s_nk = st.session_state.get("nk_sanity") or {}
                render_sanity_box(
                    "Tab 1 → Tab 2 Optical Constants Handoff",
                    [
                        ("FAIL" if s_nk.get("has_bad_nk") else "PASS", f"Kramers–Kronig n(λ), k(λ) causality & positivity ({s_nk.get('wl_range', (0, 0))[0]:.0f}–{s_nk.get('wl_range', (0, 0))[1]:.0f} nm)"),
                        ("WARN" if s_nk.get("max_rms", 0.0) > 0.05 else "PASS", f"Max Global OD Fit RMS = {s_nk.get('max_rms', 0.0):.4f} across {s_nk.get('n_samples', 0)} film(s)"),
                        ("PASS", f"Cached `{st.session_state['nk_excel_name']}` in session memory for Tab 2"),
                    ],
                )
                st.download_button(
                    "📥 Download Extracted n, k (.xlsx)",
                    data=st.session_state["nk_excel_bytes"],
                    file_name=st.session_state["nk_excel_name"],
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="t1_dl_nk",
                )
# ==============================================================================
# PART 3.3/3: MODULE 2 — FILE-REFERENCED N, K RESOLVER & STACK DIAGRAM HELPERS
# ==============================================================================
def resolve_nk_dataframe(layer, base_dir="."):
    if "_nk_df" in layer and layer["_nk_df"] is not None:
        return pd.DataFrame(layer["_nk_df"])
    if "nk_inline" in layer and layer["nk_inline"] is not None:
        return pd.DataFrame(layer["nk_inline"])

    nk_file = layer.get("nk_file") or layer.get("nk_file_name")
    sheet = layer.get("sheet_name", 0)
    if nk_file:
        if (
            st.session_state.get("nk_excel_bytes") is not None
            and os.path.basename(str(nk_file)) == st.session_state.get("nk_excel_name")
        ):
            return pd.read_excel(
                io.BytesIO(st.session_state["nk_excel_bytes"]),
                sheet_name=sheet,
                engine="openpyxl",
            )
        cand_paths = [
            str(nk_file),
            os.path.join(base_dir, str(nk_file)),
            os.path.join(base_dir, os.path.basename(str(nk_file))),
        ]
        for p in cand_paths:
            if p and os.path.isfile(p):
                ext = os.path.splitext(p)[1].lower()
                if ext in (".xlsx", ".xls"):
                    return pd.read_excel(p, sheet_name=sheet, engine="openpyxl")
                return pd.read_csv(p)
    return None

def export_clean_stack_json(config):
    clean_layers = []
    for l in config["layers"]:
        d_val = l.get("d", l.get("thickness", 50.0))
        is_inf = str(d_val).strip().lower() == "inf" or (
            isinstance(d_val, (int, float)) and np.isinf(d_val)
        )
        entry = {
            "name": str(l.get("name", "Layer")),
            "d": "inf" if is_inf else float(d_val),
            "is_active": bool(l.get("is_active", l.get("active", False))),
        }
        nk_ref = l.get("nk_file") or l.get("nk_file_name")
        if nk_ref:
            entry["nk_file"] = str(nk_ref)
            entry["sheet_name"] = l.get("sheet_name", 0)
        else:
            entry["n"] = float(l.get("n", 1.0))
            entry["k"] = float(l.get("k", 0.0))
        clean_layers.append(entry)

    return {
        "stack_name": config.get("stack_name", "Device_Stack"),
        "direction": config.get("direction", "forward"),
        "nk_base_dir": config.get("nk_base_dir", "."),
        "layers": clean_layers,
    }

def render_stack_diagram(config):
    layers = config["layers"]
    direction = config.get("direction", "forward")
    plot_layers = list(reversed(layers)) if direction == "reverse" else layers

    fig, ax = plt.subplots(figsize=(7.5, max(4.5, len(plot_layers) * 0.6)), dpi=120)
    heights = [
        0.9 if str(l.get("d", l.get("thickness", 0))).lower() == "inf"
        else np.clip(0.55 + np.log10(max(float(l.get("d", l.get("thickness", 1.0))), 1.0)) * 0.35, 0.65, 1.8)
        for l in plot_layers
    ]
    palette = ["#d9edf7", "#e8eaf6", "#e0f2f1", "#fff9c4", "#ffe0b2", "#f8bbd0", "#dcedc8", "#cfd8dc"]
    y_curr = 0.0
    x_left, box_w = 1.0, 4.0

    for idx, (l, h) in enumerate(zip(plot_layers, heights)):
        d_raw = l.get("d", l.get("thickness", 0.0))
        is_inf = str(d_raw).strip().lower() == "inf"
        is_act = bool(l.get("is_active", l.get("active", False)))
        if is_act:
            fc, ec, lw = "#a5d6a7", "#1b5e20", 2.2
        elif is_inf:
            fc, ec, lw = "#eceff1", "#607d8b", 1.2
        else:
            fc, ec, lw = palette[idx % len(palette)], "#37474f", 1.2

        rect = patches.Rectangle(
            (x_left, y_curr),
            box_w,
            h,
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            hatch="///" if is_inf else None,
        )
        ax.add_patch(rect)

        if is_inf:
            d_txt = "∞ (Semi-infinite)"
        elif float(d_raw) >= 10000:
            d_txt = f"{float(d_raw)/1e6:.2f} mm ({float(d_raw):.0f} nm, inc)"
        else:
            d_txt = f"{float(d_raw):.1f} nm"

        act_txt = " [ACTIVE]" if is_act else ""
        nk_ref = l.get("nk_file") or l.get("nk_file_name")
        if nk_ref:
            src_txt = f"{os.path.basename(str(nk_ref))} (sheet={l.get('sheet_name', 0)})"
        else:
            src_txt = f"n={l.get('n', 1.0)}, k={l.get('k', 0.0)}"

        ax.text(
            x_left + box_w / 2,
            y_curr + h / 2,
            f"{l['name']}{act_txt}\n{d_txt}",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold" if is_act else "normal",
        )
        ax.text(
            x_left + box_w + 0.2,
            y_curr + h / 2,
            f"← {src_txt}",
            ha="left",
            va="center",
            fontsize=7.5,
            color="#333333",
        )
        y_curr += h

    ax.annotate(
        f"Incident Light ({direction})",
        xy=(x_left + box_w / 2, 0.0),
        xytext=(x_left + box_w / 2, -0.75),
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#d32f2f",
        arrowprops=dict(arrowstyle="->", lw=2.0, color="#d32f2f"),
    )
    ax.set_xlim(0.6, 8.8)
    ax.set_ylim(-1.1, y_curr + 0.3)
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(f"Device Stack: {config['stack_name']}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    plt.close(fig)
    return fig

# ==============================================================================
# PART 4/12: MODULE 2 — TAB 2 SANITY CHECK & STACK BUILDER UI (PART A)
# ==============================================================================
with tab2:
    st.subheader("Multilayer Optical Device Stack Builder")

    # --- TAB 2 SANITY CHECK BANNER ---
    has_t1 = st.session_state["nk_excel_bytes"] is not None
    cur_cfg = st.session_state["stack_config"]
    if has_t1:
        st.success(f"Sanity Check (Tab 1 → Tab 2): Extracted `n, k` archive `{st.session_state['nk_excel_name']}` is loaded in memory and available for any layer.")
    else:
        st.info("Sanity Check (Tab 1 → Tab 2): No Tab 1 `n, k` archive in memory yet. You can still build stacks using Constant `n, k`, File Path References, or manual file uploads.")

    col_s1, col_s2 = st.columns([1.25, 1.0])

    with col_s1:
        load_json_up = st.file_uploader(
            "Load an existing Stack (.json)", type=["json"], key="t2_json_up"
        )
        if load_json_up is not None and st.button("Load Uploaded JSON", key="t2_load_btn"):
            load_json_up.seek(0)
            loaded_cfg = json.load(load_json_up)
            norm_layers = []
            for l in loaded_cfg.get("layers", []):
                nl = dict(l)
                if "d" not in nl and "thickness" in nl:
                    nl["d"] = nl.pop("thickness")
                if "is_active" not in nl and "active" in nl:
                    nl["is_active"] = nl.pop("active")
                if "nk_file" not in nl and "nk_file_name" in nl:
                    nl["nk_file"] = nl.pop("nk_file_name")
                norm_layers.append(nl)
            loaded_cfg["layers"] = norm_layers
            st.session_state["stack_config"] = loaded_cfg
            for k in list(st.session_state.keys()):
                if k.startswith((
                    "t2_n_", "t2_d_", "t2_a_", "t2_src_", "t2_nv_", "t2_kv_",
                    "t2_fref_", "t2_fsh_", "t2_num_int", "t2_stk_name", "t2_dir", "t2_bdir"
                )):
                    del st.session_state[k]
            st.rerun()

        if st.session_state["stack_config"] is None:
            st.session_state["stack_config"] = {
                "stack_name": "Ag_Cavity_PM6_Y7",
                "direction": "forward",
                "nk_base_dir": ".",
                "layers": [
                    {"name": "Air (Front)", "d": "inf", "n": 1.0, "k": 0.0},
                    {"name": "Ag Top Mirror", "d": 30.0, "n": 0.13, "k": 4.0},
                    {"name": "ZnO ETL", "d": 25.0, "n": 1.95, "k": 0.0},
                    {"name": "PM6:Y7 Active", "d": 85.0, "n": 1.95, "k": 0.65, "is_active": True},
                    {"name": "MoO3 HTL", "d": 10.0, "n": 2.10, "k": 0.0},
                    {"name": "Ag Bottom Mirror", "d": 100.0, "n": 0.13, "k": 4.0},
                    {"name": "Air (Back)", "d": "inf", "n": 1.0, "k": 0.0},
                ],
            }

        cfg = st.session_state["stack_config"]
        c_meta1, c_meta2 = st.columns([1.4, 1.0])
        stk_name_val = c_meta1.text_input("Stack Name", value=cfg.get("stack_name", "Device_Stack"), key="t2_stk_name")
        nk_base_dir_val = c_meta2.text_input(
            "n, k Files Folder Path",
            value=cfg.get("nk_base_dir", "."),
            help="Folder where referenced n, k .xlsx/.csv files live on disk.",
            key="t2_bdir",
        )
        dir_val = st.radio(
            "Light Direction",
            ["forward", "reverse"],
            index=0 if cfg.get("direction", "forward") == "forward" else 1,
            horizontal=True,
            key="t2_dir",
        )

        st.markdown("#### Configure Interior Layers")
        interior = [
            l for l in cfg["layers"]
            if str(l.get("d", l.get("thickness", ""))).strip().lower() != "inf"
        ]
        if not interior:
            interior = [{"name": "Layer_1", "d": 50.0, "n": 1.5, "k": 0.0}]

        num_int = st.number_input(
            "Number of Interior Layers", min_value=1, max_value=15, value=len(interior), key="t2_num_int"
        )
        while len(interior) < num_int:
            interior.append({"name": f"Layer_{len(interior)+1}", "d": 50.0, "n": 1.5, "k": 0.0})
        interior = interior[: int(num_int)]
# ==============================================================================
# PART 5/12: MODULE 2 — TAB 2 LAYER EDITOR LOOP, DIAGRAM & JSON EXPORT
# ==============================================================================
        updated_interior = []
        for idx, lay in enumerate(interior):
            d_init = float(lay.get("d", lay.get("thickness", 50.0)))
            act_init = bool(lay.get("is_active", lay.get("active", False)))
            existing_ref = lay.get("nk_file") or lay.get("nk_file_name")

            with st.expander(f"Layer {idx+1}: {lay['name']} ({d_init:.1f} nm)", expanded=False):
                l_name = st.text_input("Name", value=lay["name"], key=f"t2_n_{idx}")
                l_d = st.number_input("Thickness (nm)", min_value=0.1, max_value=2e6, value=d_init, key=f"t2_d_{idx}")
                is_act = st.checkbox("Active Light-Absorbing Layer", value=act_init, key=f"t2_a_{idx}")

                src_opts = ["Constant n, k", "File Path Reference (.xlsx/.csv)", "Upload n, k File (.xlsx/.csv)"]
                if st.session_state["nk_excel_bytes"] is not None:
                    src_opts.append("Use Tab 1 Extracted n, k")

                default_src_idx = 1 if existing_ref else 0
                src_mode = st.radio("Optical Constants Source", src_opts, index=default_src_idx, key=f"t2_src_{idx}")

                entry = {"name": l_name, "d": float(l_d), "is_active": bool(is_act)}
                if src_mode == "Constant n, k":
                    c_n, c_k = st.columns(2)
                    entry["n"] = c_n.number_input("n", value=float(lay.get("n", 1.5)), key=f"t2_nv_{idx}")
                    entry["k"] = c_k.number_input("k", value=float(lay.get("k", 0.0)), key=f"t2_kv_{idx}")

                elif src_mode == "File Path Reference (.xlsx/.csv)":
                    c_fp, c_fs = st.columns([2, 1])
                    f_ref = c_fp.text_input(
                        "File Name or Path",
                        value=str(existing_ref or ""),
                        placeholder="e.g. PM6_Y7_nk.xlsx",
                        key=f"t2_fref_{idx}",
                    )
                    sh_raw = c_fs.text_input(
                        "Sheet Name / Index",
                        value=str(lay.get("sheet_name", 0)),
                        key=f"t2_fsh_{idx}",
                    )
                    sh_val = int(sh_raw) if sh_raw.strip().isdigit() else sh_raw.strip()
                    entry["nk_file"] = f_ref.strip()
                    entry["sheet_name"] = sh_val
                    test_df = resolve_nk_dataframe(entry, base_dir=nk_base_dir_val)
                    if test_df is not None:
                        st.caption(f"✅ Resolved `{os.path.basename(f_ref)}` ({len(test_df)} rows)")
                    elif f_ref.strip():
                        st.warning(f"⚠️ File not found at `{f_ref}` (check folder path above or upload below).")

                elif src_mode == "Use Tab 1 Extracted n, k":
                    xl_t1 = pd.ExcelFile(io.BytesIO(st.session_state["nk_excel_bytes"]), engine="openpyxl")
                    sh_t1 = st.selectbox("Sheet", xl_t1.sheet_names, key=f"t2_t1sh_{idx}")
                    df_nk = pd.read_excel(io.BytesIO(st.session_state["nk_excel_bytes"]), sheet_name=sh_t1, engine="openpyxl")
                    entry["nk_file"] = st.session_state["nk_excel_name"]
                    entry["sheet_name"] = sh_t1
                    entry["_nk_df"] = df_nk.to_dict(orient="list")

                else:  # Upload n, k File (.xlsx/.csv)
                    up_nk = st.file_uploader("Upload n, k (.xlsx/.csv)", type=["xlsx", "xls", "csv"], key=f"t2_up_{idx}")
                    if up_nk is not None:
                        up_nk.seek(0)
                        ext = os.path.splitext(up_nk.name)[1].lower()
                        if ext in (".xlsx", ".xls"):
                            xl_u = pd.ExcelFile(up_nk, engine="openpyxl")
                            sh_u = st.selectbox("Sheet", xl_u.sheet_names, key=f"t2_ush_{idx}") if len(xl_u.sheet_names) > 1 else 0
                            up_nk.seek(0)
                            df_nk = pd.read_excel(up_nk, sheet_name=sh_u, engine="openpyxl")
                        else:
                            sh_u = 0
                            df_nk = pd.read_csv(up_nk)
                        entry["nk_file"] = up_nk.name
                        entry["sheet_name"] = sh_u
                        entry["_nk_df"] = df_nk.to_dict(orient="list")
                    elif "_nk_df" in lay:
                        entry["nk_file"] = existing_ref or "uploaded_nk"
                        entry["sheet_name"] = lay.get("sheet_name", 0)
                        entry["_nk_df"] = lay["_nk_df"]
                    elif existing_ref:
                        entry["nk_file"] = existing_ref
                        entry["sheet_name"] = lay.get("sheet_name", 0)
                    else:
                        entry["n"] = float(lay.get("n", 1.5))
                        entry["k"] = float(lay.get("k", 0.0))

                updated_interior.append(entry)

        front_layer = cfg["layers"][0] if str(cfg["layers"][0].get("d", "")).lower() == "inf" else {"name": "Air (Front)", "d": "inf", "n": 1.0, "k": 0.0}
        back_layer = cfg["layers"][-1] if str(cfg["layers"][-1].get("d", "")).lower() == "inf" else {"name": "Air (Back)", "d": "inf", "n": 1.0, "k": 0.0}

        new_cfg = {
            "stack_name": stk_name_val,
            "direction": dir_val,
            "nk_base_dir": nk_base_dir_val,
            "layers": [front_layer] + updated_interior + [back_layer],
        }
        st.session_state["stack_config"] = new_cfg

    with col_s2:
        st.pyplot(render_stack_diagram(st.session_state["stack_config"]))

        # --- TAB 2 → TAB 3 HANDOFF SANITY CHECK ---
        active_cnt = sum(1 for l in updated_interior if l.get("is_active"))
        missing_refs = [
            l["name"] for l in updated_interior
            if l.get("nk_file") and resolve_nk_dataframe(l, base_dir=nk_base_dir_val) is None
        ]
        if missing_refs:
            st.error(f"Sanity Check (Tab 2 → Tab 3): Unresolved `n, k` file(s) for layer(s): {', '.join(missing_refs)}. Fix paths or upload files before running Tab 3.")
        elif active_cnt == 0:
            st.warning("Sanity Check (Tab 2 → Tab 3): No layer is marked as `[ACTIVE]`. Tab 3 will auto-guess the middle/organic layer.")
        else:
            st.success(f"Sanity Check (Tab 2 → Tab 3): Stack `{stk_name_val}` synced ({len(updated_interior)} interior layers, {active_cnt} active, all `n, k` sources resolved).")

        clean_export_dict = export_clean_stack_json(st.session_state["stack_config"])
        json_str = json.dumps(clean_export_dict, indent=2)
        safe_s = re.sub(r"[^\w\-]+", "_", st.session_state["stack_config"]["stack_name"]).strip("_") or "stack"
        st.download_button(
            "📥 Download Stack Configuration (.json)",
            data=json_str,
            file_name=f"{safe_s}.json",
            mime="application/json",
            key="t2_dl_json",
        )
# ==============================================================================
# PART 6/12: MODULE 3 — 3D TMM SIMULATOR & 4-BRANCH POLARITON TRACKING HELPERS
# ==============================================================================
def get_complex_nk_from_layer(layer, wavelengths, base_dir="."):
    df = resolve_nk_dataframe(layer, base_dir=base_dir)
    if df is not None:
        df = df.copy()
        df.columns = [str(col).strip().lower() for col in df.columns]
        wl_col = next((c for c in df.columns if c in ("wavelength", "wavelenght", "wl", "lambda", "nm")), df.columns[0])
        n_col = next((c for c in df.columns if c in ("n", "n_val", "refractive")), df.columns[1])
        k_col = next((c for c in df.columns if c in ("k", "k_val", "extinction")), df.columns[2])
        df = (
            df[[wl_col, n_col, k_col]]
            .apply(pd.to_numeric, errors="coerce")
            .dropna()
            .sort_values(by=wl_col)
            .drop_duplicates(subset=wl_col)
        )
        wl_d = df[wl_col].values.astype(float)
        if np.max(wl_d) < 50.0:
            wl_d *= 1000.0
        n_vals = np.maximum(
            interp1d(wl_d, df[n_col].values.astype(float), kind="linear", bounds_error=False, fill_value="extrapolate")(wavelengths),
            1e-4,
        )
        k_vals = np.maximum(
            interp1d(wl_d, df[k_col].values.astype(float), kind="linear", bounds_error=False, fill_value="extrapolate")(wavelengths),
            0.0,
        )
        return n_vals + 1j * k_vals

    if layer.get("nk_file") or layer.get("nk_file_name"):
        raise FileNotFoundError(
            f"Layer '{layer.get('name')}' references file '{layer.get('nk_file') or layer.get('nk_file_name')}', "
            f"which could not be found in '{base_dir}'. Upload the file in Tab 2 or update 'n, k Files Folder Path'."
        )

    n_vals = np.full_like(wavelengths, max(float(layer.get("n", 1.0)), 1e-4), dtype=float)
    k_vals = np.full_like(wavelengths, max(float(layer.get("k", 0.0)), 0.0), dtype=float)
    return n_vals + 1j * k_vals

def exact_unpolarized_tmm(nk_matrix, d_list, c_list, th_rad, wavelengths, need_layers=True):
    W = len(wavelengths)
    M = len(d_list)
    R_unpol = np.zeros(W)
    T_unpol = np.zeros(W)
    A_lay_unpol = np.zeros((M, W)) if need_layers else None
    for w, lam in enumerate(wavelengths):
        n_list = nk_matrix[:, w].tolist()
        r_val, t_val = 0.0, 0.0
        for pol in ("s", "p"):
            res = tmm.inc_tmm(pol, n_list, d_list, c_list, th_0=th_rad, lam_vac=float(lam))
            r_val += 0.5 * float(res["R"])
            t_val += 0.5 * float(res["T"])
            if need_layers:
                lay_vec = np.array(tmm.inc_absorp_in_each_layer(res), dtype=float)
                lay_vec[0] = 0.0
                lay_vec[-1] = 0.0
                A_lay_unpol[:, w] += 0.5 * lay_vec
        R_unpol[w] = np.clip(r_val, 0.0, 1.0)
        T_unpol[w] = np.clip(t_val, 0.0, 1.0)
    A_tot_unpol = np.maximum(0.0, 1.0 - R_unpol - T_unpol)
    if need_layers:
        A_lay_unpol = np.maximum(0.0, A_lay_unpol)
    return R_unpol, T_unpol, A_tot_unpol, A_lay_unpol

def parabolic_extrema_wl(wls, y_arr, idx):
    if idx <= 0 or idx >= len(y_arr) - 1:
        return float(wls[idx])
    y0, y1, y2 = float(y_arr[idx - 1]), float(y_arr[idx]), float(y_arr[idx + 1])
    denom = 2.0 * (y0 - 2.0 * y1 + y2)
    if abs(denom) < 1e-9:
        return float(wls[idx])
    delta = np.clip((y0 - y2) / denom, -0.5, 0.5)
    return float(wls[idx]) + delta * float(wls[1] - wls[0])

def detect_exciton_peaks(wavelengths, k_active):
    m_ex2 = (wavelengths >= 760.0) & (wavelengths <= 865.0)
    wl_ex2 = float(wavelengths[m_ex2][int(np.argmax(k_active[m_ex2]))]) if np.any(m_ex2) else 820.0
    m_ex1 = (wavelengths >= 605.0) & (wavelengths <= 655.0)
    wl_ex1 = float(wavelengths[m_ex1][int(np.argmax(k_active[m_ex1]))]) if np.any(m_ex1) else 626.0
    m_ex3 = (wavelengths >= 545.0) & (wavelengths <= min(598.0, wl_ex1 - 22.0))
    if np.any(m_ex3):
        sub_w, sub_k = wavelengths[m_ex3], k_active[m_ex3]
        pks, props = find_peaks(sub_k, prominence=0.005)
        if len(pks) > 0:
            wl_ex3 = float(sub_w[pks[int(np.argmax(props["prominences"]))]])
        else:
            d2k = np.gradient(np.gradient(sub_k, sub_w), sub_w)
            wl_ex3 = float(sub_w[int(np.argmin(d2k))])
    else:
        wl_ex3 = wl_ex1 - 50.0
    return wl_ex3, wl_ex1, wl_ex2

def get_branch_windows(wavelengths, wl_ex3, wl_ex1, wl_ex2):
    w_min, w_max = float(wavelengths[0]), float(wavelengths[-1])
    up_mask = (wavelengths >= max(w_min + 25.0, 460.0)) & (wavelengths <= wl_ex3 - 10.0)
    mp2_mask = (wavelengths >= wl_ex3 - 4.0) & (wavelengths <= wl_ex1 + 2.0)
    mp1_mask = (wavelengths >= wl_ex1 + 10.0) & (wavelengths <= wl_ex2 - 25.0)
    lp_mask = (wavelengths >= wl_ex2 + 15.0) & (wavelengths <= min(w_max - 10.0, 1090.0))
    return (
        ("UP", up_mask, 8.0, 0.8),
        ("MP2", mp2_mask, 6.0, 0.15),
        ("MP1", mp1_mask, 8.0, 0.8),
        ("LP", lp_mask, 10.0, 1.0),
    )

def detect_mp2_shoulder(sub_wls, sub_sig):
    if len(sub_wls) < 5 or (float(np.max(sub_sig)) - float(np.min(sub_sig))) < 2.5:
        return np.nan, 0.0
    d2 = -np.gradient(np.gradient(sub_sig, sub_wls), sub_wls)
    d2_in, w_in = d2[1:-1], sub_wls[1:-1]
    pks, props = find_peaks(d2_in, prominence=0.012)
    if len(pks) > 0:
        return float(w_in[pks[int(np.argmax(props["prominences"]))]]), 2.5
    return np.nan, 0.0

def track_polaritons_3d(cube_3d, wavelengths, wl_ex3, wl_ex1, wl_ex2, mode="dip"):
    n_ang, _, n_thk = cube_3d.shape
    signal_3d = -cube_3d if mode == "dip" else cube_3d
    windows = get_branch_windows(wavelengths, wl_ex3, wl_ex1, wl_ex2)
    wl_dict = {b: np.full((n_ang, n_thk), np.nan) for b, _, _, _ in windows}
    wt_dict = {b: np.zeros((n_ang, n_thk)) for b, _, _, _ in windows}

    for ti in range(n_thk):
        for b_name, mask, base_w, min_prom in windows:
            sub_wls = wavelengths[mask]
            if len(sub_wls) < 3:
                continue
            prev_wl = None
            for ai in range(n_ang):
                sub_sig = signal_3d[ai, mask, ti]
                ext_idx, props = find_peaks(sub_sig, prominence=min_prom)
                if len(ext_idx) > 0:
                    cand_wls = np.array([parabolic_extrema_wl(sub_wls, sub_sig, idx) for idx in ext_idx])
                    proms = props["prominences"]
                    if prev_wl is not None:
                        valid = (cand_wls <= prev_wl + 4.0) & (cand_wls >= prev_wl - 32.0)
                        if np.any(valid):
                            v_idx = np.where(valid)[0]
                            pick = int(v_idx[np.argmax(proms[v_idx])])
                        else:
                            pick = int(np.argmax(proms))
                    elif b_name == "UP" and len(cand_wls) > 1:
                        strong = proms >= 0.45 * np.max(proms)
                        c_idx = np.where(strong)[0]
                        pick = int(c_idx[np.argmax(cand_wls[c_idx])])
                    else:
                        pick = int(np.argmax(proms))
                    chosen = float(cand_wls[pick])
                    wl_dict[b_name][ai, ti] = chosen
                    wt_dict[b_name][ai, ti] = base_w * np.clip(float(proms[pick]) / 20.0, 0.25, 1.5)
                    prev_wl = chosen
                elif b_name == "MP2":
                    sh_wl, sh_wt = detect_mp2_shoulder(sub_wls, sub_sig)
                    if sh_wt > 0.0 and not np.isnan(sh_wl):
                        wl_dict[b_name][ai, ti] = sh_wl
                        wt_dict[b_name][ai, ti] = sh_wt
                        prev_wl = sh_wl
    return wl_dict, wt_dict

def compute_efield_profile(n_list, d_list, c_list, th_rad, lam_vac):
    coh_indices = [i for i, (d, c) in enumerate(zip(d_list, c_list)) if not np.isinf(d) and c == "c"]
    if not coh_indices:
        return np.array([0.0]), np.array([0.0]), []
    start_i = max(0, coh_indices[0] - 1)
    end_i = min(len(d_list) - 1, coh_indices[-1] + 1)
    sub_n = [n_list[start_i]] + [n_list[i] for i in coh_indices] + [n_list[end_i]]
    sub_d = [np.inf] + [float(d_list[i]) for i in coh_indices] + [np.inf]
    sin_th_local = np.real(n_list[0]) * np.sin(th_rad) / max(np.real(sub_n[0]), 1e-6)
    th_local = np.arcsin(np.clip(sin_th_local, -0.999, 0.999))

    z_pts, e2_pts = np.array([]), np.array([])
    for pol in ("s", "p"):
        coh_data = tmm.coh_tmm(pol, sub_n, sub_d, th_0=th_local, lam_vac=lam_vac)
        z_tmp, e2_tmp, z_c = [], [], 0.0
        for idx_in_sub, orig_idx in enumerate(coh_indices, start=1):
            thick = sub_d[idx_in_sub]
            for ds in np.linspace(0.0, thick, max(12, int(thick / 1.5))):
                pos = tmm.position_resolved(idx_in_sub, ds, coh_data)
                z_tmp.append(z_c + ds)
                e2_tmp.append(np.abs(pos["Ey"]) ** 2 if pol == "s" else (np.abs(pos["Ex"]) ** 2 + np.abs(pos["Ez"]) ** 2))
            z_c += thick
        if pol == "s":
            z_pts, e2_pts = np.array(z_tmp), 0.5 * np.array(e2_tmp)
        else:
            e2_pts += 0.5 * np.array(e2_tmp)

    boundaries, z_c = [], 0.0
    for orig_idx in coh_indices:
        thick = float(d_list[orig_idx])
        boundaries.append((z_c, z_c + thick, orig_idx))
        z_c += thick
    return z_pts, e2_pts, boundaries

# ==============================================================================
# PART 7A: MODULE 3 — TAB 3 INCOMING SANITY CHECK & 3D TMM SWEEP COMPUTATION
# ==============================================================================
with tab3:
    st.subheader("3D Unpolarized TMM Optical Simulator & 4-Branch Polariton Detector")
    cfg_t3 = st.session_state["stack_config"]
    base_dir_t3 = cfg_t3.get("nk_base_dir", ".")

    # --- TAB 3 INCOMING STACK SANITY CHECK ---
    summary_rows = []
    unresolved_layers = []
    for idx_l, l in enumerate(cfg_t3["layers"]):
        df_chk = resolve_nk_dataframe(l, base_dir=base_dir_t3)
        ref_name = l.get("nk_file") or l.get("nk_file_name")
        if df_chk is not None:
            src_status = f"✅ File: {os.path.basename(str(ref_name))} ({len(df_chk)} pts)"
        elif ref_name:
            src_status = f"❌ Missing File: {ref_name}"
            unresolved_layers.append(l["name"])
        else:
            src_status = f"Constant (n={l.get('n', 1.0)}, k={l.get('k', 0.0)})"
        summary_rows.append({
            "Order": idx_l,
            "Layer": l["name"],
            "d (nm)": l.get("d", l.get("thickness")),
            "Active": "✅" if l.get("is_active", l.get("active", False)) else "",
            "Optical Constants": src_status,
        })

    if unresolved_layers:
        st.error(
            f"Sanity Check (Tab 2 → Tab 3): Missing `n, k` files for: **{', '.join(unresolved_layers)}**. "
            f"Go back to Tab 2 to verify 'n, k Files Folder Path' (`{base_dir_t3}`) or upload the files."
        )
    else:
        st.success(
            f"Sanity Check (Tab 2 → Tab 3): Active stack **`{cfg_t3['stack_name']}`** "
            f"(`{cfg_t3.get('direction', 'forward')}`, {len(cfg_t3['layers'])} total layers) verified and ready."
        )

    with st.expander("📋 Inspect Verified Stack Table Before Running", expanded=False):
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    col_t3_a, col_t3_b, col_t3_c = st.columns(3)
    wl_step_t3 = col_t3_a.selectbox("Wavelength Step (nm)", [1.0, 2.0, 5.0], index=1, key="t3_wls")
    thk_range_t3 = col_t3_b.slider("Active Thickness Sweep (nm)", 30, 190, (40, 150), step=5, key="t3_thk")
    ang_max_t3 = col_t3_c.slider("Max Incidence Angle (deg)", 10, 70, 60, step=5, key="t3_ang")
    run_adj_t3 = st.checkbox(
        "Compute adjacent transport layer sweeps (Pre-Layer & Post-Layer)",
        value=True,
        key="t3_adj_chk",
    )

    if st.button("⚡ Run 3D TMM Sweep & Polariton Tracking", type="primary", key="t3_run"):
        layers = []
        for l in cfg_t3["layers"]:
            lc = dict(l)
            d_raw = lc.get("d", lc.get("thickness", 0.0))
            lc["d"] = (
                np.inf
                if str(d_raw).strip().lower() == "inf" or np.isinf(float(d_raw))
                else float(d_raw)
            )
            layers.append(lc)
        if cfg_t3.get("direction", "forward") == "reverse":
            layers = list(reversed(layers))
        layers[0]["d"], layers[-1]["d"] = np.inf, np.inf

        act_idx = next(
            (
                i for i, l in enumerate(layers)
                if l.get("is_active", False) or l.get("active", False)
                or any(tag in l["name"].lower() for tag in ("pm6", "y6", "y7", "active", "bhj", "blend"))
            ),
            len(layers) // 2,
        )
        act_name = layers[act_idx]["name"]
        saved_act_d = float(layers[act_idx]["d"])

        pre_idx = act_idx - 1 if (act_idx - 1 >= 1 and not np.isinf(layers[act_idx - 1]["d"])) else None
        post_idx = act_idx + 1 if (act_idx + 1 < len(layers) - 1 and not np.isinf(layers[act_idx + 1]["d"])) else None
        pre_name = layers[pre_idx]["name"] if pre_idx is not None else "Pre-Layer"
        pre_d_nom = float(layers[pre_idx]["d"]) if pre_idx is not None else 0.0
        post_name = layers[post_idx]["name"] if post_idx is not None else "Post-Layer"
        post_d_nom = float(layers[post_idx]["d"]) if post_idx is not None else 0.0

        min_wl, max_wl = 300.0, 1000.0
        for l in layers:
            df_tmp = resolve_nk_dataframe(l, base_dir=base_dir_t3)
            if df_tmp is not None:
                df_tmp = df_tmp.copy()
                df_tmp.columns = [str(col).strip().lower() for col in df_tmp.columns]
                wl_c = next(
                    (c for c in df_tmp.columns if c in ("wavelength", "wavelenght", "wl", "lambda", "nm")),
                    df_tmp.columns[0],
                )
                w_arr = pd.to_numeric(df_tmp[wl_c], errors="coerce").dropna().values.astype(float)
                if len(w_arr) > 0:
                    if np.max(w_arr) < 50.0:
                        w_arr *= 1000.0
                    min_wl = max(min_wl, float(np.min(w_arr)))
                    max_wl = min(max_wl, max(1000.0, float(np.max(w_arr))))

        wavelengths = np.arange(np.ceil(min_wl), np.floor(max_wl) + 1e-6, wl_step_t3)
        thicknesses = np.arange(float(thk_range_t3[0]), float(thk_range_t3[1]) + 1e-6, 2.0)
        angles_deg = np.arange(0.0, float(ang_max_t3) + 1e-6, 5.0)

        try:
            nk_matrix = np.array([get_complex_nk_from_layer(l, wavelengths, base_dir=base_dir_t3) for l in layers])
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()

        base_d_list = [l["d"] for l in layers]
        c_list = ["i" if (np.isinf(d) or d >= 10000.0) else "c" for d in base_d_list]

        wl_ex3, wl_ex1, wl_ex2 = detect_exciton_peaks(wavelengths, nk_matrix[act_idx].imag)
        n_ang, n_wl, n_thk, n_layers = len(angles_deg), len(wavelengths), len(thicknesses), len(layers)

        R_3d = np.zeros((n_ang, n_wl, n_thk))
        T_3d = np.zeros((n_ang, n_wl, n_thk))
        A_act_3d = np.zeros((n_ang, n_wl, n_thk))
        A_tot_3d = np.zeros((n_ang, n_wl, n_thk))
        A_layers_4d = np.zeros((n_layers, n_ang, n_wl, n_thk))

        pbar = st.progress(0, text="Computing Primary 3D TMM Cube...")
        for a_i, th_d in enumerate(angles_deg):
            th_r = np.deg2rad(th_d)
            for t_i, d_v in enumerate(thicknesses):
                dl = list(base_d_list)
                dl[act_idx] = d_v
                rv, tv, atv, alv = exact_unpolarized_tmm(
                    nk_matrix, dl, c_list, th_r, wavelengths, need_layers=True
                )
                R_3d[a_i, :, t_i] = rv * 100.0
                T_3d[a_i, :, t_i] = tv * 100.0
                A_tot_3d[a_i, :, t_i] = atv * 100.0
                A_layers_4d[:, a_i, :, t_i] = alv * 100.0
                A_act_3d[a_i, :, t_i] = A_layers_4d[act_idx, a_i, :, t_i]
            pbar.progress((a_i + 1) / n_ang, text=f"Primary sweep: angle {th_d:.0f}° / {angles_deg[-1]:.0f}°")
# ==============================================================================
# PART 7B: MODULE 3 — TAB 3 POLARITON TRACKING, ADJACENT SWEEPS & .NPZ EXPORT
# ==============================================================================
        has_nan = bool(np.isnan(R_3d).any() or np.isnan(T_3d).any() or np.isnan(A_layers_4d).any())
        energy_err = float(np.max(np.abs((R_3d + T_3d + np.sum(A_layers_4d, axis=0)) - 100.0)))
        peak_act_abs = float(np.max(A_act_3d))

        r_dips_wl, r_dips_wt = track_polaritons_3d(R_3d, wavelengths, wl_ex3, wl_ex1, wl_ex2, mode="dip")
        a_pks_wl, a_pks_wt = track_polaritons_3d(A_act_3d, wavelengths, wl_ex3, wl_ex1, wl_ex2, mode="peak")
        adj_sweeps = {}
        if run_adj_t3:
            adj_targets = [
                x for x in ((pre_idx, pre_name, pre_d_nom), (post_idx, post_name, post_d_nom))
                if x[0] is not None
            ]
            for adj_i, adj_name, adj_d_nom in adj_targets:
                d_max_adj = max(46.0, round(adj_d_nom * 2.5 / 2.0) * 2.0)
                d_grid_adj = np.arange(2.0, d_max_adj + 1e-6, 2.0)
                R_adj = np.zeros((n_ang, n_wl, len(d_grid_adj)))
                A_act_adj = np.zeros((n_ang, n_wl, len(d_grid_adj)))
                for a_i, th_d in enumerate(angles_deg):
                    th_r = np.deg2rad(th_d)
                    for k_i, d_adj_v in enumerate(d_grid_adj):
                        dl = list(base_d_list)
                        dl[adj_i] = d_adj_v
                        rv, _, _, alv = exact_unpolarized_tmm(
                            nk_matrix, dl, c_list, th_r, wavelengths, need_layers=True
                        )
                        R_adj[a_i, :, k_i] = rv * 100.0
                        A_act_adj[a_i, :, k_i] = alv[act_idx] * 100.0
                    pbar.progress(
                        (a_i + 1) / n_ang,
                        text=f"Adjacent sweep [{adj_name}]: angle {th_d:.0f}° / {angles_deg[-1]:.0f}°",
                    )
                adj_sweeps[adj_name] = {
                    "layer_idx": adj_i,
                    "d_nom": adj_d_nom,
                    "d_grid": d_grid_adj,
                    "R_3d": R_adj,
                    "A_act_3d": A_act_adj,
                }
        pbar.empty()

        st.session_state["tmm_cube"] = {
            "stack_name": cfg_t3["stack_name"],
            "act_name": act_name,
            "act_idx": act_idx,
            "saved_act_d": saved_act_d,
            "pre_idx": pre_idx,
            "pre_name": pre_name,
            "pre_d_nom": pre_d_nom,
            "post_idx": post_idx,
            "post_name": post_name,
            "post_d_nom": post_d_nom,
            "adj_sweeps": adj_sweeps,
            "energy_err": energy_err,
            "peak_act_abs": peak_act_abs,
            "has_nan": has_nan,
            "layer_names": [l["name"] for l in layers],
            "base_d_list": base_d_list,
            "c_list": c_list,
            "nk_matrix": nk_matrix,
            "wavelengths": wavelengths,
            "thicknesses": thicknesses,
            "angles_deg": angles_deg,
            "R_3d": R_3d,
            "T_3d": T_3d,
            "A_act_3d": A_act_3d,
            "A_tot_3d": A_tot_3d,
            "A_layers_4d": A_layers_4d,
            "wl_ex3": wl_ex3,
            "wl_ex1": wl_ex1,
            "wl_ex2": wl_ex2,
            "wl_up_tmm": r_dips_wl["UP"],
            "wl_mp2_tmm": r_dips_wl["MP2"],
            "wl_mp1_tmm": r_dips_wl["MP1"],
            "wl_mp_tmm": r_dips_wl["MP1"],
            "wl_lp_tmm": r_dips_wl["LP"],
            "W_up_r": r_dips_wt["UP"],
            "W_mp2_r": r_dips_wt["MP2"],
            "W_mp1_r": r_dips_wt["MP1"],
            "W_mp_r": r_dips_wt["MP1"],
            "W_lp_r": r_dips_wt["LP"],
            "wl_up_abs": a_pks_wl["UP"],
            "wl_mp2_abs": a_pks_wl["MP2"],
            "wl_mp1_abs": a_pks_wl["MP1"],
            "wl_lp_abs": a_pks_wl["LP"],
            "W_up_a": a_pks_wt["UP"],
            "W_mp2_a": a_pks_wt["MP2"],
            "W_mp1_a": a_pks_wt["MP1"],
            "W_lp_a": a_pks_wt["LP"],
        }
        st.session_state["cho3_fit"] = None

    if st.session_state["tmm_cube"] is not None:
        cube = st.session_state["tmm_cube"]
        if cube.get("has_nan", False) or cube.get("energy_err", 0.0) > 1e-2:
            st.error(
                f"Sanity Check (Tab 3 → Tab 4): Warning — Energy conservation error = `{cube.get('energy_err', 0.0):.4f}%`, "
                f"NaN detected = `{cube.get('has_nan')}`."
            )
        else:
            st.success(
                f"**Sanity Check (Tab 3 → Tab 4): 3D TMM Cube Validated** — Ready for Tab 4 (3×3 CHO Plotter Studio)\n\n"
                f"* **Active Layer:** `{cube['act_name']}` ({cube['thicknesses'][0]:.0f}–{cube['thicknesses'][-1]:.0f} nm) | "
                f"**Adjacent Layers:** `{cube.get('pre_name', 'None')}` & `{cube.get('post_name', 'None')}`\n"
                f"* **Wavelength Grid:** {cube['wavelengths'][0]:.1f}–{cube['wavelengths'][-1]:.1f} nm "
                f"({len(cube['wavelengths'])} pts) | **Angles:** 0–{cube['angles_deg'][-1]:.0f}°\n"
                f"* **Detected Excitons:** Ex3 = {cube['wl_ex3']:.0f} nm ({HC_EV_NM/cube['wl_ex3']:.2f} eV), "
                f"Ex1 = {cube['wl_ex1']:.0f} nm ({HC_EV_NM/cube['wl_ex1']:.2f} eV), "
                f"Ex2 = {cube['wl_ex2']:.0f} nm ({HC_EV_NM/cube['wl_ex2']:.2f} eV)\n"
                f"* **Energy Balance:** Max |R + T + ΣA − 100%| = `{cube.get('energy_err', 0.0):.4f}%` | "
                f"Peak Active Abs = `{cube.get('peak_act_abs', float(np.max(cube['A_act_3d']))):.1f}%`"
            )

        adj_sweeps = cube.get("adj_sweeps", {})
        adj_keys = list(adj_sweeps.keys())
        adj_save_dict = {
            "pre_idx": -1 if cube.get("pre_idx") is None else int(cube["pre_idx"]),
            "post_idx": -1 if cube.get("post_idx") is None else int(cube["post_idx"]),
            "adj_names": np.array(adj_keys, dtype=object),
        }
        for k_i, k_name in enumerate(adj_keys):
            adj_save_dict[f"adj_d_grid_{k_i}"] = adj_sweeps[k_name]["d_grid"]
            adj_save_dict[f"adj_R_3d_{k_i}"] = adj_sweeps[k_name]["R_3d"]
            adj_save_dict[f"adj_A_3d_{k_i}"] = adj_sweeps[k_name]["A_act_3d"]

        npz_buf = io.BytesIO()
        np.savez_compressed(
            npz_buf,
            stack_name=cube["stack_name"],
            act_name=cube["act_name"],
            act_idx=cube["act_idx"],
            layer_names=np.array(cube["layer_names"], dtype=object),
            base_d_list=np.array(cube["base_d_list"], dtype=float),
            nk_matrix=cube["nk_matrix"],
            wavelengths=cube["wavelengths"],
            thicknesses=cube["thicknesses"],
            angles_deg=cube["angles_deg"],
            R_3d=cube["R_3d"],
            T_3d=cube.get("T_3d", np.zeros_like(cube["R_3d"])),
            A_act_3d=cube["A_act_3d"],
            A_tot_3d=cube["A_tot_3d"],
            A_layers_4d=cube.get("A_layers_4d", np.zeros((1, 1, 1, 1))),
            wl_ex3=cube["wl_ex3"],
            wl_ex1=cube["wl_ex1"],
            wl_ex2=cube["wl_ex2"],
            wl_up_tmm=cube["wl_up_tmm"],
            wl_mp2_tmm=cube["wl_mp2_tmm"],
            wl_mp1_tmm=cube["wl_mp1_tmm"],
            wl_mp_tmm=cube["wl_mp1_tmm"],
            wl_lp_tmm=cube["wl_lp_tmm"],
            W_up_r=cube["W_up_r"],
            W_mp2_r=cube["W_mp2_r"],
            W_mp1_r=cube["W_mp1_r"],
            W_mp_r=cube["W_mp1_r"],
            W_lp_r=cube["W_lp_r"],
            wl_up_abs=cube["wl_up_abs"],
            wl_mp2_abs=cube["wl_mp2_abs"],
            wl_mp1_abs=cube["wl_mp1_abs"],
            wl_lp_abs=cube["wl_lp_abs"],
            W_up_a=cube["W_up_a"],
            W_mp2_a=cube["W_mp2_a"],
            W_mp1_a=cube["W_mp1_a"],
            W_lp_a=cube["W_lp_a"],
            **adj_save_dict,
        )
        safe_s3 = re.sub(r"[^\w\-]+", "_", str(cube["stack_name"])).strip("_") or "stack"
        st.download_button(
            "📥 Download 3D TMM Cube (.npz)",
            data=npz_buf.getvalue(),
            file_name=f"{safe_s3}_TMM_Cube.npz",
            mime="application/octet-stream",
            key="t3_dl_npz",
        )
# ==============================================================================
# PART 8A: MODULE 4 — 3x3 CHO HAMILTONIAN & BARE-CAVITY LOOKUP HELPERS
# ==============================================================================
def solve_cho3_from_ecav(ecav_arr, g1, g2, E_ex1, E_ex2):
    n_pts = len(ecav_arr)
    E_lp, E_mp, E_up = np.zeros(n_pts), np.zeros(n_pts), np.zeros(n_pts)
    hopfield = np.zeros((3, 3, n_pts))
    for i, ec in enumerate(ecav_arr):
        H = np.array([[ec, g1, g2], [g1, E_ex1, 0.0], [g2, 0.0, E_ex2]], dtype=float)
        evals, evecs = np.linalg.eigh(H)
        E_lp[i], E_mp[i], E_up[i] = evals[0], evals[1], evals[2]
        hopfield[:, :, i] = (np.abs(evecs.T) ** 2) * 100.0
    return E_lp, E_mp, E_up, hopfield


def track_tmm_bare_cavity_grid(
    n_profile_1d, nk_matrix, act_idx, ref_d_list, c_list, wavelengths, thicknesses, angles_deg, cavity_offset_nm
):
    nk_pas = np.array(nk_matrix, copy=True)
    nk_pas[act_idx, :] = n_profile_1d + 0.0j
    wl_sub, nk_sub, thk_sub = wavelengths[::2], nk_pas[:, ::2], thicknesses[::2]
    coh_idx = [i for i, (d, c) in enumerate(zip(ref_d_list, c_list)) if not np.isinf(d) and c == "c"]
    s_i, e_i = max(0, coh_idx[0] - 1), min(len(ref_d_list) - 1, coh_idx[-1] + 1)
    sub_indices = [s_i] + coh_idx + [e_i]

    n_ang, n_thk_sub = len(angles_deg), len(thk_sub)
    wl_grid_sub = np.zeros((n_ang, n_thk_sub))
    n_ref = float(np.mean(n_profile_1d))
    d_step = float(thk_sub[1] - thk_sub[0]) if n_thk_sub > 1 else 4.0
    wl_step_est = 2.0 * n_ref * d_step

    for ai, th_d in enumerate(angles_deg):
        th_rad = np.deg2rad(th_d)
        for ti, d_val in enumerate(thk_sub):
            sub_d = [np.inf] + [float(d_val if idx == act_idx else ref_d_list[idx]) for idx in coh_idx] + [np.inf]
            r_pas = np.empty(len(wl_sub))
            for w, lam in enumerate(wl_sub):
                sub_n = nk_sub[sub_indices, w].tolist()
                sin_th = np.real(nk_sub[0, w]) * np.sin(th_rad) / max(np.real(sub_n[0]), 1e-6)
                th_loc = np.arcsin(np.clip(sin_th, -0.999, 0.999))
                r_pas[w] = 100.0 * tmm.coh_tmm("s", sub_n, sub_d, th_0=th_loc, lam_vac=float(lam))["R"]
            peaks, _ = find_peaks(-r_pas, prominence=3.0)
            dip_wls = wl_sub[peaks] if len(peaks) > 0 else np.array([wl_sub[np.argmin(r_pas)]])

            if ai == 0 and ti == 0:
                est_start = 2.0 * n_ref * d_val + cavity_offset_nm
                valid = dip_wls[dip_wls >= max(wl_sub[0] + 20.0, est_start - 140.0)]
                wl_grid_sub[ai, ti] = float(valid[np.argmin(np.abs(valid - est_start))]) if len(valid) > 0 else float(dip_wls[0])
            elif ai == 0:
                prev_wl = wl_grid_sub[0, ti - 1]
                cand = dip_wls[(dip_wls >= prev_wl - 6.0) & (dip_wls <= prev_wl + wl_step_est + 28.0)]
                wl_grid_sub[0, ti] = float(cand[np.argmin(np.abs(cand - (prev_wl + wl_step_est)))]) if len(cand) > 0 else min(float(wl_sub[-1]), prev_wl + wl_step_est)
            else:
                prev_ang_wl = wl_grid_sub[ai - 1, ti]
                cand = dip_wls[(dip_wls >= prev_ang_wl - 35.0) & (dip_wls <= prev_ang_wl + 4.0)]
                wl_grid_sub[ai, ti] = float(cand[np.argmin(np.abs(cand - (prev_ang_wl - 5.0)))]) if len(cand) > 0 else max(float(wl_sub[0]), prev_ang_wl - 4.0)

    wl_grid_full = np.array([np.interp(thicknesses, thk_sub, wl_grid_sub[ai]) for ai in range(n_ang)])
    return HC_EV_NM / np.maximum(wl_grid_full, 200.0)
# ==============================================================================
# PART 8B: MODULE 4 — 3x3 CHO METHOD 2 OPTIMIZER & 2D PLOTTER HELPERS
# ==============================================================================
def run_cho3_method2_fit(cube, target_mode="R-Dips"):
    wavelengths = cube["wavelengths"]
    thicknesses = cube["thicknesses"]
    angles_deg = cube["angles_deg"]
    nk_matrix = cube["nk_matrix"]
    act_idx = cube["act_idx"]
    base_d_list = cube["base_d_list"]
    c_list = cube["c_list"]
    layer_names = cube["layer_names"]
    wl_ex1, wl_ex2 = cube["wl_ex1"], cube["wl_ex2"]
    E_ex1, E_ex2 = HC_EV_NM / wl_ex1, HC_EV_NM / wl_ex2

    n_ang, n_thk = len(angles_deg), len(thicknesses)
    n_active = nk_matrix[act_idx].real

    mirror_indices = [
        i for i, name in enumerate(layer_names)
        if not np.isinf(base_d_list[i]) and base_d_list[i] < 10000.0
        and any(m in name.lower() for m in ("ag", "au", "al", "metal"))
    ]
    if len(mirror_indices) >= 2:
        cav_start, cav_end = mirror_indices[0] + 1, mirror_indices[-1]
    else:
        cav_start, cav_end = max(1, act_idx - 1), min(len(layer_names) - 1, act_idx + 2)

    n_lookup_vals = np.linspace(1.40, 2.90, 12)
    other_opl_nm = sum(
        2.0 * float(np.mean(nk_matrix[i].real)) * float(base_d_list[i])
        for i in range(cav_start, cav_end)
        if i != act_idx and not np.isinf(base_d_list[i])
    )
    cav_off = other_opl_nm + 55.0

    ec_lookup = np.zeros((len(n_lookup_vals), n_ang, n_thk))
    for ni, n_val in enumerate(n_lookup_vals):
        ec_lookup[ni] = track_tmm_bare_cavity_grid(
            np.full_like(n_active, n_val), nk_matrix, act_idx, base_d_list, c_list,
            wavelengths, thicknesses, angles_deg, cav_off
        )

    mp_dip_key = "wl_mp1_tmm" if "wl_mp1_tmm" in cube else "wl_mp_tmm"
    mp_dip_wt_key = "W_mp1_r" if "W_mp1_r" in cube else "W_mp_r"
    mp_abs_key = "wl_mp1_abs" if "wl_mp1_abs" in cube else "wl_mp_abs"
    mp_abs_wt_key = "W_mp1_a" if "W_mp1_a" in cube else "W_mp_a"

    E_dips_tmm = {
        "UP": HC_EV_NM / np.maximum(cube["wl_up_tmm"], 200.0),
        "MP": HC_EV_NM / np.maximum(cube[mp_dip_key], 200.0),
        "LP": HC_EV_NM / np.maximum(cube["wl_lp_tmm"], 200.0),
    }
    wt_dips = {"UP": cube["W_up_r"], "MP": cube[mp_dip_wt_key], "LP": cube["W_lp_r"]}
    E_abs_tmm = {
        "UP": HC_EV_NM / np.maximum(cube["wl_up_abs"], 200.0),
        "MP": HC_EV_NM / np.maximum(cube[mp_abs_key], 200.0),
        "LP": HC_EV_NM / np.maximum(cube["wl_lp_abs"], 200.0),
    }
    wt_abs = {"UP": cube["W_up_a"], "MP": cube[mp_abs_wt_key], "LP": cube["W_lp_a"]}

    sc_ti = set(np.where((thicknesses >= 46.0) & (thicknesses <= 135.0))[0].tolist())
    lp_ti = np.where((thicknesses >= 34.0) & (thicknesses <= 170.0))[0]
    if len(lp_ti) == 0:
        lp_ti = np.arange(len(thicknesses))
    u_d = (thicknesses - 80.0) / 80.0

    def m2_res(params):
        n0, n1, g1_0, g2_0, d_pen = params
        neff_vec = np.clip(n0 + n1 * u_d, 1.45, 2.85)
        scale_vec = np.sqrt(thicknesses / (thicknesses + d_pen))
        res_list = []
        for ti in lp_ti:
            ec_ang = np.array([np.interp(neff_vec[ti], n_lookup_vals, ec_lookup[:, ai, ti]) for ai in range(n_ang)])
            e_lp, e_mp, e_up, _ = solve_cho3_from_ecav(ec_ang, g1_0 * scale_vec[ti], g2_0 * scale_vec[ti], E_ex1, E_ex2)
            pred_map = {"LP": e_lp, "MP": e_mp, "UP": e_up}
            if target_mode in ("R-Dips", "Combined (R+A)"):
                res_list.append(np.nan_to_num((pred_map["LP"] - E_dips_tmm["LP"][:, ti]) * wt_dips["LP"][:, ti], nan=0.0))
                if ti in sc_ti:
                    for b_n in ("MP", "UP"):
                        res_list.append(np.nan_to_num((pred_map[b_n] - E_dips_tmm[b_n][:, ti]) * wt_dips[b_n][:, ti], nan=0.0))
            if target_mode in ("A-Peaks", "Combined (R+A)"):
                res_list.append(np.nan_to_num((pred_map["LP"] - E_abs_tmm["LP"][:, ti]) * wt_abs["LP"][:, ti], nan=0.0))
                if ti in sc_ti:
                    for b_n in ("MP", "UP"):
                        res_list.append(np.nan_to_num((pred_map[b_n] - E_abs_tmm[b_n][:, ti]) * wt_abs[b_n][:, ti], nan=0.0))
        return np.concatenate(res_list)

    opt = least_squares(
        m2_res,
        np.array([1.95, 0.0, 0.22, 0.24, 60.0]),
        bounds=(np.array([1.45, -0.40, 0.02, 0.02, 10.0]), np.array([2.85, 0.40, 0.55, 0.55, 220.0])),
    )
    n0_f, n1_f, g1_0_f, g2_0_f, d_pen_f = [float(x) for x in opt.x]
    neff_d = np.clip(n0_f + n1_f * u_d, 1.45, 2.85)
    scale_d = np.sqrt(thicknesses / (thicknesses + d_pen_f))
    g1_d, g2_d = g1_0_f * scale_d, g2_0_f * scale_d

    ecav_nm = np.zeros((n_ang, n_thk))
    up_nm, mp_nm, lp_nm = np.zeros((n_ang, n_thk)), np.zeros((n_ang, n_thk)), np.zeros((n_ang, n_thk))
    hopfield = np.zeros((3, 3, n_ang, n_thk))
    for ai in range(n_ang):
        for ti in range(n_thk):
            ec_a = float(np.interp(neff_d[ti], n_lookup_vals, ec_lookup[:, ai, ti]))
            evals, evecs = np.linalg.eigh([[ec_a, g1_d[ti], g2_d[ti]], [g1_d[ti], E_ex1, 0.0], [g2_d[ti], 0.0, E_ex2]])
            ecav_nm[ai, ti] = HC_EV_NM / ec_a
            lp_nm[ai, ti], mp_nm[ai, ti], up_nm[ai, ti] = HC_EV_NM / evals[0], HC_EV_NM / evals[1], HC_EV_NM / evals[2]
            hopfield[:, :, ai, ti] = (np.abs(evecs.T) ** 2) * 100.0

    errs_r, errs_a = [], []
    for b_name, br_nm in (("LP", lp_nm), ("MP", mp_nm), ("UP", up_nm)):
        vr = wt_dips[b_name] > 0
        if np.any(vr):
            errs_r.append((HC_EV_NM / br_nm[vr]) - E_dips_tmm[b_name][vr])
        va = wt_abs[b_name] > 0
        if np.any(va):
            errs_a.append((HC_EV_NM / br_nm[va]) - E_abs_tmm[b_name][va])

    return {
        "target_mode": target_mode,
        "d_pen": d_pen_f,
        "neff_d": neff_d,
        "g1_d": g1_d,
        "g2_d": g2_d,
        "ecav_nm": ecav_nm,
        "up_nm": up_nm,
        "mp_nm": mp_nm,
        "lp_nm": lp_nm,
        "hopfield": hopfield,
        "rms_r_mev": float(np.sqrt(np.mean(np.concatenate(errs_r) ** 2))) * 1000.0 if errs_r else 0.0,
        "rms_a_mev": float(np.sqrt(np.mean(np.concatenate(errs_a) ** 2))) * 1000.0 if errs_a else 0.0,
    }


def annotate_3branch_curves(
    ax, x_arr, x_min, x_max, y_min, y_max, ex_vals, ecav_arr, branches_dict,
    show_excitons, show_ecav, show_polaritons, unit_str="nm", base_fs=14.0
):
    stroke = [pe.withStroke(linewidth=max(1.8, base_fs * 0.18), foreground="black")]
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)
    is_ev = unit_str == "eV"
    in_x = (x_arr >= x_min + 0.04 * x_span) & (x_arr <= x_max - 0.04 * x_span)

    def put_curve_label(y_arr, text, color, frac_hint, dy_frac):
        valid = np.where(in_x & (y_arr >= y_min + 0.04 * y_span) & (y_arr <= y_max - 0.04 * y_span))[0]
        if len(valid) == 0:
            return
        idx = int(valid[np.argmin(np.abs(x_arr[valid] - (x_min + frac_hint * x_span)))])
        ax.text(
            float(x_arr[idx]), float(y_arr[idx]) + dy_frac * y_span, text,
            color=color, fontsize=max(base_fs - 2.0, 8.0), fontweight="bold",
            ha="center", va="center", path_effects=stroke, zorder=8
        )

    if show_excitons:
        for y_v, name_v in ex_vals:
            if y_min <= y_v <= y_max:
                lbl_txt = f"{name_v} ({y_v:.2f} eV)" if is_ev else f"{name_v} ({y_v:.0f} nm)"
                dy_ex = 0.010 * y_span if is_ev else -0.010 * y_span
                ax.text(
                    x_min + 0.02 * x_span, y_v + dy_ex, lbl_txt, color="white",
                    fontsize=max(base_fs - 2.5, 8.0), fontweight="bold",
                    ha="left", va="bottom", path_effects=stroke, zorder=8
                )

    s_dir = 1.0 if is_ev else -1.0
    if show_ecav:
        put_curve_label(ecav_arr, "Bare E_cav", "#00ffff", frac_hint=0.25, dy_frac=0.025 * s_dir)
    if show_polaritons:
        for b_name, col_b, f_hint, dy_f in (
            ("UP", "#ff4d4d", 0.74, 0.026 * s_dir),
            ("MP", "#00ff88", 0.54, 0.024 * s_dir),
            ("LP", "#66b3ff", 0.34, -0.030 * s_dir),
        ):
            put_curve_label(branches_dict[b_name], b_name, col_b, f_hint, dy_f)


def draw_2d_map(ax, X_grid, Y_grid, Z_data, cmap_name, vmin, vmax, is_boundary, n_bands=50):
    if is_boundary:
        levels = np.linspace(vmin, max(vmax, vmin + 1e-3), int(n_bands) + 1)
        mappable = ax.contourf(X_grid, Y_grid, Z_data, levels=levels, cmap=cmap_name, extend="both")
        ax.contour(X_grid, Y_grid, Z_data, levels=levels, colors="black", linewidths=0.20, alpha=0.18)
        return mappable
    return ax.pcolormesh(X_grid, Y_grid, Z_data, shading="gouraud", cmap=cmap_name, vmin=vmin, vmax=vmax)
# ==============================================================================
# PART 9/12: MODULE 4 — TAB 4 UI, INCOMING SANITY CHECK & PLOTTER CONTROLS
# ==============================================================================
with tab4:
    st.subheader("3×3 Coupled Harmonic Oscillator (Method 2) & Pure Plotter Studio")
    up_npz = st.file_uploader("Optional: Upload existing *_TMM_Cube.npz or *_3x3CHO_M2.npz", type=["npz"], key="t4_npz_up")
    if up_npz is not None and st.button("Load Uploaded .npz Archive", key="t4_load_npz"):
        up_npz.seek(0)
        loaded = np.load(up_npz, allow_pickle=True)
        d_dict = {k: loaded[k].item() if loaded[k].ndim == 0 else loaded[k] for k in loaded.files}
        st.session_state["tmm_cube"] = d_dict
        if "ecav_nm" in d_dict and "hopfield" in d_dict:
            st.session_state["cho3_fit"] = {
                "target_mode": "Loaded .npz",
                "d_pen": float(d_dict["d_pen"]),
                "neff_d": d_dict["neff_d"],
                "g1_d": d_dict["g1_d"],
                "g2_d": d_dict["g2_d"],
                "ecav_nm": d_dict["ecav_nm"],
                "up_nm": d_dict["up_nm"],
                "mp_nm": d_dict["mp_nm"],
                "lp_nm": d_dict["lp_nm"],
                "hopfield": d_dict["hopfield"],
                "rms_r_mev": float(d_dict.get("global_rms_mev", 0.0)),
                "rms_a_mev": 0.0,
            }
        else:
            st.session_state["cho3_fit"] = None
        st.rerun()

    # --- TAB 4 INCOMING TMM CUBE SANITY CHECK ---
    if st.session_state["tmm_cube"] is None:
        st.warning("Sanity Check (Tab 3 → Tab 4): No 3D TMM Cube found in memory. Run Tab 3 first or upload a `.npz` archive above.")
    else:
        cube = st.session_state["tmm_cube"]
        req_keys = ("wavelengths", "thicknesses", "angles_deg", "R_3d", "A_act_3d", "wl_ex1", "wl_ex2")
        missing_k = [k for k in req_keys if k not in cube]
        if missing_k:
            st.error(f"Sanity Check (Tab 3 → Tab 4): Loaded TMM Cube is missing required arrays: {', '.join(missing_k)}")
            st.stop()
        else:
            st.success(
                f"Sanity Check (Tab 3 → Tab 4): Loaded TMM Cube for **`{cube['stack_name']}`** "
                f"({len(cube['angles_deg'])} angles × {len(cube['wavelengths'])} wavelengths × {len(cube['thicknesses'])} thicknesses)."
            )

        c_fit1, c_fit2 = st.columns([2, 1])
        tgt_t4 = c_fit1.radio("M2 Optimization Target", ["R-Dips", "A-Peaks", "Combined (R+A)"], horizontal=True, key="t4_tgt")
        if c_fit2.button("🎯 Fit 3×3 CHO Model (Method 2)", type="primary", key="t4_run"):
            with st.spinner("Computing Bare-Cavity Lookup & Fitting 3×3 CHO Hamiltonian..."):
                st.session_state["cho3_fit"] = run_cho3_method2_fit(cube, target_mode=tgt_t4)

        if st.session_state["cho3_fit"] is not None:
            fit_s = st.session_state["cho3_fit"]

            # --- 3x3 CHO FIT SANITY CHECK ---
            st.info(
                f"**3×3 CHO Fit Summary ({fit_s['target_mode']}):** "
                f"d_pen = `{fit_s['d_pen']:.1f} nm` | "
                f"R-Dip RMS = `{fit_s['rms_r_mev']:.1f} meV` | "
                f"A-Peak RMS = `{fit_s['rms_a_mev']:.1f} meV`"
            )

            wavelengths = cube["wavelengths"].astype(float)
            thicknesses = cube["thicknesses"].astype(float)
            angles_deg = cube["angles_deg"].astype(float)
            energies_ev = HC_EV_NM / np.maximum(wavelengths, 1e-6)
            min_wl, max_wl = float(np.min(wavelengths)), float(np.max(wavelengths))
            min_ev, max_ev = float(np.min(energies_ev)), float(np.max(energies_ev))

            R_3d = cube["R_3d"].astype(float)
            A_act_3d = cube["A_act_3d"].astype(float)
            A_tot_3d = cube["A_tot_3d"].astype(float) if "A_tot_3d" in cube else A_act_3d.copy()
            act_name = str(cube["act_name"])
            stack_name = str(cube["stack_name"])
            wl_ex1, wl_ex2 = float(cube["wl_ex1"]), float(cube["wl_ex2"])
            e_ex1, e_ex2 = HC_EV_NM / wl_ex1, HC_EV_NM / wl_ex2

            mp_dip_key = "wl_mp1_tmm" if "wl_mp1_tmm" in cube else "wl_mp_tmm"
            mp_dip_wt_key = "W_mp1_r" if "W_mp1_r" in cube else "W_mp_r"
            mp_abs_key = "wl_mp1_abs" if "wl_mp1_abs" in cube else "wl_mp_abs"
            mp_abs_wt_key = "W_mp1_a" if "W_mp1_a" in cube else "W_mp_a"

            wl_dips = {"UP": cube["wl_up_tmm"], "MP": cube[mp_dip_key], "LP": cube["wl_lp_tmm"]}
            wt_dips = {"UP": cube["W_up_r"], "MP": cube[mp_dip_wt_key], "LP": cube["W_lp_r"]}
            wl_abs = {"UP": cube["wl_up_abs"], "MP": cube[mp_abs_key], "LP": cube["wl_lp_abs"]}
            wt_abs = {"UP": cube["W_up_a"], "MP": cube[mp_abs_wt_key], "LP": cube["W_lp_a"]}

            ecav_nm = fit_s["ecav_nm"]
            branches_nm = {"UP": fit_s["up_nm"], "MP": fit_s["mp_nm"], "LP": fit_s["lp_nm"]}
            ecav_ev = HC_EV_NM / np.maximum(ecav_nm, 1e-6)
            branches_ev = {b: HC_EV_NM / np.maximum(branches_nm[b], 1e-6) for b in ("UP", "MP", "LP")}
            hopfield = fit_s["hopfield"]
            g1_d, g2_d, neff_d, d_pen = fit_s["g1_d"], fit_s["g2_d"], fit_s["neff_d"], fit_s["d_pen"]

            c4_1, c4_2, c4_3, c4_4 = st.columns(4)
            view_t4 = c4_1.selectbox(
                "Plot View Mode",
                [
                    "1. Wavelength (nm) vs Thickness (d)",
                    "2. Energy (eV) vs Thickness (d)",
                    "3. Wavelength (nm) vs Angle (θ)",
                    "4. Energy (eV) vs Angle (θ) & E(k_∥)",
                    "5. 3-Branch Hopfield & M2 Coupling",
                    "6. Fit Residuals & Detuning Δ(meV)",
                ],
                key="t4_view",
            )
            panel_t4 = c4_2.selectbox(
                "Panel Layout",
                ["All 4 Panels (2×2)", "1: Top-Left Only", "2: Bottom-Left Only", "3: Top-Right Only", "4: Bottom-Right Only"],
                key="t4_panel",
            )
            d_t4 = c4_3.select_slider("Thickness d (nm)", options=list(thicknesses), value=float(thicknesses[len(thicknesses) // 2]), key="t4_d")
            th_t4 = c4_4.select_slider("Angle θ (deg)", options=list(angles_deg), value=0.0, key="t4_th")

            with st.expander("🎨 Pure Plotter Styling, Zoom & Overlays", expanded=False):
                cs1, cs2, cs3, cs4 = st.columns(4)
                hop_b = cs1.selectbox("Hopfield Branch", ["LP", "MP", "UP"], key="t4_hop")
                map_style = cs2.radio("Map Color Style", ["Smooth (Gouraud)", "Color Boundaries"], key="t4_mstyle")
                n_bands = cs3.slider("Color Bands", 10, 120, 50, step=2, key="t4_bands")
                lw = cs4.slider("Line Width", 1.0, 6.0, 2.4, step=0.2, key="t4_lw")

                cz1, cz2, cz3, cz4 = st.columns(4)
                x_zoom = cz1.slider("X Axis Zoom (%)", 0, 100, (0, 100), key="t4_xz")
                y_zoom = cz2.slider("Y Axis Zoom (%)", 0, 100, (0, 100), key="t4_yz")
                r_clim = cz3.slider("Reflectance R Color (%)", 0, 100, (0, 100), key="t4_rc")
                a_clim = cz4.slider("Absorptance Color (%)", 0, 100, (0, 100), key="t4_ac")

                co1, co2, co3, co4, co5 = st.columns(5)
                show_dips = co1.checkbox("Show Dips / Peaks", True, key="t4_odips")
                show_pol = co2.checkbox("Show Polaritons", True, key="t4_opol")
                show_ecav = co3.checkbox("Show Bare E_cav", True, key="t4_oecav")
                show_cur = co4.checkbox("Show Cursors", True, key="t4_ocur")
                show_ex = co5.checkbox("Show Excitons", True, key="t4_oex")
# ==============================================================================
# PART 10A: MODULE 4 — TAB 4 PLOT VIEWS 1 & 2 (THICKNESS DISPERSIONS)
# ==============================================================================
            ti = list(thicknesses).index(d_t4)
            ai = list(angles_deg).index(th_t4)
            hi = ["LP", "MP", "UP"].index(hop_b)
            is_boundary = map_style == "Color Boundaries"
            base_fs = 13.0 if panel_t4 != "All 4 Panels (2×2)" else 11.0
            r_vmin, r_vmax = float(r_clim[0]), max(float(r_clim[0]) + 1.0, float(r_clim[1]))
            a_vmin, a_vmax = float(a_clim[0]), max(float(a_clim[0]) + 1.0, float(a_clim[1]))
            BRANCH_COLS = {"UP": "#ff4d4d", "MP": "#00ff88", "LP": "#66b3ff"}

            def get_zlims(x0, x1, y0, y1):
                fx0, fx1 = x_zoom[0] / 100.0, max(x_zoom[0] / 100.0 + 0.02, x_zoom[1] / 100.0)
                fy0, fy1 = y_zoom[0] / 100.0, max(y_zoom[0] / 100.0 + 0.02, y_zoom[1] / 100.0)
                return x0 + fx0 * (x1 - x0), x0 + fx1 * (x1 - x0), y0 + fy0 * (y1 - y0), y0 + fy1 * (y1 - y0)

            fig4, ((ax_tl, ax_tr), (ax_bl, ax_br)) = plt.subplots(2, 2, figsize=(16, 10.5), dpi=130)
            D_GRID_WL, WL_GRID_D = np.meshgrid(thicknesses, wavelengths)
            TH_GRID_WL, WL_GRID_TH = np.meshgrid(angles_deg, wavelengths)
            D_GRID_EV, E_GRID_D = np.meshgrid(thicknesses, energies_ev)
            TH_GRID_EV, E_GRID_TH = np.meshgrid(angles_deg, energies_ev)

            if view_t4.startswith("1.") or view_t4.startswith("2."):
                is_ev = view_t4.startswith("2.")
                x_lo, x_hi, y_lo, y_hi = get_zlims(thicknesses[0], thicknesses[-1], min_ev if is_ev else min_wl, max_ev if is_ev else max_wl)
                XG, YG = (D_GRID_EV, E_GRID_D) if is_ev else (D_GRID_WL, WL_GRID_D)
                ec_arr = ecav_ev[ai] if is_ev else ecav_nm[ai]
                br_d = {b: (branches_ev[b][ai] if is_ev else branches_nm[b][ai]) for b in ("UP", "MP", "LP")}
                ex_v = [(e_ex1, "Ex1"), (e_ex2, "Ex2")] if is_ev else [(wl_ex1, "Ex1"), (wl_ex2, "Ex2")]
                spec_x = energies_ev if is_ev else wavelengths

                m_r = draw_2d_map(ax_tl, XG, YG, R_3d[ai], "viridis", r_vmin, r_vmax, is_boundary, n_bands)
                fig4.colorbar(m_r, ax=ax_tl, pad=0.02).set_label("R (%)")
                if show_ex:
                    for ev_p, _ in ex_v:
                        ax_tl.axhline(ev_p, color="white", ls=":", lw=lw * 0.6)
                if show_ecav:
                    ax_tl.plot(thicknesses, ec_arr, color="#00ffff", lw=lw, label="Bare E_cav")
                if show_pol:
                    for bn in ("UP", "MP", "LP"):
                        ax_tl.plot(thicknesses, br_d[bn], color=BRANCH_COLS[bn], ls="--", lw=lw, label=bn)
                if show_dips:
                    for bn in ("UP", "MP", "LP"):
                        v = wt_dips[bn][ai] > 0
                        if np.any(v):
                            ax_tl.scatter(thicknesses[v], (HC_EV_NM / wl_dips[bn][ai, v]) if is_ev else wl_dips[bn][ai, v], s=18, facecolors="none", edgecolors=BRANCH_COLS[bn], lw=1.0)
                if show_cur:
                    ax_tl.axvline(d_t4, color="yellow", lw=lw)
                annotate_3branch_curves(ax_tl, thicknesses, x_lo, x_hi, y_lo, y_hi, ex_v, ec_arr, br_d, show_ex, show_ecav, show_pol, "eV" if is_ev else "nm", base_fs)
                ax_tl.set_xlim(x_lo, x_hi)
                ax_tl.set_ylim(y_lo, y_hi)
                if not is_ev:
                    ax_tl.invert_yaxis()
                ax_tl.set_title(f"Reflectance R(%) Map (θ={th_t4:.0f}°)")
                ax_tl.set_ylabel("Energy (eV)" if is_ev else "Wavelength (nm)")
                ax_tl.legend(loc="best", fontsize=8, ncol=2)

                m_a = draw_2d_map(ax_bl, XG, YG, A_act_3d[ai], "inferno", a_vmin, a_vmax, is_boundary, n_bands)
                fig4.colorbar(m_a, ax=ax_bl, pad=0.02).set_label(f"{act_name} Abs (%)")
                if show_ex:
                    for ev_p, _ in ex_v:
                        ax_bl.axhline(ev_p, color="white", ls=":", lw=lw * 0.6)
                if show_ecav:
                    ax_bl.plot(thicknesses, ec_arr, color="#00ffff", lw=lw)
                if show_pol:
                    for bn in ("UP", "MP", "LP"):
                        ax_bl.plot(thicknesses, br_d[bn], color=BRANCH_COLS[bn], ls="--", lw=lw)
                if show_dips:
                    for bn in ("UP", "MP", "LP"):
                        va = wt_abs[bn][ai] > 0
                        if np.any(va):
                            ax_bl.scatter(thicknesses[va], (HC_EV_NM / wl_abs[bn][ai, va]) if is_ev else wl_abs[bn][ai, va], s=18, facecolors="none", edgecolors=BRANCH_COLS[bn], lw=1.0)
                if show_cur:
                    ax_bl.axvline(d_t4, color="yellow", lw=lw)
                annotate_3branch_curves(ax_bl, thicknesses, x_lo, x_hi, y_lo, y_hi, ex_v, ec_arr, br_d, show_ex, show_ecav, show_pol, "eV" if is_ev else "nm", base_fs)
                ax_bl.set_xlim(x_lo, x_hi)
                ax_bl.set_ylim(y_lo, y_hi)
                if not is_ev:
                    ax_bl.invert_yaxis()
                ax_bl.set_title(f"{act_name} Abs(%) Map (θ={th_t4:.0f}°)")
                ax_bl.set_xlabel("Thickness d (nm)")
                ax_bl.set_ylabel("Energy (eV)" if is_ev else "Wavelength (nm)")

                ax_tr.plot(spec_x, A_act_3d[ai, :, ti], color="#2ca02c", lw=lw, label=f"{act_name} Abs (%)")
                ax_tr.plot(spec_x, A_tot_3d[ai, :, ti], color="#ff7f0e", lw=lw * 0.85, label="Total Abs (%)")
                ax_tr.plot(spec_x, R_3d[ai, :, ti], color="#1f77b4", ls="--", lw=lw, label="R (%)")
                if show_ecav:
                    ax_tr.axvline(ec_arr[ti], color="#00aaaa", ls="-.", lw=lw * 0.85, label="Bare E_cav")
                if show_pol:
                    for bn in ("UP", "MP", "LP"):
                        ax_tr.axvline(br_d[bn][ti], color="#d62728", ls=":", lw=lw * 0.8)
                ax_tr.set_xlim(y_lo, y_hi)
                ax_tr.set_ylim(0, 110)
                ax_tr.set_title(f"1D Cut (d={d_t4:.0f}nm, θ={th_t4:.0f}°)")
                ax_tr.set_xlabel("Energy (eV)" if is_ev else "Wavelength (nm)")
                ax_tr.set_ylabel("%")
                ax_tr.grid(True, alpha=0.3)
                ax_tr.legend(fontsize=8)

                for ci, (clbl, ccol) in enumerate((("Photon |c_ph|²", "#00aaaa"), ("Ex1 |c_Ex1|²", "#2ca02c"), ("Ex2 |c_Ex2|²", "#d62728"))):
                    ax_br.plot(thicknesses, hopfield[hi, ci, ai], color=ccol, lw=lw, label=f"{clbl} ({hopfield[hi, ci, ai, ti]:.1f}%)")
                if show_cur:
                    ax_br.axvline(d_t4, color="black", ls=":", lw=lw)
                ax_br.set_xlim(x_lo, x_hi)
                ax_br.set_ylim(0, 102)
                ax_br.set_title(f"{hop_b} 3-Component Hopfield vs Thickness")
                ax_br.set_xlabel("Thickness d (nm)")
                ax_br.set_ylabel("Hopfield Fraction (%)")
                ax_br.grid(True, alpha=0.3)
                ax_br.legend(fontsize=8)
# ==============================================================================
# PART 10B: MODULE 4 — TAB 4 PLOT VIEWS 3 & 4 (ANGLE & E(k_||) DISPERSIONS)
# ==============================================================================
            elif view_t4.startswith("3.") or view_t4.startswith("4."):
                is_ev = view_t4.startswith("4.")
                x_lo, x_hi, y_lo, y_hi = get_zlims(angles_deg[0], angles_deg[-1], min_ev if is_ev else min_wl, max_ev if is_ev else max_wl)
                XG, YG = (TH_GRID_EV, E_GRID_TH) if is_ev else (TH_GRID_WL, WL_GRID_TH)
                ec_arr = ecav_ev[:, ti] if is_ev else ecav_nm[:, ti]
                br_d = {b: (branches_ev[b][:, ti] if is_ev else branches_nm[b][:, ti]) for b in ("UP", "MP", "LP")}
                ex_v = [(e_ex1, "Ex1"), (e_ex2, "Ex2")] if is_ev else [(wl_ex1, "Ex1"), (wl_ex2, "Ex2")]

                m_r = draw_2d_map(ax_tl, XG, YG, R_3d[:, :, ti].T, "viridis", r_vmin, r_vmax, is_boundary, n_bands)
                fig4.colorbar(m_r, ax=ax_tl, pad=0.02).set_label("R (%)")
                if show_ex:
                    for ev_p, _ in ex_v:
                        ax_tl.axhline(ev_p, color="white", ls=":", lw=lw * 0.6)
                if show_ecav:
                    ax_tl.plot(angles_deg, ec_arr, color="#00ffff", lw=lw, label="Bare E_cav(θ)")
                if show_pol:
                    for bn in ("UP", "MP", "LP"):
                        ax_tl.plot(angles_deg, br_d[bn], color=BRANCH_COLS[bn], ls="--", lw=lw, label=bn)
                if show_cur:
                    ax_tl.axvline(th_t4, color="yellow", lw=lw)
                annotate_3branch_curves(ax_tl, angles_deg, x_lo, x_hi, y_lo, y_hi, ex_v, ec_arr, br_d, show_ex, show_ecav, show_pol, "eV" if is_ev else "nm", base_fs)
                ax_tl.set_xlim(x_lo, x_hi)
                ax_tl.set_ylim(y_lo, y_hi)
                if not is_ev:
                    ax_tl.invert_yaxis()
                ax_tl.set_title(f"Angle Dispersion R(θ) at d={d_t4:.0f}nm")
                ax_tl.set_xlabel("Angle θ (deg)")
                ax_tl.set_ylabel("Energy (eV)" if is_ev else "Wavelength (nm)")
                ax_tl.legend(loc="best", fontsize=8, ncol=2)

                m_a = draw_2d_map(ax_bl, XG, YG, A_act_3d[:, :, ti].T, "inferno", a_vmin, a_vmax, is_boundary, n_bands)
                fig4.colorbar(m_a, ax=ax_bl, pad=0.02).set_label(f"{act_name} Abs (%)")
                if show_ex:
                    for ev_p, _ in ex_v:
                        ax_bl.axhline(ev_p, color="white", ls=":", lw=lw * 0.6)
                if show_ecav:
                    ax_bl.plot(angles_deg, ec_arr, color="#00ffff", lw=lw)
                if show_pol:
                    for bn in ("UP", "MP", "LP"):
                        ax_bl.plot(angles_deg, br_d[bn], color=BRANCH_COLS[bn], ls="--", lw=lw)
                if show_cur:
                    ax_bl.axvline(th_t4, color="yellow", lw=lw)
                annotate_3branch_curves(ax_bl, angles_deg, x_lo, x_hi, y_lo, y_hi, ex_v, ec_arr, br_d, show_ex, show_ecav, show_pol, "eV" if is_ev else "nm", base_fs)
                ax_bl.set_xlim(x_lo, x_hi)
                ax_bl.set_ylim(y_lo, y_hi)
                if not is_ev:
                    ax_bl.invert_yaxis()
                ax_bl.set_title(f"Angle Dispersion {act_name} Abs(θ) at d={d_t4:.0f}nm")
                ax_bl.set_xlabel("Angle θ (deg)")
                ax_bl.set_ylabel("Energy (eV)" if is_ev else "Wavelength (nm)")

                if is_ev:
                    TH_2D, E_2D = np.meshgrid(angles_deg, energies_ev, indexing="ij")
                    K_2D = (E_2D / (HC_EV_NM * 1e-3)) * 2.0 * np.pi * np.sin(np.deg2rad(TH_2D))
                    m_tr = draw_2d_map(ax_tr, K_2D, E_2D, A_act_3d[:, :, ti], "inferno", a_vmin, a_vmax, is_boundary, n_bands)
                    fig4.colorbar(m_tr, ax=ax_tr, pad=0.02).set_label(f"{act_name} Abs (%)")
                    sin_th = np.sin(np.deg2rad(angles_deg))
                    if show_ecav:
                        ax_tr.plot((ecav_ev[:, ti] / (HC_EV_NM * 1e-3)) * 2.0 * np.pi * sin_th, ecav_ev[:, ti], color="#00ffff", ls="-.", lw=lw, label="Bare E_cav")
                    if show_pol:
                        for bn in ("UP", "MP", "LP"):
                            eb = branches_ev[bn][:, ti]
                            ax_tr.plot((eb / (HC_EV_NM * 1e-3)) * 2.0 * np.pi * sin_th, eb, color=BRANCH_COLS[bn], lw=lw, label=bn)
                    ax_tr.set_ylim(y_lo, y_hi)
                    ax_tr.set_title(f"E(k_∥) Dispersion at d={d_t4:.0f}nm")
                    ax_tr.set_xlabel("In-Plane Wavevector k_∥ (μm⁻¹)")
                    ax_tr.set_ylabel("Energy (eV)")
                    ax_tr.legend(loc="lower right", fontsize=8, ncol=2)
                else:
                    ax_tr.plot(wavelengths, A_act_3d[ai, :, ti], color="#2ca02c", lw=lw, label="Active Abs (%)")
                    ax_tr.plot(wavelengths, R_3d[ai, :, ti], color="#1f77b4", ls="--", lw=lw, label="R (%)")
                    ax_tr.set_xlim(y_lo, y_hi)
                    ax_tr.set_ylim(0, 110)
                    ax_tr.set_title(f"1D Cut at θ={th_t4:.0f}°, d={d_t4:.0f}nm")
                    ax_tr.set_xlabel("Wavelength (nm)")
                    ax_tr.set_ylabel("%")
                    ax_tr.grid(True, alpha=0.3)
                    ax_tr.legend(fontsize=8)

                for ci, (clbl, ccol) in enumerate((("Photon |c_ph|²", "#00aaaa"), ("Ex1 |c_Ex1|²", "#2ca02c"), ("Ex2 |c_Ex2|²", "#d62728"))):
                    ax_br.plot(angles_deg, hopfield[hi, ci, :, ti], color=ccol, lw=lw, label=f"{clbl} ({hopfield[hi, ci, ai, ti]:.1f}%)")
                if show_cur:
                    ax_br.axvline(th_t4, color="black", ls=":", lw=lw)
                ax_br.set_xlim(x_lo, x_hi)
                ax_br.set_ylim(0, 102)
                ax_br.set_title(f"{hop_b} 3-Component Hopfield vs Angle")
                ax_br.set_xlabel("Angle θ (deg)")
                ax_br.set_ylabel("Hopfield Fraction (%)")
                ax_br.grid(True, alpha=0.3)
                ax_br.legend(fontsize=8)
# ==============================================================================
# PART 11/12: MODULE 4 — TAB 4 PLOT VIEWS 5 & 6 (HOPFIELD, COUPLING & RESIDUALS)
# ==============================================================================
            elif view_t4.startswith("5."):
                max_g_mev = max(float(np.max(g2_d)) * 1150.0, 250.0)
                x_lo, x_hi, y_lo, y_hi = get_zlims(thicknesses[0], thicknesses[-1], 0.0, max_g_mev)

                ax_tl.plot(thicknesses, g1_d * 1000.0, color="#1f77b4", lw=lw, label=f"g1 PM6 0-0 ({g1_d[ti]*1000:.1f} meV)")
                ax_tl.plot(thicknesses, g2_d * 1000.0, color="#d62728", lw=lw, label=f"g2 Y7 ({g2_d[ti]*1000:.1f} meV)")
                if show_cur:
                    ax_tl.axvline(d_t4, color="black", ls=":", lw=lw)
                ax_tl.set_xlim(x_lo, x_hi)
                ax_tl.set_ylim(y_lo, y_hi)
                ax_tl.set_title(f"M2 Coupling Strengths g_i(d) [d_pen={d_pen:.0f} nm]")
                ax_tl.set_xlabel(f"{act_name} Thickness d (nm)")
                ax_tl.set_ylabel("Coupling Strength g (meV)")
                ax_tl.grid(True, alpha=0.3)
                ax_tl.legend(fontsize=8)

                ax_bl.plot(thicknesses, neff_d, color="#ff7f0e", lw=lw, label=f"M2 n_eff(d) = {neff_d[ti]:.3f}")
                if show_cur:
                    ax_bl.axvline(d_t4, color="black", ls=":", lw=lw)
                ax_bl.set_xlim(x_lo, x_hi)
                ax_bl.set_ylim(max(1.35, float(np.min(neff_d)) - 0.1), float(np.max(neff_d)) + 0.1)
                ax_bl.set_title("M2 Effective Cavity Refractive Index n_eff(d)")
                ax_bl.set_xlabel(f"{act_name} Thickness d (nm)")
                ax_bl.set_ylabel("Effective Index n_eff")
                ax_bl.grid(True, alpha=0.3)
                ax_bl.legend(fontsize=8)

                for b_idx, b_n in enumerate(("LP", "MP", "UP")):
                    ax_tr.plot(thicknesses, hopfield[b_idx, 0, ai, :], color=BRANCH_COLS[b_n], lw=lw, label=f"{b_n} Photon ({hopfield[b_idx, 0, ai, ti]:.1f}%)")
                if show_cur:
                    ax_tr.axvline(d_t4, color="black", ls=":", lw=lw)
                ax_tr.set_xlim(x_lo, x_hi)
                ax_tr.set_ylim(0, 102)
                ax_tr.set_title(f"Photon Fraction |c_ph|² Across All 3 Branches (θ={th_t4:.0f}°)")
                ax_tr.set_xlabel(f"{act_name} Thickness d (nm)")
                ax_tr.set_ylabel("Photon Weight (%)")
                ax_tr.grid(True, alpha=0.3)
                ax_tr.legend(fontsize=8)

                for c_i, (c_lbl, c_col) in enumerate((("Photon |c_ph|²", "#00aaaa"), ("PM6 0-0 |c_Ex1|²", "#2ca02c"), ("Y7 |c_Ex2|²", "#d62728"))):
                    ax_br.plot(thicknesses, hopfield[hi, c_i, ai, :], color=c_col, lw=lw, label=f"{c_lbl} ({hopfield[hi, c_i, ai, ti]:.1f}%)")
                if show_cur:
                    ax_br.axvline(d_t4, color="black", ls=":", lw=lw)
                ax_br.set_xlim(x_lo, x_hi)
                ax_br.set_ylim(0, 102)
                ax_br.set_title(f"{hop_b} 3-Component Hopfield Mixing (θ={th_t4:.0f}°)")
                ax_br.set_xlabel(f"{act_name} Thickness d (nm)")
                ax_br.set_ylabel("Hopfield Fraction (%)")
                ax_br.grid(True, alpha=0.3)
                ax_br.legend(fontsize=8)

            elif view_t4.startswith("6."):
                x_lo, x_hi, y_lo, y_hi = get_zlims(thicknesses[0], thicknesses[-1], -120.0, 120.0)

                for b_n in ("UP", "MP", "LP"):
                    valid = wt_dips[b_n][ai, :] > 0
                    if np.any(valid):
                        de_mev = (branches_ev[b_n][ai, valid] - (HC_EV_NM / wl_dips[b_n][ai, valid])) * 1000.0
                        ax_tl.plot(thicknesses[valid], de_mev, marker="v", ms=5, lw=lw, color=BRANCH_COLS[b_n], label=f"{b_n} ΔE (R-Dip)")
                ax_tl.axhline(0.0, color="black", ls="--", lw=lw * 0.8)
                if show_cur:
                    ax_tl.axvline(d_t4, color="gray", ls=":", lw=lw)
                ax_tl.set_xlim(x_lo, x_hi)
                ax_tl.set_ylim(y_lo, y_hi)
                ax_tl.set_title(f"Residuals vs. R-Dips (RMS={fit_s['rms_r_mev']:.1f} meV, θ={th_t4:.0f}°)")
                ax_tl.set_xlabel(f"{act_name} Thickness d (nm)")
                ax_tl.set_ylabel("Residual ΔE (meV)")
                ax_tl.grid(True, alpha=0.3)
                ax_tl.legend(fontsize=8)

                for b_n in ("UP", "MP", "LP"):
                    valid = wt_abs[b_n][ai, :] > 0
                    if np.any(valid):
                        de_mev = (branches_ev[b_n][ai, valid] - (HC_EV_NM / wl_abs[b_n][ai, valid])) * 1000.0
                        ax_bl.plot(thicknesses[valid], de_mev, marker="o", ms=5, lw=lw, color=BRANCH_COLS[b_n], label=f"{b_n} ΔE (A-Peak)")
                ax_bl.axhline(0.0, color="black", ls="--", lw=lw * 0.8)
                if show_cur:
                    ax_bl.axvline(d_t4, color="gray", ls=":", lw=lw)
                ax_bl.set_xlim(x_lo, x_hi)
                ax_bl.set_ylim(y_lo, y_hi)
                ax_bl.set_title(f"Residuals vs. A-Peaks (RMS={fit_s['rms_a_mev']:.1f} meV, θ={th_t4:.0f}°)")
                ax_bl.set_xlabel(f"{act_name} Thickness d (nm)")
                ax_bl.set_ylabel("Residual ΔE (meV)")
                ax_bl.grid(True, alpha=0.3)
                ax_bl.legend(fontsize=8)

                E_cav_d = ecav_ev[ai, :]
                ax_tr.plot(thicknesses, (E_cav_d - e_ex1) * 1000.0, color="#2ca02c", lw=lw, label=f"Δ1 = E_cav − Ex1 ({(E_cav_d[ti]-e_ex1)*1000:.0f} meV)")
                ax_tr.plot(thicknesses, (E_cav_d - e_ex2) * 1000.0, color="#d62728", lw=lw, label=f"Δ2 = E_cav − Ex2 ({(E_cav_d[ti]-e_ex2)*1000:.0f} meV)")
                ax_tr.axhline(0.0, color="black", ls="--", lw=lw * 0.8, label="Zero Detuning")
                if show_cur:
                    ax_tr.axvline(d_t4, color="gray", ls=":", lw=lw)
                ax_tr.set_xlim(x_lo, x_hi)
                ax_tr.set_title(f"Cavity–Exciton Detuning Δ(d) at θ={th_t4:.0f}°")
                ax_tr.set_xlabel(f"{act_name} Thickness d (nm)")
                ax_tr.set_ylabel("Detuning Δ (meV)")
                ax_tr.grid(True, alpha=0.3)
                ax_tr.legend(fontsize=8)

                E_up_d, E_mp_d, E_lp_d = branches_ev["UP"][ai, :], branches_ev["MP"][ai, :], branches_ev["LP"][ai, :]
                ax_br.plot(thicknesses, (E_up_d - E_mp_d) * 1000.0, color="#ff4d4d", lw=lw, label="E_UP − E_MP (meV)")
                ax_br.plot(thicknesses, (E_mp_d - E_lp_d) * 1000.0, color="#00ff88", lw=lw, label="E_MP − E_LP (meV)")
                ax_br.plot(thicknesses, (E_up_d - E_lp_d) * 1000.0, color="#1f77b4", ls="--", lw=lw, label="Total Span E_UP − E_LP")
                if show_cur:
                    ax_br.axvline(d_t4, color="black", ls=":", lw=lw)
                ax_br.set_xlim(x_lo, x_hi)
                ax_br.set_title("3-Branch Polariton Energy Separations (meV)")
                ax_br.set_xlabel(f"{act_name} Thickness d (nm)")
                ax_br.set_ylabel("Energy Separation (meV)")
                ax_br.grid(True, alpha=0.3)
                ax_br.legend(fontsize=8)
# ==============================================================================
# PART 12/12: MODULE 4 — SINGLE-PANEL ISOLATION, CLEANUP & EXPORTS
# ==============================================================================
            fig4.tight_layout()

            panel_map = {
                "1: Top-Left Only": ax_tl,
                "2: Bottom-Left Only": ax_bl,
                "3: Top-Right Only": ax_tr,
                "4: Bottom-Right Only": ax_br,
            }
            if panel_t4 in panel_map:
                target_ax = panel_map[panel_t4]
                for ax_k in (ax_tl, ax_bl, ax_tr, ax_br):
                    if ax_k is not target_ax:
                        ax_k.remove()
                target_ax.set_position([0.08, 0.12, 0.78, 0.80])
                for cb_ax in fig4.axes:
                    if cb_ax is not target_ax:
                        if cb_ax.get_position().y0 > 0.5 and target_ax not in (ax_tl, ax_tr):
                            cb_ax.set_visible(False)
                        elif cb_ax.get_position().y0 <= 0.5 and target_ax not in (ax_bl, ax_br):
                            cb_ax.set_visible(False)
                        else:
                            cb_ax.set_position([0.88, 0.12, 0.025, 0.80])

            st.pyplot(fig4)

            col_dl1, col_dl2 = st.columns(2)
            safe_stk = re.sub(r"[^\w\-]+", "_", stack_name).strip("_") or "stack"
            v_tag = view_t4.split(".")[0]

            png_buf = io.BytesIO()
            fig4.savefig(png_buf, format="png", dpi=300, bbox_inches="tight")
            plt.close(fig4)

            col_dl1.download_button(
                "🖼️ Download High-Res Figure (300 DPI PNG)",
                data=png_buf.getvalue(),
                file_name=f"{safe_stk}_3x3CHO_View{v_tag}_d{d_t4:.0f}_th{th_t4:.0f}.png",
                mime="image/png",
                key="t4_dl_png",
            )

            out_xl = io.BytesIO()
            with pd.ExcelWriter(out_xl, engine="openpyxl") as writer:
                pd.DataFrame({
                    "Thickness_nm": thicknesses,
                    "M2_neff_d": neff_d,
                    "M2_g1_meV": g1_d * 1000.0,
                    "M2_g2_meV": g2_d * 1000.0,
                    "Bare_Ecav_nm": ecav_nm[ai, :],
                    "CHO_UP_nm": branches_nm["UP"][ai, :],
                    "CHO_MP_nm": branches_nm["MP"][ai, :],
                    "CHO_LP_nm": branches_nm["LP"][ai, :],
                    "CHO_UP_eV": branches_ev["UP"][ai, :],
                    "CHO_MP_eV": branches_ev["MP"][ai, :],
                    "CHO_LP_eV": branches_ev["LP"][ai, :],
                    "LP_Photon_pct": hopfield[0, 0, ai, :],
                    "LP_Ex1_pct": hopfield[0, 1, ai, :],
                    "LP_Ex2_pct": hopfield[0, 2, ai, :],
                }).to_excel(writer, sheet_name="Thickness_Maps", index=False)

                pd.DataFrame({
                    "Angle_deg": angles_deg,
                    "Bare_Ecav_nm": ecav_nm[:, ti],
                    "UP_nm": branches_nm["UP"][:, ti],
                    "MP_nm": branches_nm["MP"][:, ti],
                    "LP_nm": branches_nm["LP"][:, ti],
                    "Bare_Ecav_eV": ecav_ev[:, ti],
                    "UP_eV": branches_ev["UP"][:, ti],
                    "MP_eV": branches_ev["MP"][:, ti],
                    "LP_eV": branches_ev["LP"][:, ti],
                }).to_excel(writer, sheet_name="Angle_Maps", index=False)

            col_dl2.download_button(
                "📥 Download 3×3 CHO Results (.xlsx)",
                data=out_xl.getvalue(),
                file_name=f"{safe_stk}_3x3CHO_M2_d{d_t4:.0f}_th{th_t4:.0f}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="t4_dl_xl",
            )
