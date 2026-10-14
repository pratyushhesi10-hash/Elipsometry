"""Interactive SiO2-on-Si ellipsometry, converted from Ellipsometer.ipynb.

Install: python -m pip install -r requirements.txt
Run:     python -m streamlit run ellipsometer_app.py
All application code, calculations, plots, and controls live in this file.
"""

from dataclasses import asdict, dataclass
import json

import elli
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import least_squares
import streamlit as st


@dataclass(frozen=True)
class Settings:
    """Notebook defaults; the sidebar overrides these at runtime."""

    true_thickness_nm: float = 100.0
    wavelength_min_nm: float = 400.0
    wavelength_max_nm: float = 800.0
    wavelength_step_nm: float = 2.0
    angle_deg: float = 70.0
    psi_noise_std_deg: float = 0.10
    delta_noise_std_deg: float = 0.20
    random_seed: int = 7
    initial_guess_nm: float = 70.0
    fit_min_nm: float = 1.0
    fit_max_nm: float = 500.0
    n0: float = 1.452
    n1: float = 36.0
    n2: float = 0.0
    k0: float = 0.0
    k1: float = 0.0
    k2: float = 0.0


# Aspnes silicon data are tabulated over 0.2066–0.8266 micrometers.
SI_MIN_NM, SI_MAX_NM = 206.6, 826.6
MAX_WAVELENGTH_POINTS = 3000
TRUE_COLOR, FIT_COLOR, MEASURED_COLOR = "#2563eb", "#0d9488", "#a3aab7"


def wavelength_grid(settings):
    """Use a fixed step without exceeding the requested upper wavelength."""
    span = settings.wavelength_max_nm - settings.wavelength_min_nm
    count = int(np.floor(span / settings.wavelength_step_nm + 1e-9)) + 1
    return settings.wavelength_min_nm + np.arange(count) * settings.wavelength_step_nm


def validate_settings(settings):
    """Validate before allocating arrays or running the optical solver."""
    if not all(np.isfinite(v) for v in asdict(settings).values()):
        raise ValueError("All settings must be finite numbers.")
    if not SI_MIN_NM <= settings.wavelength_min_nm < settings.wavelength_max_nm <= SI_MAX_NM:
        raise ValueError(f"Choose increasing wavelengths within {SI_MIN_NM}–{SI_MAX_NM} nm (Si / Aspnes data range).")
    if settings.wavelength_step_nm <= 0:
        raise ValueError("Wavelength step must be positive.")
    count = int(np.floor((settings.wavelength_max_nm - settings.wavelength_min_nm) / settings.wavelength_step_nm + 1e-9)) + 1
    if not 3 <= count <= MAX_WAVELENGTH_POINTS:
        raise ValueError(f"Choose a wavelength step giving 3–{MAX_WAVELENGTH_POINTS:,} samples.")
    if not 0 < settings.angle_deg < 90:
        raise ValueError("Incidence angle must be between 0 and 90 degrees.")
    if settings.true_thickness_nm <= 0 or not 0 < settings.fit_min_nm < settings.fit_max_nm:
        raise ValueError("Thickness must be positive and fit bounds must be increasing.")
    if not settings.fit_min_nm <= settings.initial_guess_nm <= settings.fit_max_nm:
        raise ValueError("The initial guess must lie inside the fit bounds.")
    if min(settings.psi_noise_std_deg, settings.delta_noise_std_deg) <= 0:
        raise ValueError("Both noise standard deviations must be positive because they weight the fit.")
    if settings.random_seed < 0 or int(settings.random_seed) != settings.random_seed:
        raise ValueError("Random seed must be a nonnegative integer.")
    wl = wavelength_grid(settings)
    n = settings.n0 + 100 * settings.n1 / wl**2 + 1e7 * settings.n2 / wl**4
    k = settings.k0 + 100 * settings.k1 / wl**2 + 1e7 * settings.k2 / wl**4
    if np.any(n <= 0) or np.any(k < 0):
        raise ValueError("Cauchy coefficients must give positive n and nonnegative k across the wavelength grid.")


@st.cache_resource(show_spinner=False)
def silicon_material():
    """Load the read-only substrate once; pyElli bundles the RII database."""
    return elli.db.RII().get_mat("Si", "Aspnes")


def film_material(settings):
    return elli.Cauchy(settings.n0, settings.n1, settings.n2,
                       settings.k0, settings.k1, settings.k2).get_mat()


def simulate_psi_delta(thickness_nm, wavelengths_nm, angle_deg, film, substrate):
    structure = elli.Structure(elli.AIR, [elli.Layer(film, float(thickness_nm))], substrate)
    result = structure.evaluate(wavelengths_nm, angle_deg, solver=elli.Solver2x2)
    psi = np.asarray(result.psi, dtype=float).reshape(-1)
    delta = np.asarray(result.delta, dtype=float).reshape(-1)
    if not np.all(np.isfinite(psi)) or not np.all(np.isfinite(delta)):
        raise ValueError("The optical solver returned nonfinite values. Review the material and angle settings.")
    return psi, delta


def wrapped_angle_difference_deg(model_deg, measured_deg):
    """Shortest signed angular difference; Delta is periodic in 360 degrees."""
    return (model_deg - measured_deg + 180.0) % 360.0 - 180.0


def weighted_residual(psi, delta, psi_measured, delta_measured, settings):
    return np.concatenate([
        (psi - psi_measured) / settings.psi_noise_std_deg,
        wrapped_angle_difference_deg(delta, delta_measured) / settings.delta_noise_std_deg,
    ])


@st.cache_data(show_spinner=False, max_entries=24)
def analyze(settings):
    """Forward model, seeded synthetic measurements, and bounded thickness fit."""
    validate_settings(settings)
    wl = wavelength_grid(settings)
    film, substrate = film_material(settings), silicon_material()

    def model(thickness):
        return simulate_psi_delta(thickness, wl, settings.angle_deg, film, substrate)

    psi_true, delta_true = model(settings.true_thickness_nm)
    rng = np.random.default_rng(settings.random_seed)
    psi_measured = psi_true + rng.normal(0, settings.psi_noise_std_deg, psi_true.shape)
    delta_measured = delta_true + rng.normal(0, settings.delta_noise_std_deg, delta_true.shape)

    def residual(params):
        psi, delta = model(float(params[0]))
        return weighted_residual(psi, delta, psi_measured, delta_measured, settings)

    fit = least_squares(residual, x0=[settings.initial_guess_nm],
                        bounds=([settings.fit_min_nm], [settings.fit_max_nm]),
                        method="trf", max_nfev=500)
    thickness = float(fit.x[0])
    psi_fit, delta_fit = model(thickness)
    psi_residual = psi_fit - psi_measured
    delta_residual = wrapped_angle_difference_deg(delta_fit, delta_measured)
    data = pd.DataFrame({
        "Psi_true_deg": psi_true, "Delta_true_deg": delta_true,
        "Psi_measured_deg": psi_measured, "Delta_measured_deg": delta_measured,
        "Psi_fit_deg": psi_fit, "Delta_fit_deg": delta_fit,
        "Psi_residual_deg": psi_residual, "Delta_residual_deg": delta_residual,
    }, index=pd.Index(wl, name="Wavelength_nm"))
    report = {
        "fitted_thickness_nm": thickness,
        "absolute_error_nm": abs(thickness - settings.true_thickness_nm),
        "psi_residual_rms_deg": float(np.sqrt(np.mean(psi_residual**2))),
        "delta_residual_rms_deg": float(np.sqrt(np.mean(delta_residual**2))),
        "mean_normalized_squared_residual": float(np.mean(fit.fun**2)),
        "optimizer_success": bool(fit.success), "optimizer_message": str(fit.message),
        "function_evaluations": int(fit.nfev), "at_fit_bound": bool(fit.active_mask[0]),
    }
    return data, report


@st.cache_data(show_spinner=False, max_entries=24)
def objective_scan(settings, scan_min_nm, scan_max_nm, points):
    data, _ = analyze(settings)
    wl = data.index.to_numpy()
    film, substrate = film_material(settings), silicon_material()
    thicknesses = np.linspace(scan_min_nm, scan_max_nm, points)
    objective = []
    for thickness in thicknesses:
        psi, delta = simulate_psi_delta(thickness, wl, settings.angle_deg, film, substrate)
        residual = weighted_residual(psi, delta, data.Psi_measured_deg.to_numpy(),
                                     data.Delta_measured_deg.to_numpy(), settings)
        objective.append(float(np.mean(residual**2)))
    return pd.DataFrame({"Thickness_nm": thicknesses, "Mean_normalized_squared_residual": objective})


def style_figure(fig, title, height=570):
    fig.update_layout(template="plotly_white", title=dict(text=title, font=dict(size=16)), height=height,
                      margin=dict(l=20, r=20, t=65, b=125),
                      legend=dict(orientation="h", y=-0.22, x=0, yanchor="top", font=dict(size=11)),
                      hovermode="x unified", font=dict(size=13))
    fig.update_xaxes(showgrid=True, gridcolor="#eef1f5")
    fig.update_yaxes(showgrid=True, gridcolor="#eef1f5")
    return fig


def spectrum_figure(data, title, show_true=True, show_measured=True, show_fit=True):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10)
    for row, quantity in enumerate(["Psi", "Delta"], start=1):
        for suffix, label, color, visible in [
            ("true", "True model", TRUE_COLOR, show_true),
            ("measured", "Synthetic measurement", MEASURED_COLOR, show_measured),
            ("fit", "Recovered model", FIT_COLOR, show_fit),
        ]:
            if visible:
                measured = suffix == "measured"
                fig.add_trace(go.Scatter(
                    x=data.index, y=data[f"{quantity}_{suffix}_deg"], name=label,
                    legendgroup=suffix, showlegend=row == 1,
                    mode="markers" if measured else "lines",
                    marker=dict(size=4, color=color, opacity=0.65),
                    line=dict(color=color, width=2, dash="dash" if suffix == "true" and show_fit else "solid"),
                    hovertemplate="%{y:.4f}°<extra>%{fullData.name}</extra>",
                ), row=row, col=1)
        fig.update_yaxes(title_text=f"{'Ψ' if row == 1 else 'Δ'} (°)", row=row, col=1)
    fig.update_xaxes(title_text="Wavelength (nm)", row=2, col=1)
    return style_figure(fig, title)


def residual_figure(data):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10)
    for row, quantity in enumerate(["Psi", "Delta"], start=1):
        fig.add_trace(go.Scatter(x=data.index, y=data[f"{quantity}_residual_deg"],
                                 mode="markers", marker=dict(color=FIT_COLOR, size=4),
                                 showlegend=False), row=row, col=1)
        fig.add_hline(y=0, line_color="#9ca3af", line_dash="dash", row=row, col=1)
        fig.update_yaxes(title_text=f"{'Ψ' if row == 1 else 'Δ'} residual (°)", row=row, col=1)
    fig.update_xaxes(title_text="Wavelength (nm)", row=2, col=1)
    return style_figure(fig, "Fit residuals · model minus measurement")


def sidebar_settings():
    defaults = asdict(Settings())
    values = {}

    def number(key, label, minimum, maximum, step, fmt=None, help_text=None):
        kwargs = dict(min_value=minimum, max_value=maximum, value=defaults[key],
                      step=step, key=key, help=help_text)
        if fmt:
            kwargs["format"] = fmt
        values[key] = st.number_input(label, **kwargs)

    with st.sidebar:
        st.title("Experiment controls")
        st.caption("Change any value to recalculate. Defaults match the notebook.")
        if st.button("Reset notebook defaults", width="stretch"):
            for key, value in defaults.items():
                st.session_state[key] = value
            st.session_state["explorer_thickness"] = defaults["true_thickness_nm"]
        st.subheader("Film & geometry")
        number("true_thickness_nm", "True SiO₂ thickness (nm)", 0.01, 1000.0, 5.0)
        number("angle_deg", "Incidence angle (°)", 0.1, 89.9, 1.0)
        with st.expander("Wavelength grid", expanded=True):
            number("wavelength_min_nm", "Minimum wavelength (nm)", SI_MIN_NM, SI_MAX_NM, 10.0)
            number("wavelength_max_nm", "Maximum wavelength (nm)", SI_MIN_NM, SI_MAX_NM, 10.0)
            number("wavelength_step_nm", "Wavelength step (nm)", 0.1, 100.0, 0.5)
            st.caption("Restricted to the Si / Aspnes tabulated range. The last sample never exceeds the maximum.")
        with st.expander("Measurement noise"):
            number("psi_noise_std_deg", "Ψ noise standard deviation (°)", 0.001, 10.0, 0.01, "%.3f")
            number("delta_noise_std_deg", "Δ noise standard deviation (°)", 0.001, 10.0, 0.01, "%.3f")
            number("random_seed", "Random seed", 0, 2147483647, 1)
            st.caption("The same seed reproduces the same noise for a given grid.")
        with st.expander("Thickness fit"):
            number("initial_guess_nm", "Initial thickness guess (nm)", 0.01, 5000.0, 5.0)
            number("fit_min_nm", "Fit lower bound (nm)", 0.01, 5000.0, 1.0)
            number("fit_max_nm", "Fit upper bound (nm)", 0.01, 5000.0, 10.0)
        with st.expander("SiO₂ Cauchy coefficients"):
            st.caption("Material coefficients stay fixed during the thickness fit.")
            number("n0", "n₀", 0.01, 10.0, 0.001, "%.4f")
            for key, label in [("n1", "n₁"), ("n2", "n₂"), ("k0", "k₀"), ("k1", "k₁"), ("k2", "k₂")]:
                number(key, label, -100000.0, 100000.0, 0.01, "%.4f")
            st.markdown("[pyElli Cauchy convention](https://pyelli.readthedocs.io/en/latest/dispersions.html#cauchy)")
    return Settings(**values)


def main():
    st.set_page_config(page_title="Ellipsometry Lab", page_icon="🔬", layout="wide")
    settings = sidebar_settings()
    st.caption("OPTICAL METROLOGY / INTERACTIVE SIMULATION")
    st.title("Ellipsometry Lab")
    st.markdown("Explore a thin **SiO₂ film on silicon**, simulate Ψ and Δ, and recover its thickness from noisy synthetic measurements.")
    st.caption("Air → SiO₂ (Cauchy) → Si (Aspnes) · pyElli 2×2 solver · bounded least-squares thickness fit")
    try:
        with st.spinner("Simulating spectra and fitting film thickness…"):
            data, report = analyze(settings)
    except Exception as exc:
        st.error(f"Unable to calculate: {exc}")
        st.info("Review the sidebar inputs, or reset to the notebook defaults.")
        st.stop()

    columns = st.columns(4)
    for column, label, value in zip(columns,
                                   ["True thickness", "Recovered thickness", "Absolute error", "Wavelength samples"],
                                   [f"{settings.true_thickness_nm:.3f} nm", f"{report['fitted_thickness_nm']:.3f} nm",
                                    f"{report['absolute_error_nm']:.4f} nm", f"{len(data):,}"]):
        column.metric(label, value)
    if not report["optimizer_success"]:
        st.warning(f"The optimizer did not converge: {report['optimizer_message']}")
    if report["at_fit_bound"]:
        st.warning("The fit reached a thickness bound. Review the bounds and initial guess.")
    if not settings.fit_min_nm <= settings.true_thickness_nm <= settings.fit_max_nm:
        st.warning("The true thickness lies outside the fit bounds; this fit cannot recover it.")

    spectra, residuals, landscape, explorer, exports = st.tabs([
        "Spectra & fit", "Residuals", "Fit landscape", "Thickness explorer", "Data & export",
    ])
    with spectra:
        a, b, c = st.columns(3)
        show_true = a.checkbox("True model", value=True)
        show_measured = b.checkbox("Synthetic measurements", value=True)
        show_fit = c.checkbox("Recovered model", value=True)
        st.plotly_chart(spectrum_figure(data, "Synthetic experiment & recovered spectrum", show_true, show_measured, show_fit), width="stretch")
        st.caption("Hover for values; drag to zoom; double-click to reset. Δ uses the solver's angular convention; the fit wraps Δ differences across 360°.")
    with residuals:
        a, b, c = st.columns(3)
        a.metric("Ψ residual RMS", f"{report['psi_residual_rms_deg']:.4f}°")
        b.metric("Δ residual RMS", f"{report['delta_residual_rms_deg']:.4f}°")
        c.metric("Mean normalized squared residual", f"{report['mean_normalized_squared_residual']:.4f}")
        st.plotly_chart(residual_figure(data), width="stretch")
        with st.expander("Optimizer details"):
            st.json(report)
    with landscape:
        st.markdown("Inspect the fitting objective to see how the initial guess and local minima affect recovery.")
        with st.expander("Scan settings"):
            a, b, c = st.columns(3)
            scan_min = a.number_input("Scan lower thickness (nm)", min_value=0.01, max_value=5000.0, value=20.0, step=5.0)
            scan_max = b.number_input("Scan upper thickness (nm)", min_value=0.01, max_value=5000.0, value=200.0, step=5.0)
            scan_points = c.number_input("Scan samples", min_value=10, max_value=501, value=181, step=10)
        if scan_min >= scan_max:
            st.error("The scan lower thickness must be smaller than its upper thickness.")
        else:
            with st.spinner("Scanning thicknesses…"):
                scan = objective_scan(settings, scan_min, scan_max, scan_points)
            fig = go.Figure(go.Scatter(x=scan.Thickness_nm, y=np.maximum(scan.Mean_normalized_squared_residual, 1e-15),
                                       mode="lines", line=dict(color=FIT_COLOR), name="Objective"))
            fig.add_vline(x=settings.true_thickness_nm, line_dash="dash", line_color=TRUE_COLOR, annotation_text="True")
            fig.add_vline(x=report["fitted_thickness_nm"], line_dash="dot", line_color=FIT_COLOR, annotation_text="Recovered", annotation_position="bottom right")
            fig.update_xaxes(title_text="Trial SiO₂ thickness (nm)")
            fig.update_yaxes(title_text="Mean normalized squared residual", type="log")
            st.plotly_chart(style_figure(fig, "Thickness-fit objective", height=430), width="stretch")
            st.caption("Single-start least squares finds a local optimum. Optimizer success alone does not establish the global minimum. The scan evaluates only the chosen thickness interval.")
            st.download_button("Download objective scan CSV", scan.to_csv(index=False).encode("utf-8"),
                               "thickness_objective_scan.csv", "text/csv")
    with explorer:
        st.markdown("Move the slider to compare another thickness with the experiment's true spectrum.")
        trial = st.slider("Exploration thickness (nm)", min_value=0.01, max_value=1000.0,
                          value=float(settings.true_thickness_nm), step=0.01, key="explorer_thickness")
        psi, delta = simulate_psi_delta(trial, data.index.to_numpy(), settings.angle_deg,
                                       film_material(settings), silicon_material())
        trial_data = data.copy()
        trial_data["Psi_fit_deg"], trial_data["Delta_fit_deg"] = psi, delta
        fig = spectrum_figure(trial_data, f"Trial film thickness: {trial:.1f} nm", show_measured=False)
        for trace in fig.data:
            if trace.name == "Recovered model":
                trace.name = "Trial thickness"
        st.plotly_chart(fig, width="stretch")
        st.caption("The explorer changes only this comparison. The synthetic experiment and fitted result use the sidebar thickness.")
    with exports:
        st.dataframe(data.reset_index(), width="stretch", hide_index=True)
        a, b, c = st.columns(3)
        synthetic_columns = ["Psi_true_deg", "Delta_true_deg", "Psi_measured_deg", "Delta_measured_deg"]
        a.download_button("Download synthetic data CSV", data[synthetic_columns].to_csv().encode("utf-8"),
                          "synthetic_SiO2_on_Si_ellipsometry.csv", "text/csv", width="stretch")
        b.download_button("Download data & fit CSV", data.to_csv().encode("utf-8"),
                          "ellipsometry_data_and_fit.csv", "text/csv", width="stretch")
        c.download_button("Download settings & fit JSON", json.dumps({"settings": asdict(settings), "fit": report}, indent=2),
                          "ellipsometry_run.json", "application/json", width="stretch")
        with st.expander("Model & fitting equations"):
            st.latex(r"n(\lambda)=n_0+\frac{100n_1}{\lambda^2}+\frac{10^7n_2}{\lambda^4}")
            st.latex(r"k(\lambda)=k_0+\frac{100k_1}{\lambda^2}+\frac{10^7k_2}{\lambda^4}")
            st.markdown("Wavelengths and film thickness are in nm; Ψ, Δ, and incidence angle are in degrees. The six Cauchy coefficients and the substrate stay fixed while only film thickness is optimized.")
            st.markdown("The objective concatenates Ψ residuals divided by Ψ noise standard deviation and wrapped Δ residuals divided by Δ noise standard deviation, matching the notebook. Measurements use additive Gaussian noise.")
    st.divider()
    st.caption("Converted from Ellipsometer.ipynb · Synthetic measurements for simulation and exploration")


if __name__ == "__main__":
    main()
