# Ellipsometry Lab

A single-file Streamlit conversion of `Ellipsometer.ipynb`. All app logic lives in `ellipsometer_app.py`; the notebook is not needed to run it.

## Run locally

Use Python 3.12 or 3.13. Open a terminal in the folder containing these files:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run ellipsometer_app.py
```

Then open the local URL printed by Streamlit (normally http://localhost:8501).

On macOS or Linux, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

## Use the website

- Change film thickness, incidence angle, wavelengths, noise, seed, initial guess, fit bounds, or Cauchy coefficients in the sidebar. Results recalculate when a change is committed (press Enter or leave a numeric input).
- **Spectra & fit:** compare ideal, synthetic, and fitted spectra; toggle traces and zoom.
- **Residuals:** inspect Ψ and wrapped Δ residuals, RMS values, and optimizer details.
- **Fit landscape:** change the thickness scan range and sample count; download the objective scan.
- **Thickness explorer:** adjust a separate trial thickness without changing the synthetic experiment.
- **Data & export:** download the original four-column synthetic CSV, the full data and fit CSV, or settings and fit diagnostics as JSON.
- **Reset notebook defaults** restores the original model and fit parameters.

## Scientific behavior

The default run uses 100 nm SiO₂ on Si, 400–800 nm in 2 nm steps, 70° incidence, Ψ noise of 0.10°, Δ noise of 0.20°, seed 7, a 70 nm initial guess, and fit bounds of 1–500 nm. The Cauchy defaults are `(1.452, 36, 0, 0, 0, 0)`.

The app retains the notebook's pyElli `Solver2x2`, Aspnes silicon substrate, seeded additive Gaussian noise, noise-normalized residuals, angular wrapping for Δ, and SciPy bounded least-squares fit. Only thickness is fitted; material coefficients remain fixed.

Wavelengths are restricted to the silicon database range, 206.6–826.6 nm, and to 3–3,000 samples. An uneven wavelength interval stops at the last full step before its upper limit, avoiding the notebook's potential overshoot. Noise standard deviations must be positive because they also weight the fit. Invalid settings display an explanation instead of running the solver.

The optimizer is a single-start local fit, as in the notebook. A successful optimizer may still find a local minimum. Use the objective landscape and initial guess to investigate. Changing SiO₂ coefficients changes the assumed film material; results use those chosen coefficients, with no claim of material calibration.

The refractive-index database is bundled with pyElli; the app does not fetch optical data at runtime. Cached results are reused for identical settings. Downloads happen only when the user clicks an export button.

## Publish with Streamlit Community Cloud

Upload `ellipsometer_app.py` and `requirements.txt` to a GitHub repository, then create an app in Streamlit Community Cloud and select `ellipsometer_app.py` as the entry point. Choose Python 3.12 under advanced settings. This folder is deployment-ready, but no public deployment is created by this conversion.

Official references: [Streamlit deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app), [interactive charts](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart), and [pyElli dispersion conventions](https://pyelli.readthedocs.io/en/latest/dispersions.html#cauchy).
