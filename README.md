# Aqua-MAFRI: a matched-filter acoustic feeding response index

Code for **"Optimized aquaculture feeding through matched-filter audio signal processing and machine learning"**
Dror Ettlinger-Levy, Shai Kendler, Iris Meiri Ashkenazi, Shay Tal, Barak Fishbain
*Computers and Electronics in Agriculture* 243 (2026) 111412 · [Paper](https://www.sciencedirect.com/science/article/pii/S0168169926000074) · [Preprint PDF](https://fishbain.net.technion.ac.il/files/2025/07/Optimized-Aquaculture-Feeding-Through-Matched-Filter-Audio-Signal-Processing-and-Machine-Learning.pdf) · [Project page](https://USERNAME.github.io/aqua-mafri/)

A single gilthead seabream bite click is used as a matched-filter template over continuous
hydrophone recordings. A sliding-window count of matched-filter samples above a threshold gives a
continuous **feeding-intensity label**, which is then validated against fish age, time of day and time
since the previous feeding with XGBoost and Random Forest regression (cross-validated R² ≈ 0.90).

![Workflow](docs/static/images/fig1_workflow.jpg)

## Pipeline

| Step | Paper | Code |
|---|---|---|
| Spectral gating (STFT 2048/512, Hann, 1 s noise reference per segment, 1.5 SD) | Sec. 2.3, Eq. 2 | `aqua_mafri.preprocessing.spectral_gate` |
| 2048 Hz 5th-order zero-phase Butterworth high-pass | Sec. 2.3 | `aqua_mafri.preprocessing.high_pass_filter` |
| Bite template extraction | App. B | `scripts/extract_template.py` |
| Energy-normalised matched filter | Sec. 2.4, Eq. 3 | `aqua_mafri.matched_filter.matched_filter` |
| Mean over 1000-sample blocks (48 kHz → 48 Hz) | Sec. 2.4 | `aqua_mafri.matched_filter.block_average` |
| Sliding window: 10 min, 6 s step, count > 0.01 | Eq. 4, Table A.1 | `aqua_mafri.intensity.sliding_window_count` |
| Per-event peak label, daily normalisation, explanatory variables | Sec. 2.5 | `aqua_mafri.intensity.event_labels` |
| XGBoost / RF grid search, 10-fold CV, R², RMSE, MAE, 95 % CI, residual tests, importances | Sec. 2.5, 3.4, Tables 1, 2, A.2 | `aqua_mafri.validation` |
| Window/threshold ROC-AUC grid | Fig. 7 | `scripts/tune_window.py` |
| Overlapping-bite sensitivity | App. C | `scripts/overlap_sensitivity.py` |

## Install

```bash
git clone https://github.com/USERNAME/aqua-mafri.git
cd aqua-mafri
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data layout

Raw recordings are not included (the paper's data are available on request). See [data/README.md](data/README.md):

```
data/raw_wav/YYYYMMDDHHMMSS.wav   # multichannel 48 kHz segments, stem = start time
data/template/bite_template.npy   # preprocessed bite template
data/feeding_log.csv              # timestamp[,tank]
```

All settings live in [config.yaml](config.yaml). Paths are relative to the directory you run from.
Any value can be overridden from the command line:

```bash
python scripts/run_pipeline.py --set intensity.window_minutes=8 --set intensity.threshold=0.05
```

## Run

```bash
# 1. Build the template from one clean, isolated bite (App. B)
python scripts/extract_template.py --wav data/raw_wav/20241030085700.wav --channel 0 --start 1234.5 --duration 1.0

# 2. WAV -> 48 Hz matched-filter trace -> sliding-window intensity (per channel)
python scripts/run_pipeline.py

# 3. One row per feeding event: peak label + age, time of day, time since previous feeding
python scripts/build_events.py

# 4. Regression validation (Table 1; use --target label_raw for the unnormalised row of Table 2)
python scripts/validate_models.py
python scripts/validate_models.py --target label_raw

# 5. Figures, window tuning, overlap analysis
python scripts/make_figures.py --channel 0 --day 2024-11-03 --wav data/raw_wav/20241103080000.wav
python scripts/tune_window.py --channel 0
python scripts/overlap_sensitivity.py
```

Outputs go to `outputs/`: `mf48/`, `intensity/`, `events.csv`, `validation/`, `figures/`, `tuning/`, `overlap/`.

### Smoke test without real data

```bash
python scripts/make_synthetic_data.py
S="--set paths.wav_dir=data/synthetic/raw_wav --set paths.template=data/synthetic/template/bite_template.npy --set paths.feeding_log=data/synthetic/feeding_log.csv --set paths.output_dir=outputs/synthetic --set events.search_before_minutes=0"
python scripts/run_pipeline.py $S --channels 0 1
python scripts/build_events.py $S
python scripts/validate_models.py --events data/synthetic/synthetic_events.csv --set paths.output_dir=outputs/synthetic
python -m pytest -q
```

The synthetic data only exercise the code. Their numbers are not the paper's results. In zsh, run the commands under `bash` or write the overrides out in full.

## Notes on reproducibility

- **Reimplemented parts.** The original repositories did not contain the event table, regression
  validation, window tuning or most figure code. These were rewritten from the paper's description
  (Sec. 2.5, Tables A.1/A.2), so small numerical differences from the published values are expected.
  The template-vs-random-template SNR comparison (Eq. 5) is not included.
- **Spectral gating mode.** The paper describes stationary gating (1 s noise profile, 1.5 SD), and
  that is the default here (`preprocessing.stationary: true`). Some of the original experiment
  scripts called `noisereduce` with its default non-stationary mode. Set `stationary: false` to compare.
- **Time stamps.** Each sliding-window value is stamped at the *end* of its window, so peaks may
  appear slightly after the activity they summarise. Event peaks are searched in
  `[t − search_before_minutes, t + search_after_minutes]` around each logged feeding.
- **Memory.** Each channel of each WAV segment is processed on its own (about 0.5 GB for a 40-min segment at 48 kHz).

## Project page

The page lives in [docs/](docs/) and is served by GitHub Pages
(Settings → Pages → *Deploy from a branch* → `main` / `docs`). `docs/.nojekyll` disables Jekyll.
To preview locally: `python -m http.server 8000 --directory docs`.

## TODO: project page placeholders

Each placeholder shows on the page as a dashed 16:9 box. Add the file at the given path, then
replace the placeholder `<div>` with the commented-out `<video>`, `<audio>` or `<img>` tag that sits right above it in `docs/index.html`.

| Section | Placeholder | Expected file |
|---|---|---|
| Hero | VIDEO 1: audio + matched filter (looping, muted, autoplay) | `docs/static/videos/video1_audio_matched_filter.mp4` (+ optional poster `docs/static/images/video1_poster.jpg`) |
| Listen to a bite | Bite audio player | `docs/static/audio/bite_template.wav` |
| Listen to a bite | Bite template waveform | `docs/static/images/bite_template_waveform.png` |
| Pipeline, step 1 | Acquisition figure | `docs/static/images/step1_acquisition.jpg` |
| Pipeline, step 2 | Preprocessing figure | `docs/static/images/step2_preprocessing.jpg` |
| Pipeline, step 3 | Matched filter + sliding window figure | `docs/static/images/step3_matched_filter.jpg` |
| Pipeline, step 4 | Regression validation figure | `docs/static/images/step4_regression.jpg` |
| Results | VIDEO 2: to be decided | `docs/static/videos/video2.mp4` (+ optional poster `docs/static/images/video2_poster.jpg`) |

Other TODOs:

- Replace `USERNAME` in the Code button (`docs/index.html`) and in this README with the real GitHub path.
- Suggested sources: `bite_template.wav` and `bite_template_waveform.png` come from `scripts/extract_template.py`; `fig5_spectrograms.jpg`, `fig6_matched_filter.jpg` and `fig10_time_of_day.jpg` in `docs/static/images/` could serve as step 2–4 images.

## Citation

```bibtex
@article{ettlingerlevy2026optimized,
  title   = {Optimized aquaculture feeding through matched-filter audio signal processing and machine learning},
  author  = {Ettlinger-Levy, Dror and Kendler, Shai and Meiri Ashkenazi, Iris and Tal, Shay and Fishbain, Barak},
  journal = {Computers and Electronics in Agriculture},
  volume  = {243},
  pages   = {111412},
  year    = {2026},
  doi     = {10.1016/j.compag.2026.111412}
}
```

## License

Code: [MIT](LICENSE). The paper and its figures (reproduced on the project page) are © the authors, CC BY-NC 4.0.

Funding: Israeli Ministry of Science and Technology (grants #4348, #5543, #6796) and the Israeli Water Authority.
