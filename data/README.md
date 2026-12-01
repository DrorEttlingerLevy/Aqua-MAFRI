# Data layout

Raw recordings are not part of this repository (the paper states data are available on request).
Put your files here; everything under `data/` except this README is git-ignored.

```
data/
├── raw_wav/                  # one multichannel WAV per recording segment (~40 min each in the paper)
│   ├── 20241030085700.wav    # file stem = segment start time, format audio.filename_format (YYYYMMDDHHMMSS)
│   └── ...
├── template/
│   └── bite_template.npy     # preprocessed bite template (scripts/extract_template.py writes it)
└── feeding_log.csv           # logged feeding times
```

**WAV files**: 48 kHz, any bit depth, 6 channels in the paper (3 tanks × 2 hydrophones).
The channel → tank mapping is set under `tanks:` in `config.yaml`.

**feeding_log.csv**: one row per feeding. `tank` is optional; without it every feeding
applies to every channel.

```csv
timestamp,tank
2024-10-30 12:30:00,1
2024-10-30 16:30:00,1
2024-10-31 08:00:00,1
```

**Template**: `.npy`, `.wav`/`.flac` or `.parquet` (first numeric column) are accepted.
It must already be preprocessed (spectral gating + high-pass), which `extract_template.py` does.
