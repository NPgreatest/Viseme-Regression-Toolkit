# 576 Audio Final – Viseme Regression Toolkit

This project trains a lightweight audio-to-viseme regressor and renders mouth-animation videos that stay in sync with speech. Audio-only utterances are converted into mel-spectrograms, regressed into continuous mouth opening curves, quantized to five viseme classes, and finally rendered into video frames driven by sprite sheets.

## Repository Layout

- `scripts/generate_dataset.py` – builds pseudo-labeled mel/open-rate/viseme triplets from WAV files in `data/voices`.
- `scripts/train.py` – trains the `VisemeRegressor` model defined in `models/viseme_regression.py`.
- `scripts/inference.py` – predicts viseme sequences from raw audio using a trained checkpoint.
- `scripts/render_video.py` – creates a talking-mouth MP4 by pairing visemes with mouth sprites and the original audio.
- `generate_pseudo_labels.py` – optional Mediapipe pipeline that estimates visemes directly from face videos.
- `scripts/inspect_dataset.py` – prints statistics for the generated pseudo dataset.
- `utils/` – audio helpers, dataset loader, and fallback viseme heuristics.
- `renderer/` – five mouth images (`mouth_0.png`–`mouth_4.png`) used for rendering.
- `config.yaml` – centralizes hyper-parameters for dataset paths, training, inference, and rendering.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

MoviePy depends on FFmpeg, so make sure it is installed and visible on your `PATH`. Mediapipe and OpenCV use system video codecs; installing via `pip` is usually sufficient on macOS/Linux.

## Data Preparation

1. Place raw WAV clips inside `data/voices/` (16 kHz mono recommended).
2. Generate pseudo labels:
   ```bash
   python scripts/generate_dataset.py
   ```
   The script creates `sample_xxxx_mel.npy`, `sample_xxxx_open.npy`, and `sample_xxxx_viseme.npy` files under `data/pseudo/`, padding or trimming sequences as needed while enhancing the mouth-opening curves.
3. Inspect the dataset if desired:
   ```bash
   python scripts/inspect_dataset.py
   ```

If you have reference videos instead of WAVs, run `python generate_pseudo_labels.py --video your_clip.mp4` (edit the script paths accordingly) to extract visemes via Mediapipe and convert them into training-ready targets.

## Training

```bash
python scripts/train.py
```

Key defaults (see `config.yaml`):

- Batch size: 4
- Epochs: 25
- Optimizer: Adam (`lr=1e-4`)

The best checkpoint is written to `models/viseme_regressor.pt`. Adjust hyper-parameters directly in `scripts/train.py` or mirror them in the YAML file.

## Inference

Predict visemes from a new audio clip using a trained checkpoint:

```bash
python scripts/inference.py --audio data/demo.wav --output out/viseme.npy --fps 25
```

Steps performed:

1. Convert WAV to mel-spectrogram (`utils/audio.wav_to_mel`).
2. Run the GRU-based regressor to get per-frame open-rate scores.
3. Smooth with Gaussian + EMA filters.
4. Resample to match the target FPS and quantize into five discrete visemes.

`out/viseme.npy` can be fed into the renderer or any downstream animation system. A fallback viseme generator based on frame energy exists in `utils/fallback_viseme.py` for debugging.

## Rendering

Provide the predicted visemes, the original audio, and the sprite sheet to produce a talking-mouth MP4:

```bash
python scripts/render_video.py \
  --viseme out/viseme.npy \
  --audio data/demo.wav \
  --fps 25 \
  --output out/output.mp4
```

- `renderer/mouth_0.png`–`mouth_4.png` are resized to `512x512` by default; edit `TARGET_SIZE` for other resolutions.
- Replace the sprite assets to match your art direction or character identity.

## Optional: Video-Based Labels

`generate_pseudo_labels.py` uses Mediapipe Face Mesh and OpenCV to assess mouth opening ratios frame-by-frame and discretize them into viseme labels. This is useful when you have ground-truth talking-head videos instead of synthetic TTS clips. Update the input/output paths inside the script before running:

```bash
python generate_pseudo_labels.py
```

## Notes

- The repository ships with a sample checkpoint (`models/viseme_regressor.pt`) and example data in `data/` to simplify testing, but large datasets should be ignored via `.gitignore`.
- Keep `renderer/` synchronized with the viseme count expected by the model (five states by default).
- For reproducibility, seed NumPy/PyTorch and lock versions inside `requirements.txt`.
