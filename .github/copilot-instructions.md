## Repo snapshot for AI coding agents

This repo implements a driver drowsiness detection demo using classical CV plus deep learning models.
Keep guidance concise and codebase-specific; do not give high-level generic advice.

Key files and directories
- `main.py` — entrypoint script for running the demo/experiment.
- `core/drowsiness_detector.py` — central detection logic (face/eye cascades, preprocessing, model inference).
- `model/` — trained model artifacts (`CNN_model.h5`, `CNN_RNN_model.h5`, `yolo_model.pt`) and Haar cascades under `model/haarcascade/`.
- `public/` — static assets (alarm sound: `alarm.mp3`, figs). Use external hosting or Git LFS for large binaries.
- `utils/` — helpers and configuration (`utils/config.py`, `utils/func.py`).

Big-picture architecture
- Lightweight script-based project: orchestration is in `main.py` which imports `core.drowsiness_detector` and `utils` helpers.
- Models are pre-trained and loaded at runtime from `model/`. The detector performs classical face/eye detection (Haar cascades) followed by feeding crops into Keras models in `model/*.h5`.
- No HTTP server or separate service processes — the code runs locally (scripts and notebooks). Focus work on model loading, preprocessing, and IO.

Developer patterns and conventions
- Single-file modules with procedural style are common (look at `core/drowsiness_detector.py`). Prefer minimal, focused edits.
- Configuration values live in `utils/config.py` — change these instead of hard-coding paths.
- Notebooks under `train/` and `model/` are for experimentation only; code changes to notebooks should preserve runnable cells.

Large files & storage
- Trained models (`*.h5`, `*.pt`) and some datasets are large. Standard practice in this repo is to keep model binaries under `model/` but avoid committing them directly to GitHub if they exceed repo limits.
- Use Git LFS to track `model/*.h5`, `model/*.pt`, and large audio/video files (see `.gitattributes`). If LFS is not available, store models externally (Releases, S3, Google Drive) and add download helpers in `utils/`.

How to change runtime behavior
- To switch models, edit the model path in `utils/config.py` or pass the path into `core.drowsiness_detector` constructors. Example: `model/CNN_model.h5` and `model/CNN_RNN_model.h5` are interchangeable depending on expected input shape.

Testing and quick checks
- Small smoke tests: run `python main.py` (requires a webcam or sample images). For headless checks, call the detector functions directly from a short script that imports `core.drowsiness_detector`.

Patterns to mirror in PRs
- Keep changes localized: update `utils/config.py` for config changes, not many scattered path edits.
- When adding heavy binaries, add a download script (e.g., `scripts/fetch_models.py`) and document expected model filenames.

Files to inspect first when debugging
- `core/drowsiness_detector.py` — model loading, preprocessing, and inference flow.
- `utils/config.py` — file paths and defaults.
- `main.py` — how the app is started and which functions are called.

Do NOT assume
- There's no CI or tests configured; don't add changes that require a build pipeline unless you also add the pipeline configs.
- That large model files are present on CI/remote — include fallbacks or clear error messages when model files are missing.

Examples from the codebase
- Model load: look for `load_model` usage in `core/drowsiness_detector.py` and the `model/` folder for concrete filenames.
- Cascades: `model/haarcascade/haarcascade_frontalface_default.xml` is used for face detection; prefer referencing it via `utils/config.py` paths.

If unsure, ask the maintainer to confirm before adding or removing model binaries.

End of AI agent instructions.
