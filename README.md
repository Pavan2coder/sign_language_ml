# Sign Language ML — ISL500 Recognition

Indian Sign Language (ISL) recognition from **MediaPipe hand-landmark sequences**
using a **PyTorch GRU classifier**.

- **ISL500 model** — 500 isolated signs, trained on the ISL-DATA landmark dataset.
- **Custom model** — your own signs/phrases recorded from a webcam, trained separately.
- **Hybrid recognizer** — arbitrates between both models.
- **Serving** — FastAPI backend and a real-time webcam demo.

## Results (ISL500, test set)

From `reports/test_metrics.json` (best checkpoint, epoch 15, 17,256 test samples):

| Metric | Value |
|---|---|
| Top-1 accuracy | **90.44%** |
| Top-5 accuracy | **98.78%** |
| Macro F1 | 0.903 |
| Test loss | 0.3845 |

---

## Project structure

```
sign-lan/
├── data/
│   ├── processed/                # unused placeholder (ISL data lives in D:\ISL-DATA)
│   ├── custom_raw/               # webcam recordings (.npz) + custom_records.csv
│   └── custom_processed/         # processed custom data (CUSTOM_PROCESSED_DIR)
├── models/checkpoints/
│   ├── best_model.pt             # best ISL500 checkpoint (by val loss)
│   ├── latest_checkpoint.pt      # resumable checkpoint, updated every epoch
│   ├── label_to_id.json          # ISL500 label → id
│   ├── custom_model.pt           # custom-vocabulary model (after train_custom.py)
│   └── custom_label_to_id.json   # custom label → id
├── notebooks/                    # exploration notebooks (currently empty)
├── reports/
│   ├── dataset_analysis.txt
│   ├── training_history.csv
│   ├── evaluation_report.txt
│   ├── classification_report.csv
│   ├── confusion_matrix.csv / .npy
│   └── test_metrics.json
├── src/
│   ├── config.py                 # all paths and hyperparameters
│   ├── dataset_analysis.py       # dataset verification
│   ├── data_loader.py            # HDF5 / landmark file loading
│   ├── preprocessing.py          # normalise + pad/truncate
│   ├── feature_extraction.py     # PyTorch Dataset / DataLoader
│   ├── train.py                  # ISL500 GRU training
│   ├── evaluate.py               # ISL500 test-set evaluation
│   ├── predict.py                # ISL500 inference (SignPredictor)
│   ├── record_custom.py          # webcam recorder for custom signs
│   ├── train_custom.py           # custom-vocabulary training
│   ├── hybrid_predict.py         # ISL500 + custom arbitration (HybridSignPredictor)
│   ├── api.py                    # FastAPI backend
│   └── demo_webcam.py            # real-time webcam demo
├── tests/
│   ├── test_custom_pipeline.py
│   └── test_tracking_and_capture.py
├── pytest.ini
└── requirements.txt
```

---

## Dataset (ISL500)

| Item | Detail |
|---|---|
| Source | ISL-DATA MediaPipe landmarks |
| Location | `D:\ISL-DATA\Landmarks\MediaPipe` (set `DATASET_ROOT` in `src/config.py`) |
| Train mapping | `D:\ISL-DATA\MappingFiles\PersonDependentTrain.csv` |
| Test mapping | `D:\ISL-DATA\MappingFiles\PersonDependentTest.csv` |
| Train samples | 69,504 (15% held out for validation) |
| Test samples | 17,256 |
| Classes | 500 |
| H5 shape | `(frames, 2, 21, 3)` — frames × hands × landmarks × xyz |
| Model input | `(150, 126)` after preprocessing |

### Preprocessing

```
(F, 2, 21, 3)  raw landmarks
   ▼ remove_empty_frames()   drop frames where both hands are zero
   ▼ normalize_landmarks()   wrist-centering + scale, per hand per frame
   ▼ flatten_frames()        (F', 2, 21, 3) → (F', 126)
   ▼ pad_or_truncate()       to 150 frames
(150, 126)
```

## Model

```
Input  : (batch, 150, 126)
GRU    : 2 layers, hidden=256, dropout=0.3
Head   : LayerNorm → Linear(256,256) → ReLU → Dropout → Linear(256,500)
Output : (batch, 500) logits      Params: 884,468
```

The custom model uses the same design with `hidden=128` by default.

---

## Setup (Windows PowerShell)

Developed on an RTX 5050 Laptop GPU (8 GB, CUDA 12.8). CPU also works, just slower.

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install python-multipart   # needed by the /predict/file upload endpoint
```

Check the environment:

```powershell
python src/train.py --check
```

---

## ISL500 workflow

```powershell
python src/dataset_analysis.py        # verify dataset → reports/dataset_analysis.txt
python src/preprocessing.py           # preprocessing smoke test
python src/train.py --smoke           # 2-epoch end-to-end GPU smoke test
python src/train.py                   # full training (30 epochs, batch 32, lr 1e-3)
python src/train.py --resume          # resume from latest_checkpoint.pt
python src/evaluate.py                # final test-set evaluation (run after training)
python src/predict.py --sample-index 5
```

`train.py` flags: `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--check`, `--smoke`, `--resume`.
`evaluate.py` flags: `--checkpoint`, `--batch-size`, `--smoke`.
`predict.py` flags: `--checkpoint`, `--sample-index`, `--path <file.h5>`.

Training uses early stopping (patience 5). Checkpoints store model/optimizer/scheduler
state, epoch, label map, config and RNG states, and are written atomically
(temp file → rename) so an interrupted save never corrupts the previous one.

Key settings in `src/config.py`: `MAX_SEQ_LEN=150`, `FEATURE_DIM=126`, `NUM_CLASSES=500`,
`DEFAULT_EPOCHS=30`, `DEFAULT_BATCH_SIZE=32`, `DEFAULT_LR=1e-3`, `DEFAULT_WEIGHT_DECAY=1e-4`, `PATIENCE=5`,
`VAL_FRACTION=0.15`, `GRU_HIDDEN_SIZE=256`, `GRU_NUM_LAYERS=2`.

---

## Custom vocabulary + hybrid recognizer

Adds your own signs without touching `best_model.pt`.

Target labels (`CUSTOM_TARGET_LABELS` in `src/config.py`):
- Isolated signs: `Bye`, `Sorry`, `HelpMe`
- Phrases: `HowAreYou`, `WhereAreYou`, `WhatAreYouDoing`, `YouAreLookingBeautiful`

### 1. Record

```powershell
python src/record_custom.py --list-labels
python src/record_custom.py --label Bye --signer signer01 --reps 10
python src/record_custom.py --status
```

Recordings are saved as `.npz` under `data/custom_raw/`, registered in
`data/custom_raw/custom_records.csv`.

Useful flags: `--camera`, `--countdown 3`, `--max-frames 150`, `--auto-save`,
`--smoothing`, `--save-smoothed`, `--detection-confidence 0.70`,
`--tracking-confidence 0.60`, `--width 1280 --height 720 --fps 30`, `--output-dir`.

Keys: `SPACE` countdown + record · `S`/`ENTER` save · `R` retry · `N` next label ·
`1–7` pick label · `Q`/`ESC` quit.

### 2. Train

```powershell
python src/train_custom.py --validate-only   # check dataset stats only
python src/train_custom.py --smoke           # quick isolated smoke run
python src/train_custom.py --epochs 30 --batch-size 16 --lr 1e-3
```

Splits are stratified by signer to avoid signer leakage. Other flags: `--data-dir`, `--hidden-size`.

Outputs: `models/checkpoints/custom_model.pt`, `models/checkpoints/custom_label_to_id.json`,
`reports/custom_training_history.csv`, `reports/custom_test_metrics.json`.

### 3. Predict

```powershell
python src/hybrid_predict.py --path data/custom_raw/sample.npz --mode hybrid --top-k 5
```

Modes: `isl500` (500-class only), `custom` (custom only), `hybrid` (calibrated
threshold + margin arbitration between both).

---

## FastAPI backend

```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service status |
| GET | `/health` | Device, model status, class count |
| GET | `/labels?recognizer=all\|isl500\|custom` | Supported labels |
| POST | `/predict` | Classify a JSON landmark sequence |
| POST | `/predict/file` | Classify an uploaded `.npz` / `.h5` file (form: `file`, `top_k`, `recognizer`) |
| GET | `/docs` | Swagger UI |

`POST /predict` body:

```json
{
  "landmarks": [[[[0.0, 0.0, 0.0], "... (frames, 2, 21, 3)"]]],
  "top_k": 5,
  "recognizer": "isl500"
}
```

`top_k` is 1–50; `recognizer` is `isl500` (default), `custom` or `hybrid`.

Response:

```json
{
  "label": "Absent",
  "confidence": 0.9990,
  "class_id": 0,
  "top_k": [
    {"label": "Absent", "confidence": 0.9990, "class_id": 0},
    {"label": "Tape", "confidence": 0.0009, "class_id": 412}
  ],
  "raw_frame_count": 150,
  "effective_seq_len": 41
}
```

---

## Real-time webcam demo

```powershell
python src/demo_webcam.py                          # local GPU inference, ISL500
python src/demo_webcam.py --recognizer hybrid      # ISL500 + custom
python src/demo_webcam.py --use-api --api-url http://127.0.0.1:8000/predict
```

| Flag | Default | Description |
|---|---|---|
| `--camera` | `0` | OpenCV device index |
| `--recognizer` | `isl500` | `isl500`, `custom` or `hybrid` |
| `--use-api` | off | Send sequences to the FastAPI backend |
| `--api-url` | `http://127.0.0.1:8000/predict` | API endpoint |
| `--checkpoint` | `best_model.pt` | Custom checkpoint path |
| `--max-seq-len` | `150` | Rolling buffer length (frames) |
| `--interval` | `5` | Frames between predictions (continuous mode) |

Keys: `Q`/`ESC` quit · `SPACE` predict now (start/stop clip in manual mode) ·
`C` clear buffer · `M` toggle continuous/manual · `T` cycle ISL500 → CUSTOM → HYBRID.

---

## Tests

```powershell
python -m pytest tests -v
```

---

## Author

**Pavan2coder** — GitHub: [@Pavan2coder](https://github.com/Pavan2coder)

## Acknowledgements

- MediaPipe (Google) for hand landmark detection
- The Indian Sign Language research community
