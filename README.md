# Arabic-Indic Handwritten Digit Recognition

A five-person project pipeline for recognizing handwritten Arabic-Indic digits (٠١٢٣٤٥٦٧٨٩) from a single digit or a multi-digit image.

## Stack
- Python, PyTorch, torchvision
- OpenCV
- Streamlit
- scikit-learn, matplotlib, pandas

## Important dataset note
This repository contains the complete project code, not a fabricated dataset or pre-trained weights. Obtain a legally usable handwritten Arabic-digit dataset (for example, MADBase/MADBase-compatible data), record its exact source/license in `DATASET_CARD.md`, and place the images in the folder structure below. The scripts accept folder-based datasets and normalize common Arabic/Persian/Western digit labels.

## Dataset folder format

Put source images in `data/raw/` using one folder per class. Folder names can be Western digits (`0`...`9`) or Arabic-Indic digits (`٠`...`٩`).

```text
data/raw/
  0/ image001.png ...
  1/ ...
  ...
  9/ ...
```

You may also use a single `data/raw/<class>/...` level. Images should contain one centered digit for classification. For the segmentation demo, put multi-digit images in `data/samples/`.

Run:
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/prepare_dataset.py --source data/raw --output data/processed --train 0.70 --val 0.15 --test 0.15
python -m src.training.train --model cnn --data data/processed --epochs 20
python -m src.training.train --model resnet18 --data data/processed --epochs 15
python -m src.evaluation.evaluate --model cnn --data data/processed/test
python -m src.evaluation.evaluate --model resnet18 --data data/processed/test
streamlit run app.py
```

The split script uses a fixed seed and stratified per-class splitting. Never split augmented copies of the same original across train/validation/test. If multiple handwriting samples come from the same writer, writer-independent splitting is preferable; see `DATASET_CARD.md`.

## Segmentation assumptions
The OpenCV segmentation module expects dark handwritten ink on a light background by default. It finds connected contours, filters tiny components, sorts left-to-right, and returns normalized 28x28 grayscale crops. For Arabic text written right-to-left, choose the `rtl` ordering option in the app. Touching digits may not separate reliably with contours; such cases require watershed/projection-profile refinement or manual annotation.

## Project members
1. Dataset & Data Preparation
2. OpenCV Preprocessing & Segmentation
3. Custom CNN
4. Transfer Learning & Model Comparison
5. Application & Integration

## Reproducibility
- Set random seeds in training.
- Save best checkpoints under `artifacts/`.
- Save training history and metrics as JSON/CSV.
- Record dataset version, source, license, and preprocessing choices.
- Do not report accuracy until evaluation has actually run on the held-out test set.
