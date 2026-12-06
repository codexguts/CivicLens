# CivicLens Dataset Structure & Training Guide

Place labelled civic issue images inside `ml/dataset/` organized by class folder:

```text
ml/dataset/
├── Pothole/
│   ├── img_001.jpg
│   └── ...
├── Garbage/
│   ├── img_001.jpg
│   └── ...
├── Water leakage/
│   ├── img_001.jpg
│   └── ...
├── Broken streetlight/
│   ├── img_001.jpg
│   └── ...
└── Other/
    ├── img_001.jpg
    └── ...
```

## Recommended Public Datasets (Academic Use)
- **Potholes**: Kaggle *Pothole Detection Dataset* / Roboflow Road Damage datasets
- **Garbage**: *TrashNet* or Kaggle *Garbage Classification* datasets
- **Streetlights / Water Leakage / Other**: Curated open-license municipal infrastructure images

## Training & Evaluation Commands
```bash
python ml/train_model.py --dataset ml/dataset --epochs 10 --batch-size 16
python ml/evaluate_model.py --dataset ml/dataset
```

When `ml/saved_models/civiclens_mobilenetv2.pt` and `ml/saved_models/class_indices.json` exist, the Flask app loads them automatically on startup. Otherwise, CivicLens transparently activates **manual fallback mode**.
