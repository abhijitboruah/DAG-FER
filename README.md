# DAG-FER: Dual-Stream Appearance–Geometry Network for Facial Expression Recognition

Code for training and evaluating DAG-FER, a lightweight dual-stream model for
facial expression recognition. One stream reads the appearance of the face with
a ConvNeXt-Tiny backbone and a two-layer Vision Transformer encoder. The second
stream reads the geometry of the face by representing six facial measurements as
the nodes of a small anatomical graph and processing them with a Graph Attention
Network. The two streams are each normalized on their own before they are joined,
and a classifier predicts the expression. The trained model can be exported to
ONNX and run in real time on a Raspberry Pi 5.

## Repository layout

```
notebooks/
  01_extract_features_rafdb.ipynb       extract the six facial measurements for RAF-DB
  02_train_eval_rafdb.ipynb             train and evaluate on the official RAF-DB test set
  01_extract_features_affectnet.ipynb   extract the six facial measurements for AffectNet
  02_train_eval_affectnet.ipynb         train and evaluate on the AffectNet validation split
```

The notebooks are written for Google Colab with the dataset held on Google Drive,
but they run anywhere with the same packages and paths adjusted.

## Data

The code uses two datasets, which are obtained from their original sources.

- **RAF-DB.** The official aligned images and the official train and test labels.
  The notebooks use the official training partition (12,271 images) for training
  and the official test partition (3,068 images) for testing.
- **AffectNet.** A balanced subset with eight expression classes, provided with a
  training split (16,108 images) and a validation split (14,518 images). This is
  not the official AffectNet benchmark, and results on it are not directly
  comparable to results reported on the official benchmark.

The datasets are not redistributed here. Set the paths at the top of each
notebook to point to your own copies.

## How to run

1. Run `01_extract_features_*` first. It uses dlib to detect 68 facial landmarks
   and computes six measurements per image: the mouth width, the mouth height,
   the openness of each eye, and the lift of each eyebrow. The measurements are
   written to a single CSV. Extraction saves its progress and can be resumed.
2. Run `02_train_eval_*`. It trains the model and evaluates it on the held-out
   test or validation split, then writes the accuracy, the per-class report, and
   the confusion matrix.

Training uses on-the-fly augmentation on the training split only, a class-weighted
cross-entropy loss, the AdamW optimizer with a differential learning rate, a cosine
annealing schedule, label smoothing, and automatic mixed precision. A checkpoint
is written after every epoch, so training can be resumed if it is interrupted.

## Ablation

In `02_train_eval_rafdb.ipynb`, set `MODEL_VARIANT` to one of the following and run
the notebook once per value:

- `anatomical` — the full dual-stream model with the anatomical-graph geometry stream.
- `visual_only` — the appearance stream only.
- `geom_only` — the geometry stream only.
- `no_norm` — the full model with the per-stream normalization removed.
- `full`, `selfattn` — additional geometry variants (fully connected graph, plain self-attention).

## Requirements

See `requirements.txt`. The main dependencies are PyTorch, timm, dlib, OpenCV,
scikit-learn, and pandas.

## License

Released under the MIT License. See `LICENSE`.
