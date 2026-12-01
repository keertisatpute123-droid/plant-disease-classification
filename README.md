# 🌿 Plant Disease Classification (PlantVillage, EfficientNet-B0)

Image classifier that recognizes **38 plant-disease and healthy-leaf classes** from a single leaf photo. It uses transfer learning with an ImageNet-pretrained **EfficientNet-B0** in PyTorch and was trained on a free Google Colab T4 GPU.

**Test accuracy: 99.47%** (macro F1 0.9935) on 8,146 held-out images.

## Results

| Metric (test set) | Score |
|---|---|
| Accuracy | 0.9947 |
| Macro precision | 0.9930 |
| Macro recall | 0.9941 |
| Macro F1 | 0.9935 |
| Macro ROC AUC (one-vs-rest) | ~1.0000 |

The model made 43 mistakes on 8,146 test images. The weakest classes were *Corn - Cercospora leaf spot (gray leaf spot)* (94.8% accuracy) and *Corn - Northern leaf blight* (95.9%), which the model confuses with each other. The confusion matrix also shows some mixing between Tomato late blight, early blight and leaf mold.

| | |
|---|---|
| ![Confusion matrix](results/06_confusion_matrix.png) | ![Per-class accuracy](results/07_per_class_accuracy.png) |
| ![Loss curve](results/01_loss_curve.png) | ![Accuracy curve](results/02_accuracy_curve.png) |

### Grad-CAM: what the model looks at
![Grad-CAM](results/11_gradcam.png)

More figures (ROC curves, learning-rate schedule, sample predictions, most confident mistakes, class distribution) are in [`results/`](results/).

## Method

- **Data:** [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), `color` folder only (54,305 images, 38 classes).
- **Split:** stratified 70 / 15 / 15 with a fixed seed: 38,013 train, 8,146 validation, 8,146 test, with a check that no image appears in two splits.
- **Augmentation (train only):** random resized crop, horizontal and vertical flips, rotation, color jitter.
- **Class imbalance:** class-weighted cross-entropy loss.
- **Training:** AdamW with a cosine schedule and mixed precision. Phase 1 trains the classifier head (3 epochs, lr 1e-3). Phase 2 fine-tunes the whole network (10 epochs, lr 1e-4). The best checkpoint is chosen by validation accuracy.

## Repository contents

```
├── plant_disease_classification.ipynb   Full Colab notebook (data to training to export)
├── deploy/                              Ready-to-use model files
│   ├── model_torchscript.pt             Loads with torch.jit.load(), no model class needed
│   ├── model_weights.pth                PyTorch state_dict
│   ├── model.onnx                       ONNX export (opset 17, dynamic batch)
│   ├── class_names.json, config.json    Labels, preprocessing settings, accuracy
│   ├── predict.py                       Command-line prediction script
│   ├── app.py                           Gradio web demo
│   └── requirements.txt
└── results/                             Figures (PNG) and metrics (CSV)
```

## Quick start

```bash
pip install -r deploy/requirements.txt
python deploy/predict.py --image leaf.jpg --top_k 3
```

Web demo:

```bash
pip install gradio
python deploy/app.py
```

## Reproduce the training

Open `plant_disease_classification.ipynb` in Google Colab, choose a **T4 GPU** runtime and run all cells. You need a Kaggle account (add `KAGGLE_USERNAME` and `KAGGLE_KEY` to Colab Secrets, or upload `kaggle.json`).

## Limitations

- PlantVillage photos are taken in a lab setting, on a plain background and mostly with one leaf per image. Accuracy on real field photos will be lower.
- The dataset contains several photos of the same leaf, and a random split can put them in different splits, so the test score is probably optimistic.
- This is a learning and demonstration project, not a tool for real agronomic decisions.

## License and credits

Code released under the MIT License (see `LICENSE`). Dataset: PlantVillage (Hughes & Salathé), via Kaggle.
