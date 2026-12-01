# Plant Disease Classifier

Image classifier for 38 plant-disease classes (PlantVillage dataset).
The model name, image size, normalization values and test accuracy are stored in `config.json`.

## Files

| File | Purpose |
|---|---|
| `model_torchscript.pt` | Full model, loads with `torch.jit.load()` (no class definition needed) |
| `model_weights.pth` | PyTorch `state_dict` (needs the original model class) |
| `model.onnx` | ONNX export (opset 17, dynamic batch size) |
| `class_names.json` | Output index -> class name |
| `config.json` | Image size, normalization, accuracy, library versions |
| `predict.py` | Command-line prediction script |
| `app.py` | Gradio web app |

## Install

    pip install -r requirements.txt

## Predict from the command line

    python predict.py --image leaf.jpg --top_k 3

## Predict from Python

    from pathlib import Path
    import torch
    from PIL import Image
    from predict import build_preprocessing, load_settings, predict

    model_dir = Path(".")
    config, class_names = load_settings(model_dir)
    model = torch.jit.load("model_torchscript.pt", map_location="cpu").eval()
    image = Image.open("leaf.jpg").convert("RGB")
    print(predict(image, model, build_preprocessing(config), class_names, "cpu", top_k=3))

## Use the ONNX model

    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    from predict import build_preprocessing, load_settings
    from pathlib import Path

    config, class_names = load_settings(Path("."))
    batch = build_preprocessing(config)(Image.open("leaf.jpg").convert("RGB")).unsqueeze(0).numpy()
    logits = ort.InferenceSession("model.onnx").run(None, {"image": batch})[0]
    print(class_names[str(int(np.argmax(logits)))])

## Web app

    pip install gradio
    python app.py
