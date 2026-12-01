"""Classify a plant leaf photo with the saved TorchScript model.

Example:
    python predict.py --image leaf.jpg --top_k 3
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent
MODEL_FILE_NAME = "model_torchscript.pt"


def load_settings(model_dir):
    """Read config.json and class_names.json from the model folder."""
    config = json.loads((model_dir / "config.json").read_text())
    class_names = json.loads((model_dir / "class_names.json").read_text())
    return config, class_names


def build_preprocessing(config):
    """Build the same resize and normalize steps used for validation images."""
    image_size = config["image_size"]
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(config["normalize_mean"], config["normalize_std"]),
    ])


def predict(image, model, preprocessing, class_names, device, top_k):
    """Return the top-k (class name, probability) pairs for one PIL image."""
    batch = preprocessing(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(batch), dim=1)[0]
    top_k = min(top_k, len(class_names))
    top_probabilities, top_indices = probabilities.topk(top_k)
    return [
        (class_names[str(index)], probability)
        for index, probability in zip(top_indices.tolist(), top_probabilities.tolist())
    ]


def main():
    """Read the command line, run the model and print the predictions."""
    parser = argparse.ArgumentParser(description="Classify a plant leaf image.")
    parser.add_argument("--image", required=True, help="path to a leaf image")
    parser.add_argument("--top_k", type=int, default=3, help="how many predictions to show")
    parser.add_argument("--model_dir", type=Path, default=DEFAULT_MODEL_DIR,
                        help="folder with the saved model files")
    args = parser.parse_args()

    # Use the GPU when there is one, otherwise fall back to the CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config, class_names = load_settings(args.model_dir)
    model = torch.jit.load(str(args.model_dir / MODEL_FILE_NAME), map_location=device).eval()
    preprocessing = build_preprocessing(config)

    image = Image.open(args.image).convert("RGB")
    predictions = predict(image, model, preprocessing, class_names, device, args.top_k)
    print(f"Top {len(predictions)} predictions for {args.image} (device: {device}):")
    for class_name, probability in predictions:
        print(f"  {probability:7.2%}  {class_name}")


if __name__ == "__main__":
    main()
