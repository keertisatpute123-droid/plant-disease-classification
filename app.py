"""Small Gradio app: upload a leaf image and see the top predictions."""
from pathlib import Path

import gradio as gr
import torch

from predict import build_preprocessing, load_settings, predict

MODEL_DIR = Path(__file__).resolve().parent
TOP_K = 3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
config, class_names = load_settings(MODEL_DIR)
model = torch.jit.load(str(MODEL_DIR / "model_torchscript.pt"), map_location=device).eval()
preprocessing = build_preprocessing(config)


def classify(image):
    """Return a {class name: probability} dictionary for the uploaded image."""
    predictions = predict(image.convert("RGB"), model, preprocessing, class_names, device, TOP_K)
    return dict(predictions)


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Leaf image"),
    outputs=gr.Label(num_top_classes=TOP_K, label="Predictions"),
    title="Plant Disease Classifier",
    description="Upload a photo of a single leaf to see the most likely diseases.",
)

if __name__ == "__main__":
    demo.launch()
