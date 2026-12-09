import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow.keras.models import load_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "saved_models_(improved_experiments)"
    / "best_fashion_mnist_model.keras"
)
METRICS_PATH = Path(__file__).resolve().parent / "static" / "model_metrics.json"

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
ALLOWED_IMAGE_FORMATS = {"JPEG": "jpeg", "PNG": "png", "WEBP": "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

model = load_model(MODEL_PATH, compile=False)
MODEL_METRICS = (
    json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if METRICS_PATH.is_file()
    else {}
)


def prepare_image(image_bytes: bytes) -> tuple[np.ndarray, str]:
    try:
        with Image.open(io.BytesIO(image_bytes)) as uploaded_image:
            image_format = uploaded_image.format
            if image_format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Please upload a PNG, JPG, or WEBP image.")

            grayscale = ImageOps.exif_transpose(uploaded_image).convert("L")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("The uploaded file is not a valid image.") from error

    pixels = np.asarray(grayscale, dtype=np.uint8)
    border = np.concatenate(
        (pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1])
    )
    if np.median(border) > 127:
        grayscale = ImageOps.invert(grayscale)

    model_image = ImageOps.pad(
        grayscale,
        (28, 28),
        method=Image.Resampling.LANCZOS,
        color=0,
    )
    model_input = np.asarray(model_image, dtype=np.float32) / 255.0
    model_input = model_input.reshape(1, 28, 28, 1)

    preview_buffer = io.BytesIO()
    model_image.resize((224, 224), Image.Resampling.NEAREST).save(
        preview_buffer, format="PNG"
    )
    preview = base64.b64encode(preview_buffer.getvalue()).decode("ascii")
    return model_input, preview


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html", metrics=MODEL_METRICS)

    is_ajax_request = request.headers.get("X-Requested-With") == "XMLHttpRequest"
    uploaded_file = request.files.get("image")
    if uploaded_file is None or not uploaded_file.filename:
        if is_ajax_request:
            return jsonify(error="Choose an image to get a prediction."), 400
        return render_template(
            "index.html",
            error="Choose an image to get a prediction.",
            metrics=MODEL_METRICS,
        ), 400

    image_bytes = uploaded_file.read()
    if not image_bytes:
        if is_ajax_request:
            return jsonify(error="The uploaded file is empty."), 400
        return render_template(
            "index.html", error="The uploaded file is empty.", metrics=MODEL_METRICS
        ), 400

    try:
        model_input, processed_preview = prepare_image(image_bytes)
    except ValueError as error:
        if is_ajax_request:
            return jsonify(error=str(error)), 400
        return render_template(
            "index.html", error=str(error), metrics=MODEL_METRICS
        ), 400

    t0 = time.perf_counter()
    scores = model.predict(model_input, verbose=0)[0]
    inference_ms = round((time.perf_counter() - t0) * 1000, 1)
    if scores.shape != (len(CLASS_NAMES),):
        raise RuntimeError(
            f"Expected {len(CLASS_NAMES)} class scores, got shape {scores.shape}."
        )

    ranked_indices = np.argsort(scores)[::-1]
    predictions = [
        {
            "name": CLASS_NAMES[int(class_index)],
            "confidence": float(scores[class_index]) * 100,
        }
        for class_index in ranked_indices
    ]
    if is_ajax_request:
        return jsonify(
            predictions=predictions,
            processed_preview=processed_preview,
            inference_ms=inference_ms,
        )

    return render_template(
        "index.html",
        predictions=predictions,
        processed_preview=processed_preview,
        inference_ms=inference_ms,
        metrics=MODEL_METRICS,
    )


@app.errorhandler(413)
def file_too_large(_error):
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify(error="That image is too large. Choose a file under 8 MB."), 413
    return render_template(
        "index.html",
        error="That image is too large. Choose a file under 8 MB.",
        metrics=MODEL_METRICS,
    ), 413


if __name__ == "__main__":
    app.run(debug=False)
