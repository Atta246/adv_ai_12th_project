# Fashion-MNIST image predictor

This local Flask website loads the trained model from
`models/saved_models_(improved_experiments)/best_fashion_mnist_model.keras`.
It accepts PNG, JPG, and WEBP files up to 8 MB. Images are converted to
grayscale, padded to 28 × 28, normalized to 0–1, and passed to the classifier.
Bright-background images are inverted to better match the model's dark
Fashion-MNIST background.
After prediction, the uploaded image stays selected and the page displays
confidence percentages for all ten classes.

## Run on Windows

Open PowerShell in the project root and run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r src\requirements.txt
python src\app.py
```

Then open http://127.0.0.1:5000. Use a single, centered garment on a plain
background for the closest match to Fashion-MNIST. Predictions on ordinary
photographs may be less reliable because the model was trained on small,
grayscale dataset images.
