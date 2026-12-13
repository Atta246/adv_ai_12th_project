# Fashion-MNIST Image Classification Project

A deep learning project for Fashion-MNIST image classification, using one selected residual CNN and a local web application.

## 🎯 Project Overview

This project includes a reproducible train/validation split, training-only augmentation, one selected residual CNN, final held-out evaluation, and a Flask prediction interface.

## ✨ Features

- **Single Selected Model** — 28×28 residual CNN with AdamW and cosine learning-rate decay
- **Reproducible Training** — Stratified train/validation split, mild training-only augmentation, and early stopping
- **Held-Out Evaluation** — Accuracy and per-class precision, recall, and F1-score
- **Web Application** — Flask REST API for real-time image prediction

## 📁 Project Structure

```
advai_project/
├── notebooks/
│   └── fashion_mnist_improved_experiments.ipynb  # Train and evaluate the selected model
├── src/
│   ├── app.py                               # Flask web application
│   ├── requirements.txt                     # Python dependencies
│   └── README.md                            # src-specific documentation
├── models/
│   └── best_fashion_mnist_model.keras      # Single retained trained model
└── .venv/                                   # Python virtual environment
```

## 🔧 Installation

### Prerequisites

- Python 3.13 or higher
- pip (Python package manager)
- TensorFlow 2.16+ with GPU support (optional but recommended)

### Setup

1. **Clone or download this project**

2. **Create a virtual environment** (recommended):

```bash
python -m venv .venv
source .venv/bin/activate  # On Linux/Mac
# or
.\.venv\Scripts\Activate.ps1  # On Windows
```

3. **Install dependencies**:

```bash
pip install -r src/requirements.txt
```

The required packages are:
- `Flask>=3.0,<4.0` — Web framework
- `Pillow>=10.0` — Image processing
- `numpy>=1.26` — Numerical computing
- `tensorflow>=2.16` — Deep learning framework

## 🚀 Usage

### Running the Notebooks

1. **Open Jupyter** (or your preferred notebook environment):

```bash
python -m ipykernel install --user --name="advai-project" --display-name "Fashion MNIST"
jupyter notebook  # or jupyter lab
```

2. **Train and evaluate the selected model**:

Open `notebooks/fashion_mnist_improved_experiments.ipynb` and run the cells in order. It trains only the retained Residual CNN, saves `models/best_fashion_mnist_model.keras`, then evaluates the untouched test set.

### Running the Web Application

1. **Activate your virtual environment**

```bash
source .venv/bin/activate  # On Linux/Mac
# or
.\.venv\Scripts\Activate.ps1  # On Windows
```

2. **Start the Flask server**:

```bash
cd src
python app.py
```

3. **Open in your browser**:

Navigate to `http://127.0.0.1:5000` in your web browser.

The web application will:
- Load the trained `best_fashion_mnist_model.keras` model
- Accept PNG, JPG, and WEBP images (max 8 MB)
- Convert images to grayscale
- Pad to 28×28 pixels
- Invert bright backgrounds to match training data
- Show predictions with confidence percentages for all 10 clothing classes

### Example Usage (Command Line)

The web app can also be used as an API:

```bash
# Upload an image
curl -X POST -F "image=@path/to/your/image.jpg" http://127.0.0.1:5000/

# Or upload via AJAX for JS applications
```

## 📊 Dataset Details

Fashion-MNIST is a dataset of 70,000 grayscale images (28×28 pixels):
- **60,000 training images** + **10,000 test images**
- **10 clothing categories**:
  1. T-shirt/top
  2. Trouser
  3. Pullover
  4. Dress
  5. Coat
  6. Sandal
  7. Shirt
  8. Sneaker
  9. Bag
  10. Ankle boot

All classes are evenly distributed (6,000 training + 1,000 test per class).

## 🤖 Selected Model

The project keeps one 28×28 ResNet-inspired CNN:
- A stride-1 3×3 stem preserves the input resolution.
- Residual stages use 48, 96, and 192 filters with global average pooling.
- Mild augmentation is applied only during training.
- AdamW, cosine learning-rate decay, and early stopping guide training.

The current saved model's recorded held-out test accuracy is **94.07%** (1,566,586 parameters). Retraining may produce slightly different metrics across TensorFlow versions and hardware.

## 📦 Output Files

After running the notebooks, the deployable model is stored at:

- `models/best_fashion_mnist_model.keras`

## ⚠️ Important Notes

### Using the Web Application

- Use single, centered garments on plain backgrounds for best results
- Predictions on ordinary photographs may be less reliable due to the model being trained on small grayscale Fashion-MNIST images
- Upload PNG, JPG, or WEBP formats under 8 MB
- Bright backgrounds are automatically inverted to match training data

### Web Application Setup (Windows)

```powershell
cd C:\Users\ahmed\Desktop\advai_project
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r src\requirements.txt
python src\app.py
```

Then open `http://127.0.0.1:5000` in your browser.

## 🔄 Model Selection Process

Training uses only the training and validation splits, with early stopping restoring the best validation weights. The untouched test set is used only for the final evaluation.

## 📝 Requirements

See `src/requirements.txt` for detailed package dependencies.

## 📄 License

This project is for educational purposes. The Fashion-MNIST dataset itself is available under the CC0 license.

## 🤝 Contributing

This is a learning project demonstrating a complete machine learning workflow. Feel free to explore different architectures, augmentations, and training strategies.

## 📧 Contact

For questions or feedback, please refer to the project documentation.

---

**Note:** This project was created as a demonstration of deep learning best practices, including reproducible experimentation, controlled data splits, comprehensive evaluation, and deployable model serving. 🤖 Generated with [Claude Code](https://claude.com/claude-code)
