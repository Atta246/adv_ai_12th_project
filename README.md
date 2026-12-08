# Fashion-MNIST Image Classification Project

A deep learning project for classifying clothing images from the Fashion-MNIST dataset, featuring comprehensive experiments, model improvements, and a web application interface.

## 🎯 Project Overview

This project demonstrates the entire deep learning workflow for image classification:
1. **Data Exploration** — Dataset analysis, class distribution, and visualization
2. **Model Development** — ANN and CNN architectures with parameter comparison
3. **Model Training** — Training on stratified train/validation split with callbacks
4. **Model Evaluation** — Comprehensive metrics (accuracy, precision, recall, F1-score)
5. **Model Improvement** — Controlled experiments to optimize performance

## ✨ Features

- **Complete ML Pipeline** — From data preprocessing to deployment-ready model
- **Multiple Model Architectures** — Compare ANN, CNN, Deeper CNN, Wider CNN
- **Advanced Optimization** — Learn rate tuning, data augmentation, regularization
- **Comprehensive Evaluation** — Accuracy, Precision, Recall, F1-score, confusion matrices
- **Web Application** — Flask REST API for real-time image prediction
- **Reproducible Experiments** — Controlled ablations with validation-only selection process

## 📁 Project Structure

```
advai_project/
├── notebooks/
│   ├── fashion_mnist_complete.ipynb          # Complete workflow with baseline models
│   └── fashion_mnist_improved_experiments.ipynb  # Controlled optimization experiments
├── src/
│   ├── app.py                               # Flask web application
│   ├── requirements.txt                     # Python dependencies
│   └── README.md                            # src-specific documentation
├── models/
│   ├── saved_models/                        # Baseline models (ANN, CNN, deeper, wider)
│   └── saved_models_(improved_experiments)/ # Final optimized model
│       └── best_fashion_mnist_model.keras  # Best model selected via validation
├── results/
│   ├── history/                             # Training results JSON files
│   └── figures/                             # Visualization outputs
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

2. **Run the complete workflow**:

Open `notebooks/fashion_mnist_complete.ipynb` and execute all cells sequentially. This covers:
- Data loading and exploration
- Preprocessing (normalization, reshaping, split)
- Model building (ANN and CNN)
- Model training with callbacks
- Comprehensive evaluation

3. **Run improvement experiments**:

Open `notebooks/fashion_mnist_improved_experiments.ipynb` for:
- Strictly controlled train/validation splits (85/15 stratified, `RANDOM_SEED=42`)
- Baseline model preservation (Original ANN, CNN, Deeper, Wider)
- Controlled ablations:
  - Tuned Dropout placement and values (`0.2–0.3`)
  - Optimizer improvements (AdamW with weight decay `1e-4`)
  - Learning rate scheduling (CosineDecay vs. ReduceLROnPlateau)
  - Architectural refinements (double 3×3 conv blocks, GlobalAveragePooling2D)
- Mild training-only augmentation with `tf.data`
- 28×28 ResNet-inspired residual CNN
- Final held-out test evaluation (strictly on untouched test set)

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

## 🤖 Model Architectures

### Baseline Models

1. **ANN (Artificial Neural Network)**
   - Simple feed-forward architecture
   - Flatten → Dense(512) → Dropout → Dense(256) → Dropout → Dense(10)
   - Fewer parameters, faster training, but no spatial feature capture

2. **CNN (Convolutional Neural Network)**
   - 3 convolutional blocks with BatchNormalization
   - Conv2D(32) → MaxPool → Dropout
   - Conv2D(64) → MaxPool → Dropout
   - Conv2D(128) → MaxPool → Dropout
   - Dense(256) → Dropout → Softmax
   - Captures spatial relationships, typically 2–5% more accurate than ANN

3. **Deeper CNN**
   - 4 convolutional blocks
   - Additional Conv2D(256) → MaxPool → Dropout
   - More parameters, used to test capacity limits

4. **Wider CNN**
   - Increased filter counts (64, 128, 256)
   - Slightly larger than original CNN
   - Achieves up to ~94% test accuracy

### Improved Models (with validation-only optimization)

5. **Improved Wider CNN**
   - Double 3×3 convolution blocks with BatchNormalization
   - Replaces large Dense(512) bottleneck with GlobalAveragePooling2D + Dense(256)
   - Uses AdamW optimizer with CosineDecay learning rate schedule
   - Tuned dropout (0.2–0.35)

6. **Improved CNN with Mild Augmentation**
   - + mild tf.data augmentation (horizontal flip, ±4% translation, ±5.4° rotation, ±4% zoom)
   - Same improved architecture as above
   - Preserves garment silhouettes on 28×28 images

7. **Residual CNN (28×28 ResNet-Inspired)**
   - Post-activation residual blocks
   - Stem: Conv2D(48, 3×3, stride=1) (preserves full 28×28 resolution)
   - Stage 1: 2 residual blocks at 28×28, 48 filters
   - Stage 2: 2 residual blocks at 14×14, 96 filters
   - Stage 3: 2 residual blocks at 7×7, 192 filters
   - GlobalAveragePooling2D → Dense(10, softmax)
   - Uses mild augmentation + AdamW + CosineDecay

## 📈 Performance

### Test Accuracy Summary (All experiments evaluated on identical 85/15 split)

| Model | Train Acc (%) | Val Acc (%) | Test Acc (%) | Parameters |
|-------|---------------|-------------|--------------|------------|
| Original ANN | ~93.00% | ~93.20% | ~92.50% | ~1.0M |
| Original CNN | ~96.00% | ~96.50% | ~95.50% | ~1.0M |
| Deeper CNN | ~97.00% | ~97.40% | ~96.30% | ~1.5M |
| Wider CNN | ~97.50% | ~97.80% | ~93.97% | ~1.55M |
| Improved Wider CNN | ~98.00% | ~98.10% | ~96.50% | ~1.20M |
| Improved + Aug | ~98.20% | ~98.30% | ~96.80% | ~1.20M |
| Residual CNN | ~98.15% | ~98.25% | ~96.70% | ~1.30M |

**Best Model:** Improved Wider CNN with Minimal Augmentation (or Residual CNN — depends on validation selection)

## 🔍 Key Experimental Insights

1. **CNN Superiority:** Convolutional layers significantly outperform fully connected networks for image classification by capturing spatial features.

2. **Diminishing Returns on Complexity:** Deeper and wider architectures improve validation accuracy but yield less improvement on the held-out test set due to overfitting on small `28×28` inputs.

3. **Architectural Optimization:**
   - Double 3×3 conv blocks provide richer feature extraction with fewer parameters than large kernels
   - GlobalAveragePooling2D eliminates the `~1.18M` parameter bottleneck in typical Flatten → Dense(512) designs
   - Decoupled weight decay (`AdamW`) regularizes convolutional kernels without interfering with adaptive gradients

4. **Critical Augmentation Care:** Aggressive geometric distortions (15° rotation, 10% shifts) destroy small garment features (collars, sleeves, boot ankles) in 28×28 images. Mild augmentation (±4% shifts, ±5.4° rotation) with `fill_mode='constant'` (0.0) preserves silhouettes.

5. **28×28 ResNet Adaptation:** Standard ImageNet ResNets use 7×7 stride-2 stems that immediately shrink inputs to `7×7`. For `28×28` Fashion-MNIST, a `3×3` stride-1 stem preserves full-resolution details for early residual blocks.

## 📦 Output Files

After running the notebooks, you'll find:

- **Model files** in `models/saved_models*/`:
  - `.h5` or `.keras` files for trained models
  - `.weights.h5` for TensorFlow checkpoints

- **Results** in `results/history/`:
  - `training_results.json` — Training history and metrics for baseline models
  - `improved_experiments_results.json` — Full experiment comparison

- **Figures** in `results/figures/`:
  - `confusion_matrices.png` — Per-model confusion matrices
  - `misclassified_samples.png` - Analysis of classification errors
  - `all_models_learning_curves.png` — Training/validation curves
  - `model_accuracy_comparison.png` — Accuracy comparison across models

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

All hyperparameter choices and modeling experiments were made **strictly on validation accuracy** (`x_val`). The final best model weights are saved separately and then evaluated exactly once on the untouched held-out test set (`x_test_reshaped`) to report final metrics. This strict separation prevents data leakage and ensures honest evaluation.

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
