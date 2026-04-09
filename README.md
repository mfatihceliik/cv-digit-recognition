# 🧠 Intelligent CV Application — Handwritten Digit Recognition

An interactive Computer Vision application that classifies handwritten digits (0–9) in real-time using a custom **Attention-Enhanced CNN** built with PyTorch. Features **Grad-CAM** explainability heatmaps, **t-SNE** embedding visualizations, and a professional **Streamlit** web interface.

> **Course:** Building an Intelligent Application — Track 2: Computer Vision

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **Attention CNN** | Custom 3-block CNN with Squeeze-and-Excitation (SE) attention mechanism |
| **Grad-CAM** | Visual heatmaps showing which pixels the AI focuses on |
| **t-SNE Embeddings** | 2D clustering visualization of learned 128-D feature representations |
| **Interactive Canvas** | Draw digits directly in the browser for real-time prediction |
| **Image Upload** | Upload PNG/JPG images for classification |
| **Bounding-Box Centering** | Smart preprocessing that centers and scales user drawings |

---

## 📁 Project Structure

```
├── .streamlit/config.toml      # Streamlit theme configuration
├── data/
│   └── dataset.zip             # Compressed dataset (auto-extracted at runtime)
├── models/
│   ├── attention_cnn.py        # CNN + SE Attention Block architecture
│   └── attention_cnn_best.pth  # Trained model weights
├── utils/
│   ├── data_utils.py           # Dataset loading, augmentation pipeline
│   ├── training_utils.py       # Training/validation loop
│   └── vis_utils.py            # Grad-CAM and t-SNE implementations
├── app.py                      # Streamlit web application
├── train.py                    # Model training script
├── config.yaml                 # Centralized hyperparameters
├── requirements.txt            # Python dependencies
└── Project_Report.md           # Full project report
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA (recommended, but CPU works too)

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd <repo-name>
```

### 2. Create and Activate a Virtual Environment
```bash
# Create the virtual environment
python -m venv venv

# Activate it (Windows PowerShell)
venv\Scripts\activate

# Activate it (macOS/Linux)
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Note:** If you have an NVIDIA GPU and want GPU acceleration, install the CUDA version of PyTorch instead:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
> ```

### 4. Train the Model
```bash
python train.py
```
This will:
- Automatically extract `data/dataset.zip`
- Train the AttentionCNN for 15 epochs
- Save the best model to `models/attention_cnn_best.pth`
- Generate `training_metrics.png` and `data/val_embeddings.npz`

### 5. Launch the Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501` to interact with the application.

---

## 📊 Results

| Metric | Value |
|---|---|
| Validation Accuracy | **97.15%** |
| Validation Loss | < 0.11 |
| Number of Classes | 10 (digits 0–9) |
| Dataset Size | 21,555 images |

---

## 🛠️ Technologies Used

- **PyTorch** — Deep Learning framework
- **torchvision** — Data loading and augmentation
- **Streamlit** — Interactive web application
- **OpenCV** — Image preprocessing (Bounding-Box Centering)
- **scikit-learn** — t-SNE dimensionality reduction
- **Matplotlib** — Training metric visualization

---

## 📝 Report & Video

- **Full Report:** See [Project_Report.md](Project_Report.md)
- **Video Demo:** [Insert YouTube/Drive Link Here]
