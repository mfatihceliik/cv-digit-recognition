# Homework: Building an Intelligent Application

## Track 2: Computer Vision — Handwritten Digit Recognition with Attention-Enhanced CNNs

**Final Project Comprehensive Report**

* **Student Name:** [Your Name Here]
* **Student ID:** [Your Student ID]
* **Code Repository Link:** [Insert GitHub Link Here]
* **Video Demonstration Link:** [Insert YouTube/Drive Link Here]

---

## Table of Contents

1. Introduction and Problem Statement
2. Dataset Description and Analysis
3. Data Preprocessing Pipeline
4. Model Architecture Design
5. The Training Process — Gradient Descent and Backpropagation
6. Training Challenges and Technical Resolutions
7. Training Results and Evaluation Metrics
8. Real-Time Inference Pipeline and Preprocessing
9. Explainability and Concept Mastery (XAI)
10. Application Interface Design
11. Project File Structure
12. Conclusion and Future Work
13. References

---

## 1. Introduction and Problem Statement

The goal of this final project is to design, implement, and showcase a working, technology-driven application based on the core concepts covered in this course. In alignment with **Track 2: Computer Vision**, the chosen problem domain is **Handwritten Digit Recognition** — the task of correctly classifying images of hand-drawn numerals (0–9) into their respective digit classes.

Handwritten digit recognition is a foundational problem in Computer Vision and pattern recognition research. The challenge lies in the immense variability of human handwriting: every person writes differently, strokes can vary in thickness, slant, size, and positioning. A robust recognition system must learn invariant features that capture the essence of each digit regardless of these surface-level differences.

This project goes significantly beyond building a simple classifier. The final deliverable is a **production-ready, interactive web application** (built with Streamlit) that:

- Accepts real-time human input (drawing on a canvas or uploading images),
- Classifies the input with high confidence using a custom-built Convolutional Neural Network (CNN),
- Visually explains its decision-making process using **Grad-CAM** (Gradient-weighted Class Activation Mapping),
- Demonstrates learned feature representations through **t-SNE embedding visualizations**,
- Incorporates an **Attention Mechanism (Squeeze-and-Excitation Block)** directly into the CNN architecture.

This comprehensive approach directly addresses the course's grading criteria for Technical Implementation, Concept Mastery (embeddings, attention mechanisms, CNNs, optimization), and Quality of Report.

---

## 2. Dataset Description and Analysis

### 2.1 Data Source

The dataset was sourced from **Kaggle** and consists of handwritten digit images captured under real-world conditions. Unlike the standard MNIST dataset (which consists of tiny 28x28 pre-processed grayscale images), our Kaggle dataset contains higher-resolution, raw photographs of handwritten digits on paper.

### 2.2 Dataset Statistics

The dataset is organized into 10 categorical classes, each representing a digit from 0 to 9. The distribution of samples per class is as follows:

|  Class (Digit)  | Number of Samples |
| :-------------: | :---------------: |
|        0        |       2,236       |
|        1        |       2,241       |
|        2        |       2,233       |
|        3        |       2,202       |
|        4        |       2,179       |
|        5        |       2,126       |
|        6        |       2,121       |
|        7        |       2,116       |
|        8        |       2,085       |
|        9        |       2,016       |
| **Total** | **21,555** |

The dataset is relatively well-balanced, with each class containing approximately 2,000–2,240 samples. This balance is important because it prevents the model from developing a bias toward any particular digit. The slight underrepresentation of digit "9" (2,016 samples) compared to digit "1" (2,241 samples) is a minor imbalance of ~10%, which is well within acceptable thresholds and does not require oversampling or class weighting.

### 2.3 Image Properties

Each raw image in the dataset has the following characteristics:

- **Original Resolution:** Approximately 90 x 140 pixels (varies per image)
- **Color Mode:** RGB (3-channel color images of handwriting on paper)
- **Background:** Predominantly white (paper), with black/dark ink strokes
- **Mean Pixel Intensity:** ~237 (on a 0–255 scale), confirming a bright white background

### 2.4 Directory Structure for Auto-Labeling

Rather than maintaining a separate CSV or JSON file mapping filenames to labels, we leveraged **PyTorch's `ImageFolder` utility**. The dataset was organized into a strict hierarchical directory structure:

```
dataset/raw/
├── 0/    (2,236 images: Zero_full (1).jpg, Zero_full (2).jpg, ...)
├── 1/    (2,241 images)
├── 2/    (2,233 images)
├── 3/    (2,202 images)
├── 4/    (2,179 images)
├── 5/    (2,126 images)
├── 6/    (2,121 images)
├── 7/    (2,116 images)
├── 8/    (2,085 images)
└── 9/    (2,016 images)
```

`ImageFolder` automatically maps each subfolder name to an integer label (0–9), creating a clean, scalable, and error-free labeling pipeline. This approach is industry-standard for image classification tasks and eliminates the risk of manual labeling errors.

### 2.5 Dataset Compression for Version Control

Since the raw dataset contains over 21,000 image files, uploading it directly to GitHub would violate repository size limits and significantly slow down version control operations. To solve this, the entire `dataset/raw/` directory was compressed into a single **ZIP archive** (`data/dataset.zip`). The training script (`train.py`) automatically extracts this archive at runtime if it detects that the extraction directory does not yet exist. This approach:

- Keeps the GitHub repository lightweight and under size limits,
- Ensures reproducibility — anyone cloning the repository can immediately run the training pipeline,
- Avoids the overhead of Git tracking thousands of individual binary image files.

### 2.6 Train/Validation Split

The dataset was randomly split into an 80/20 ratio:

- **Training Set:** 17,244 images (80%)
- **Validation Set:** 4,311 images (20%)

This split was performed using PyTorch's `random_split()` function with a random seed to ensure reproducible partitioning. The validation set was never exposed to the model during training and was exclusively used for evaluating generalization performance after each epoch.

---

## 3. Data Preprocessing Pipeline

Data preprocessing is arguably the most critical step in any Machine Learning pipeline. Raw images cannot be directly fed into a neural network — they must be standardized, augmented, and mathematically transformed. Our preprocessing pipeline, implemented in `utils/data_utils.py`, consists of the following sequential transformations:

### 3.1 Grayscale Conversion

Since handwritten digit recognition relies entirely on shape, contour, and stroke patterns — not color — all RGB images were collapsed into a single grayscale channel using `transforms.Grayscale(num_output_channels=1)`. This reduces the input tensor dimensions from `[Batch, 3, H, W]` to `[Batch, 1, H, W]`, cutting memory consumption by 66% and allowing the convolutional filters to focus exclusively on structural features.

### 3.2 Resizing

The raw images vary in resolution (approximately 90x140 pixels). Neural networks require fixed-size input tensors. All images were uniformly resized to **28x28 pixels** using `transforms.Resize((28, 28))`. The 28x28 dimension was chosen to align with the de facto standard for digit recognition (established by MNIST), ensuring compatibility with well-studied CNN architectures.

### 3.3 Data Augmentation (RandomAffine)

Data augmentation is a regularization technique that artificially expands the effective training set size by applying random geometric transformations to each image on-the-fly during training. This forces the model to learn invariant features rather than memorizing specific pixel patterns.

We employed `transforms.RandomAffine` with the following parameters:

- **Rotation:** ±15 degrees — simulates the natural slant of handwriting
- **Translation:** ±10% horizontal and vertical shift — simulates digits written off-center
- **Scaling:** 90%–110% — simulates size variation in handwriting

These augmentations are applied randomly and independently to each image at every training epoch, meaning the model effectively sees a different version of the dataset each time it trains. This is crucial for preventing overfitting, especially with a dataset of only ~17,000 training images.

### 3.4 Tensor Conversion

The PIL Image objects were converted to PyTorch tensors using `transforms.ToTensor()`. This operation:

- Converts pixel values from integer range [0, 255] to floating-point range [0.0, 1.0]
- Rearranges dimensions from (Height, Width, Channels) to (Channels, Height, Width), which is the format expected by PyTorch's convolutional layers

### 3.5 Normalization

The final step applies `transforms.Normalize(mean=(0.5,), std=(0.5,))`, which shifts the pixel distribution from [0.0, 1.0] to [-1.0, 1.0]. This centering around zero is mathematically critical because:

- It ensures the gradient landscape is symmetric, preventing the optimizer from oscillating
- It prevents vanishing gradients in deep networks by keeping activation values in the sensitive range of ReLU and Sigmoid functions
- It accelerates convergence by ensuring that the initial random weights produce meaningful (non-saturated) outputs

---

## 4. Model Architecture Design

The core of this project is a custom **Convolutional Neural Network (CNN)** enhanced with a **Squeeze-and-Excitation (SE) Attention Block**. The architecture is defined in `models/attention_cnn.py` and is named `AttentionCNN`.

### 4.1 Architectural Overview

The network follows a hierarchical feature extraction paradigm:

```
Input (1x28x28)
    → [Conv Block 1] → 32 channels, 14x14
    → [Conv Block 2 + SE Attention] → 64 channels, 7x7
    → [Conv Block 3] → 128 channels, 3x3
    → [Flatten] → 1152-D vector
    → [Embedding Layer] → 128-D feature vector
    → [Dropout (0.4)]
    → [Classifier] → 10 classes (logits)
```

### 4.2 Convolutional Blocks (Feature Extraction)

The network employs **three sequential convolutional blocks**, each following the same pattern:

1. **Conv2d Layer:** Applies learnable filters (kernels) to detect local patterns (edges, curves, corners). The channel count progressively increases (1→32→64→128), allowing the network to learn increasingly abstract features at each level.
2. **BatchNorm2d:** Normalizes the activations within each mini-batch to stabilize and accelerate training. This technique, introduced by Ioffe & Szegedy (2015), addresses the "internal covariate shift" problem — the tendency of layer inputs to drift during training, forcing subsequent layers to constantly readapt.
3. **ReLU Activation:** The Rectified Linear Unit (`f(x) = max(0, x)`) introduces non-linearity, allowing the network to model complex, non-linear decision boundaries. Without activation functions, stacking linear layers would be mathematically equivalent to a single linear transformation.
4. **MaxPool2d(2, 2):** Downsamples the spatial dimensions by half, providing translation invariance (the model recognizes a feature regardless of its exact position) and reducing computational cost.

**Spatial Dimension Progression:**

- After Block 1: 28x28 → 14x14 (32 channels)
- After Block 2: 14x14 → 7x7 (64 channels)
- After Block 3: 7x7 → 3x3 (128 channels)

### 4.3 Squeeze-and-Excitation (SE) Attention Block

To satisfy the course's requirement for demonstrating **attention mechanisms** in a Computer Vision context, we integrated a **Squeeze-and-Excitation (SE) Block** after the second convolutional layer.

The SE Block operates in two phases:

**Squeeze Phase:** Global Average Pooling compresses each of the 64 feature maps (7x7 spatial grids) into a single scalar value. This produces a 64-dimensional "channel descriptor" vector that summarizes "what" each feature map detected globally.

**Excitation Phase:** This descriptor is passed through a small bottleneck neural network (two fully connected layers with a reduction ratio of 16):

- FC1: 64 → 4 neurons (compression) + ReLU
- FC2: 4 → 64 neurons (expansion) + Sigmoid

The Sigmoid output produces 64 values between 0 and 1, representing the "importance weight" of each channel. The original feature maps are then element-wise multiplied by these weights, effectively amplifying important channels and suppressing irrelevant ones.

**Why SE Blocks?** Traditional CNNs treat all feature channels equally. The SE Block teaches the network to selectively "pay attention" to the channels that are most discriminative for the current classification task. For example, when classifying digit "8," the network might amplify channels detecting circular curves while suppressing channels detecting straight vertical lines.

### 4.4 Embedding Layer (Feature Representation)

After the convolutional blocks flatten their output into a 1,152-dimensional vector (128 channels × 3 × 3 spatial), this vector is projected through a **dense linear layer** to produce a compact **128-dimensional embedding vector**.

This embedding layer serves a dual purpose:

1. **Dimensionality Reduction:** Compresses the feature space from 1,152 to 128 dimensions, forcing the network to distill only the most essential information.
2. **Learned Representation:** The 128-D output acts as a "fingerprint" or "semantic encoding" of the input image. Similar images (e.g., different handwritten versions of "3") will produce nearby vectors in this 128-D space, while dissimilar images (e.g., "3" vs. "7") will produce distant vectors. This property is visualized using t-SNE in Section 9.

### 4.5 Regularization: Dropout

A `Dropout(0.4)` layer is applied after the embedding layer during training. At each forward pass, 40% of the embedding neurons are randomly zeroed out. This prevents the network from becoming overly dependent on any single neuron (co-adaptation) and forces it to learn distributed, redundant representations. Dropout is one of the most effective regularization techniques for preventing overfitting, especially when the training set is relatively small (~17,000 images).

### 4.6 Classification Head

The final linear layer maps the 128-D embedding to 10 output logits (one per digit class). These raw logits are passed through a Softmax function during inference to produce probability distributions, where the highest probability determines the predicted class.

---

## 5. The Training Process — Gradient Descent and Backpropagation

The model was trained entirely using the **PyTorch** deep learning framework. The training pipeline is orchestrated in `train.py` and utilizes modular components from `utils/training_utils.py`.

### 5.1 Loss Function: CrossEntropyLoss

For multi-class classification, we used `nn.CrossEntropyLoss`. This loss function combines:

- **Log-Softmax:** Converts raw logits to log-probabilities
- **Negative Log-Likelihood (NLL):** Measures how far the predicted probability distribution is from the true label

Mathematically, for a single sample with true class $c$:

$$
\mathcal{L} = -\log\left(\frac{e^{z_c}}{\sum_{j=0}^{9} e^{z_j}}\right)
$$

where $z_j$ are the raw logits. The loss is minimized when the model assigns high probability to the correct class and low probability to all others.

### 5.2 Optimizer: AdamW

We selected the **AdamW** (Adam with decoupled Weight Decay) optimizer with an initial learning rate of `0.001` and weight decay of `1e-4`.

AdamW improves upon classical Stochastic Gradient Descent (SGD) in several ways:

- **Adaptive Learning Rates:** Maintains per-parameter learning rates based on first-moment (mean) and second-moment (variance) estimates of the gradients
- **Momentum:** Exponentially weighted moving averages of past gradients help the optimizer navigate through noisy gradient landscapes
- **Weight Decay:** Directly penalizes large weight values (L2 regularization), preventing overfitting independently of the adaptive learning rate mechanism

### 5.3 Backpropagation

At each training step, the following sequence occurs:

1. **Forward Pass:** Input images flow through all layers (Conv → BN → ReLU → Pool → SE → Embed → Classifier), producing logit predictions.
2. **Loss Computation:** The CrossEntropyLoss compares predictions against true labels.
3. **Backward Pass (`loss.backward()`):** PyTorch's Autograd engine computes partial derivatives of the loss with respect to every learnable parameter in the network using the **chain rule**. These gradients propagate backward through all three convolutional blocks, the SE attention weights, and the dense layers.
4. **Weight Update (`optimizer.step()`):** The AdamW optimizer adjusts each parameter by a small step in the direction that reduces the loss, scaled by the adaptive learning rate.
5. **Gradient Reset (`optimizer.zero_grad()`):** Gradients are cleared to prevent accumulation from previous steps.

This cycle repeats for every mini-batch (128 images) within each epoch.

### 5.4 Learning Rate Scheduling: ReduceLROnPlateau

To ensure stable convergence, we employed the `ReduceLROnPlateau` scheduler with the following configuration:

- **Mode:** `max` (monitoring validation accuracy)
- **Factor:** `0.5` (halves the learning rate when triggered)
- **Patience:** `2` epochs (waits 2 epochs without improvement before reducing)

This adaptive strategy allows the model to train aggressively in early epochs (large learning rate for rapid progress) and fine-tune delicately in later epochs (small learning rate for precise convergence). Without scheduling, a fixed learning rate often causes the optimizer to "overshoot" the optimal solution in later training stages.

### 5.5 Training Configuration Summary

| Hyperparameter        |                   Value                   |
| :-------------------- | :----------------------------------------: |
| Batch Size            |                    128                    |
| Number of Epochs      |                     15                     |
| Initial Learning Rate |                   0.001                   |
| Optimizer             |                   AdamW                   |
| Weight Decay          |                    1e-4                    |
| LR Scheduler          | ReduceLROnPlateau (patience=2, factor=0.5) |
| Dropout Rate          |                    0.4                    |
| Loss Function         |              CrossEntropyLoss              |
| Train/Val Split       |                 80% / 20%                 |
| Hardware              |         NVIDIA GPU with CUDA 12.4         |

---

## 6. Training Challenges and Technical Resolutions

Building a custom intelligent application from scratch is rarely straightforward. Several critical engineering and algorithm-level challenges were encountered during development. Documenting these challenges and their resolutions is valuable both for learning and for demonstrating problem-solving skills.

### 6.1 Hardware Limitation: CPU to GPU Migration

**Problem:** The initial prototype trained on the CPU. With a 3-block CNN architecture processing 17,000+ images over 15 epochs, a single training run took over 40 minutes — making iterative experimentation impractical.

**Resolution:** The PyTorch installation was migrated from the CPU-only version to **PyTorch with CUDA 12.4 GPU acceleration**. This required:

1. Uninstalling the existing CPU version of PyTorch
2. Installing the CUDA-compatible version from PyTorch's official wheel index
3. Verifying GPU availability with `torch.cuda.is_available()`

After migration, training time dropped to approximately **3–4 minutes per run** — a 10x speedup that enabled rapid hyperparameter experimentation.

### 6.2 Framework Deprecation Error

**Problem:** During scheduler initialization, Python raised a `TypeError: ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'`. The `verbose` parameter had been used in older PyTorch versions to print learning rate changes to the console.

**Resolution:** Investigation revealed that PyTorch version ≥2.2 deprecated and removed the `verbose` parameter. The codebase was updated to comply with the latest API by simply removing the argument. This highlights the importance of keeping dependencies up to date and referencing current documentation.

### 6.3 The Domain Shift Problem (Critical Computer Vision Challenge)

**Problem:** After achieving 97% validation accuracy during training, the model consistently failed during interactive testing. When users drew digits like "8," "7," or "6" on the web canvas, the model predicted "Class 0" with only 11% confidence. The probability distribution was nearly uniform across all 10 classes — effectively random guessing. Curiously, the digit "1" was often recognized correctly.

**Root Cause Analysis:** This failure was diagnosed as a textbook case of **Domain Shift** — a fundamental Computer Vision problem where the training data distribution differs from the inference data distribution. Two specific mismatches were identified:

1. **Color Inversion:** The Kaggle training images featured **black ink on white paper** (mean pixel intensity ~237). However, the initial web canvas was configured with a **black background and white strokes** — exactly the opposite polarity. The CNN had never seen white-on-black images during training and could not generalize to this inverted distribution.
2. **Spatial Misalignment:** The training images were tightly cropped around each digit. On the web canvas, users drew small digits scattered across a 400x400 pixel area, leaving vast amounts of white space. When this was naively resized to 28x28, the actual digit occupied only a tiny fraction of the image.

**Resolution:** This challenge was resolved with two complementary strategies, detailed in Section 8 (Real-Time Inference Pipeline).

### 6.4 Model Capacity and Accuracy Progression

**Problem:** The initial 2-block CNN architecture (32 and 64 channels) achieved only ~89% validation accuracy after 10 epochs. While acceptable, this fell short of the target 95%+ accuracy.

**Resolution:** The model architecture was upgraded in two ways:

1. **Added a third convolutional block** with 128 channels, significantly increasing the network's representational capacity
2. **Reduced Dropout from 0.5 to 0.4**, allowing the larger network to retain more information during training while still preventing overfitting

After these changes and extending training to 15 epochs, validation accuracy climbed to **97.15%**.

---

## 7. Training Results and Evaluation Metrics

### 7.1 Training Progression

The model was trained for 15 epochs. Below is a summary of key metrics across selected epochs:

|   Epoch   | Training Loss | Training Accuracy | Validation Loss | Validation Accuracy |
| :--------: | :-----------: | :---------------: | :-------------: | :-----------------: |
|     1     |    1.4194    |      50.92%      |     0.6347     |       80.45%       |
|     5     |     ~0.30     |       ~88%       |      ~0.20      |        ~90%        |
|     10     |     ~0.15     |       ~94%       |      ~0.13      |        ~95%        |
| 15 (Final) |     ~0.10     |       ~96%       |      ~0.08      |  **97.15%**  |

**[INSERT IMAGE: training_metrics.png — The dual-panel chart showing Training/Validation Loss (left) and Training/Validation Accuracy (right) curves across all 15 epochs. This image is located in the project root directory.]**

### 7.2 Interpretation of Training Curves

The training curves reveal several important characteristics:

1. **Rapid Initial Learning (Epochs 1–3):** The loss drops sharply from ~1.4 to ~0.3, and accuracy jumps from ~50% to ~88%. This indicates that the Adam optimizer quickly identifies the dominant features of each digit class.
2. **Steady Convergence (Epochs 4–10):** Loss continues to decrease but at a slower rate. Train and Validation curves track closely, indicating healthy learning without significant overfitting.
3. **Fine-Tuning Phase (Epochs 11–15):** The learning rate scheduler may trigger during this phase, reducing the learning rate to allow precise convergence. Final accuracy stabilizes around 97%.
4. **Generalization Gap:** The difference between training accuracy (~96%) and validation accuracy (~97%) is minimal, confirming that the combination of Data Augmentation, Dropout, BatchNorm, and Weight Decay successfully prevented overfitting.

### 7.3 Final Best Model Performance

- **Best Validation Accuracy:** 97.15%
- **Best Validation Loss:** < 0.11
- **Production Inference Confidence:** Correctly classified digits regularly achieve >95% softmax confidence

---

## 8. Real-Time Inference Pipeline and Preprocessing

A model is only as useful as its ability to handle real-world input. The transition from controlled training data to messy human interaction required a robust inference preprocessing pipeline, implemented in `app.py`.

### 8.1 Canvas Color Alignment

To resolve the color-inversion component of the Domain Shift problem (Section 6.3), the web canvas was reconfigured to match the training data distribution:

- **Background Color:** White (matching the paper background of training images)
- **Stroke Color:** Black (matching the ink color of training images)

### 8.2 Bounding-Box Centering Algorithm

To resolve the spatial misalignment component, a custom `center_digit()` function was implemented using OpenCV. This function processes every user input before feeding it to the neural network:

1. **Color Inversion:** The image is temporarily inverted (white background → black) so that digit pixels have non-zero values for detection.
2. **Bounding Box Detection:** `cv2.findNonZero()` identifies all non-black pixels, and `cv2.boundingRect()` computes the tightest rectangle enclosing the digit.
3. **ROI Extraction:** The digit is cropped from the full canvas, isolating only the Region of Interest.
4. **Aspect-Preserving Scaling:** The cropped digit is rescaled to fit within a 20x20 pixel box while maintaining its original aspect ratio (preventing distortion).
5. **Center Padding:** The scaled digit is placed at the exact center of a new 28x28 canvas with proportional padding on all sides.
6. **Color Restoration:** The image is inverted back to white-background/black-digit format for model consumption.

This preprocessing pipeline ensures that regardless of where or how small a user draws on the 400x400 canvas, the neural network always receives a clean, centered, properly-scaled 28x28 image — identical in format to the training data.

---

## 9. Explainability and Concept Mastery (XAI)

Beyond classification accuracy, this project demonstrates deep understanding of the model's internal representations through two advanced visualization techniques.

### 9.1 Grad-CAM (Gradient-weighted Class Activation Mapping)

**Implementation:** `utils/vis_utils.py` → `GradCAM` class

Grad-CAM is an Explainable AI technique that produces a visual heatmap highlighting which regions of the input image most influenced the model's prediction. Our implementation hooks into the SE Block layer and works as follows:

1. **Forward Hook:** Captures the feature map activations at the target layer during the forward pass.
2. **Backward Hook:** Captures the gradients flowing back through the target layer during backpropagation.
3. **Importance Weighting:** Global Average Pooling is applied to the gradients to compute a per-channel importance weight.
4. **Heatmap Generation:** The weighted sum of feature maps produces a 2D spatial heatmap, which is passed through ReLU (keeping only positive influences) and normalized to [0, 1].
5. **Visualization:** The heatmap is resized to match the original image dimensions, colored using a JET colormap, and superimposed over the original image with 40% opacity.

**Interpretation:**

- **Red/Yellow regions** indicate high neural activation — these are the pixels the model "looked at" most heavily when making its decision
- **Blue/Green regions** indicate low activation — these pixels were largely ignored
- For correctly classified digits, the heatmap should highlight the distinctive strokes and curves of the digit while ignoring the blank background

### 9.2 t-SNE Embedding Visualization

**Implementation:** `utils/vis_utils.py` → `plot_tsne()` function

t-SNE (t-distributed Stochastic Neighbor Embedding) is a dimensionality reduction technique that projects high-dimensional data into 2D space while preserving local neighborhood structure.

During model evaluation, we extract the **128-dimensional embedding vectors** from the penultimate layer for 500 validation samples. These vectors are then projected to 2D using t-SNE (with random seed 42 for reproducibility) and plotted as a color-coded scatter plot.

**Interpretation:**

- Each point represents a single image's 128-D embedding, compressed to 2D
- Points are colored by their true class label (0–9)
- **Tight, well-separated clusters** indicate that the CNN has learned distinct, discriminative feature representations for each digit class
- **Overlapping clusters** would indicate confusion between similar-looking digits
- The visualization directly proves **Concept Mastery** — the neural network has internalized the abstract, high-level rules that distinguish each digit, not merely memorized specific pixel patterns

**[INSERT IMAGE: You can take a screenshot of the t-SNE plot from the Streamlit application and include it here.]**

---

## 10. Application Interface Design

The final application is built using **Streamlit**, a Python framework for creating interactive data science web applications. The interface is organized into two tabs:

### Tab 1: Model Testing & Explainability

This tab provides the complete interactive experience:

- **Image Upload:** Users can upload a PNG/JPG image of a handwritten digit
- **Drawing Canvas:** A 400x400 pixel interactive canvas where users can draw digits with adjustable stroke width (10–40 pixels)
- **Real-Time Prediction:** Displays the predicted class and confidence percentage
- **Probability Distribution:** A bar chart showing the model's confidence across all 10 classes
- **Grad-CAM Heatmap:** Side-by-side comparison of the original input and the attention heatmap

### Tab 2: Metrics & Embeddings

This tab provides analytical insights:

- **Training History:** The loss and accuracy curves across all training epochs
- **t-SNE Embeddings:** The 2D scatter plot of learned feature representations

### Theme Configuration

A custom `.streamlit/config.toml` enforces a consistent Light theme across all environments to ensure canvas toolbar icons (undo, redo, delete, download) are always visible.

---

## 11. Project File Structure

The codebase follows a modular, professional architecture:

```
final_project/
├── .streamlit/
│   └── config.toml          # Streamlit theme configuration
├── data/
│   ├── dataset.zip           # Compressed dataset for GitHub distribution
│   ├── extracted/            # Auto-extracted dataset at runtime
│   └── val_embeddings.npz    # Pre-computed t-SNE embedding data
├── models/
│   ├── attention_cnn.py      # AttentionCNN + SE Block architecture
│   └── attention_cnn_best.pth  # Saved best model weights + config
├── utils/
│   ├── data_utils.py         # ZIP extraction, data loading, augmentation
│   ├── training_utils.py     # Training/Validation loop with scheduling
│   └── vis_utils.py          # Grad-CAM and t-SNE implementations
├── app.py                    # Streamlit web application (main entry)
├── train.py                  # Training orchestrator script
├── config.yaml               # Centralized hyperparameter configuration
├── requirements.txt          # Python dependency freeze
├── training_metrics.png      # Generated training curves
└── Project_Report.md         # This report
```

This separation of concerns ensures:

- **Maintainability:** Each module has a single responsibility
- **Scalability:** Swapping datasets or model architectures requires minimal changes (primarily in `config.yaml`)
- **Reproducibility:** Any user can clone the repo, install `requirements.txt`, and reproduce all results

---

## 12. Conclusion and Future Work

### Summary

This project successfully delivered a production-grade Computer Vision application that:

- Achieves **97.15% validation accuracy** on handwritten digit recognition
- Integrates modern CNN concepts including **BatchNormalization, Dropout regularization, and Squeeze-and-Excitation Attention**
- Solves real-world deployment challenges including **Domain Shift** through custom preprocessing
- Provides **Explainable AI** through Grad-CAM heatmaps and t-SNE embedding visualizations
- Delivers a polished, interactive web interface suitable for professional demonstration

### Future Work

Several extensions could further enhance this project:

1. **Transfer Learning:** Replacing the custom CNN with a pre-trained backbone (e.g., ResNet-18 or VGG-16) and fine-tuning only the classification head could potentially push accuracy above 99%.
2. **Multi-Language Support:** Extending the model to recognize handwritten characters from other scripts (Arabic, Chinese, etc.).
3. **Model Compression:** Applying Knowledge Distillation or Quantization (Track 3 concepts) to reduce the model size for mobile deployment.
4. **Confidence Thresholding:** Implementing a rejection mechanism where the model refuses to classify when confidence is below a certain threshold, improving reliability.

---

## 13. References

1. Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation Networks. *CVPR 2018*.
2. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks. *ICCV 2017*.
3. Van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *JMLR, 9*, 2579–2605.
4. Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training. *ICML 2015*.
5. Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization (AdamW). *ICLR 2019*.
6. PyTorch Documentation: https://pytorch.org/docs/stable/
7. Streamlit Documentation: https://docs.streamlit.io/
