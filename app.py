import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import numpy as np
from streamlit_drawable_canvas import st_canvas
import matplotlib.pyplot as plt
import yaml
import os
import cv2

from models.attention_cnn import AttentionCNN
from utils.vis_utils import GradCAM, plot_gradcam, plot_tsne

st.set_page_config(page_title="Intelligent CV Application", layout="wide", page_icon="🧠")

# ---- CSS HACK FOR DARK MODE TOOLBAR ----
st.markdown("""
<style>
[data-testid="stCanvas"] button {
    background-color: #ffffff !important;
    border-radius: 5px;
    margin: 2px;
}
</style>
""", unsafe_allow_html=True)

def center_digit(img_pil):
    """Crops the bounding box of the digit, scales to fit, and pads to 28x28 center. This fixes domain-shift!"""
    img_np = np.array(img_pil)
    # Invert (white bg to black bg) so drawing is > 0 for bounding box detection
    img_inv = 255 - img_np
    
    # Find bounding box
    coords = cv2.findNonZero(img_inv)
    if coords is None:
        return img_pil.resize((28, 28), Image.Resampling.LANCZOS)
        
    x, y, w, h = cv2.boundingRect(coords)
    img_crop = img_inv[y:y+h, x:x+w]
    
    # Scale to 20x20 maintaining aspect ratio
    scale_factor = 20.0 / max(w, h)
    new_w, new_h = max(1, int(w * scale_factor)), max(1, int(h * scale_factor))
    img_scaled = cv2.resize(img_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Pad back to 28x28 center
    canvas = np.zeros((28, 28), dtype=np.uint8)
    start_y = (28 - new_h) // 2
    start_x = (28 - new_w) // 2
    canvas[start_y:start_y+new_h, start_x:start_x+new_w] = img_scaled
    
    # Invert back to white background, black digit
    final_img = 255 - canvas
    return Image.fromarray(final_img)

@st.cache_resource
def load_config():
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)

config = load_config()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@st.cache_resource
def load_model():
    model_path = "models/attention_cnn_best.pth"
    if not os.path.exists(model_path):
        return None
        
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = AttentionCNN(
        input_channels=checkpoint['config']['model']['channels'],
        num_classes=checkpoint['config']['dataset']['num_classes'],
        features_dim=checkpoint['config']['model']['features_dim']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint['classes']

model_data = load_model()

st.title("🧠 Intelligent CV Application")
st.markdown("### Track 2: Convolutional Neural Networks with Attention & Embeddings")

if model_data is None:
    st.error("Model trained weights not found! Please run `python train.py` in your terminal first and wait for it to finish.")
    st.stop()

model, class_names = model_data

# Create Tabs - Merged as requested
tab1, tab2 = st.tabs(["1. Model Testing & Explainability", "2. Metrics & Embeddings"])

# ----------------- TAB 1: Predictor & Explainability -----------------
with tab1:
    st.header("Test the Model")
    st.markdown("Draw a number (0-9) or upload an image for the AI to predict. The decision mechanism will be explained below.")
    
    col1, col2 = st.columns([1, 1])
    
    img_ready_for_predict = None # this will store the PIL Image we want to predict on

    with col1:
        st.subheader("Data Input")
        
        uploaded_file = st.file_uploader("Upload an Image (PNG/JPG)", type=['png', 'jpg', 'jpeg'])
        if uploaded_file is not None:
             img_uploaded = Image.open(uploaded_file).convert('L')
             img_ready_for_predict = img_uploaded
             st.image(img_ready_for_predict, caption="Uploaded Image", width=150)
             
        st.markdown("**Or Draw Here:** *(Eraser/Undo tools are located below this frame)*")
        stroke_width = st.slider("Stroke Width: ", 10, 40, 20)
        
        canvas_result = st_canvas(
            fill_color="white",  
            stroke_width=stroke_width,
            stroke_color="black",
            background_color="white",
            height=400,
            width=400,
            drawing_mode="freedraw",
            key="predict_canvas",
        )
        
        if uploaded_file is None and canvas_result.image_data is not None:
            # Convert canvas to grayscale image
            canvas_img = Image.fromarray(canvas_result.image_data.astype('uint8')).convert('L')
            # Check if user actually drew something (since canvas is white, checking if any pixel is < 255)
            if np.min(np.array(canvas_img)) < 255:
                img_ready_for_predict = canvas_img

    with col2:
        st.subheader("AI Prediction")
        if img_ready_for_predict is not None:
            # Preprocess: Center the digit perfectly to match dataset distributions!
            img_resized = center_digit(img_ready_for_predict)
            
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])
            input_tensor = transform(img_resized).unsqueeze(0).to(device)
            
            # Predict
            with torch.no_grad():
                logits = model(input_tensor)
                probs = torch.nn.functional.softmax(logits[0], dim=0)
                confidence, predicted_idx = torch.max(probs, 0)
                
            predicted_class = class_names[predicted_idx.item()]
            st.success(f"### Prediction: **Class {predicted_class}**")
            st.markdown(f"**Confidence:** {confidence.item() * 100:.2f}%")
            
            # Simple bar chart
            st.markdown("---")
            st.markdown("#### Class Probabilities")
            st.markdown("*This chart shows how much the AI (CNN model) associates your input with other digits. The highest bar is the final prediction.*")
            
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.bar(class_names, probs.cpu().numpy(), color='#4CAF50')
            ax.set_ylabel('Probability')
            ax.set_title('Probability Distribution per Class')
            st.pyplot(fig)
            
            # -------------- GRAD-CAM in the same column/tab --------------
            st.markdown("---")
            st.markdown("#### Model Explainability: Grad-CAM (Heatmap)")
            st.markdown("*Explainable AI: This heatmap shows which pixels the Artificial Intelligence utilized while making its prediction.*")
            st.markdown("*Red areas are the main 'focal points' the model pays attention to, while blue areas are ignored.*")
            
            # Generate Grad-CAM heatmaps
            grad_cam = GradCAM(model, target_layer=model.se_block)
            original_img_np = np.array(img_resized)
            heatmap, target_cls = grad_cam.generate_heatmap(input_tensor)
            superimposed = plot_gradcam(original_img_np, heatmap, resize_shape=(280, 280))
            
            col_cam1, col_cam2 = st.columns(2)
            with col_cam1:
                st.image(cv2.resize(original_img_np, (280, 280)), caption="Input Slice", channels='GRAY')
            with col_cam2:
                st.image(superimposed, caption=f"AI Attention Focus", channels='RGB')
                
        else:
            st.info("Waiting for you to draw or upload an image...")

# ----------------- TAB 2: Metrics & Embeddings -----------------
with tab2:
    st.header("Training Overview & Embeddings")
    st.markdown("The success of the AI during the training phase and its perception of the spatial distribution of the data.")
    
    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.subheader("Training History")
        st.markdown("* The Loss curve indicates the error margin of the model. Falling means it is learning.\n* The Accuracy curve indicates the success rate. Rising is desired.")
        if os.path.exists("training_metrics.png"):
            st.image("training_metrics.png", caption="Model Progression Across Epochs")
        else:
            st.info("Graph not found. Please wait until train.py has successfully completed.")
    
    with col_b:
        st.subheader("Feature Embeddings (Spatial Clustering)")
        st.markdown("* t-SNE Plot: A mathematical map of how the model understands the data. Similar digits cluster together with similar colors.*")
        st.markdown("* Distinct and tight clusters prove that the model has successfully mastered recognizing differences (Concept Mastery).*")
        
        if os.path.exists("data/val_embeddings.npz"):
            data = np.load("data/val_embeddings.npz")
            embeddings = data['embeddings']
            labels = data['labels']
            
            fig2 = plot_tsne(embeddings, labels, num_classes=config['dataset']['num_classes'])
            st.pyplot(fig2)
        else:
            st.info("Embeddings file not found. This will update once the training completes.")
