import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

class GradCAM:
    """
    Grad-CAM implementation for visualizing the network's attention on an image.
    We hook onto the target convolutional layer (e.g. model.se_block or model.conv2).
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output
        
    def save_gradient(self, module, grad_input, grad_output):
        # grad_output[0] is the gradient w.r.t the output of the layer
        self.gradients = grad_output[0]
        
    def generate_heatmap(self, input_image, target_class=None):
        self.model.eval()
        
        # Forward pass
        logits = self.model(input_image)
        
        if target_class is None:
            target_class = torch.argmax(logits, dim=1).item()
            
        # Zero gradients
        self.model.zero_grad()
        
        # Target score
        target_score = logits[0][target_class]
        
        # Backward pass
        target_score.backward()
        
        # Get gradients and activations
        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]
        
        # Global average pooling on gradients to get weights
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weighted sum of activations
        heatmap = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            heatmap += w * activations[i]
            
        # ReLU on heatmap
        heatmap = np.maximum(heatmap, 0)
        
        # Normalize
        heatmap /= np.max(heatmap) + 1e-8
        
        return heatmap, target_class


def plot_gradcam(original_img, heatmap, resize_shape=(280, 280)):
    """
    Overlay heatmap on original image for visualization.
    """
    # Resize heatmap to match original image size
    heatmap = cv2.resize(heatmap, resize_shape)
    
    # Convert heatmap to RGB format
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Convert original image to RGB if it's grayscale
    if len(original_img.shape) == 2:
        original_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
    
    # Resize original image
    original_img = cv2.resize(original_img, resize_shape)
    
    # Overlay
    superimposed_img = heatmap * 0.4 + original_img * 0.6
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    return superimposed_img

def plot_tsne(embeddings, labels, num_classes=10):
    """
    Plot t-SNE reduction of image embeddings.
    """
    tsne = TSNE(n_components=2, random_state=42)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=labels, cmap='tab10', alpha=0.7)
    plt.colorbar(scatter, ticks=range(num_classes))
    plt.title('t-SNE Visualization of Feature Embeddings')
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    
    return plt.gcf()
