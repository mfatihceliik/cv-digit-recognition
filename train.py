import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import yaml
import numpy as np

from utils.data_utils import prepare_data
from utils.training_utils import train_model
from models.attention_cnn import AttentionCNN
from utils.vis_utils import plot_tsne

def main():
    print("Loading config...")
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Prepare Data
    print("Preparing datasets from zip...")
    train_loader, val_loader, classes = prepare_data()
    dataloaders = {'train': train_loader, 'val': val_loader}
    print(f"Classes found: {classes}")

    # 2. Initialize Model
    print("Initializing AttentionCNN...")
    model = AttentionCNN(
        input_channels=config['model']['channels'], 
        num_classes=config['dataset']['num_classes'],
        features_dim=config['model']['features_dim']
    ).to(device)

    # 3. Setup Optimizations
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=1e-4) # AdamW is an optimization over Adam
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    # 4. Train Model
    print("Starting training loop...")
    epochs = config['training']['epochs']
    model, history = train_model(
        model, dataloaders, criterion, optimizer, scheduler=None, # Scheduler managed manually for Plateau
        device=device, num_epochs=epochs
    )

    # 5. Save model weights
    os.makedirs('models', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'classes': classes
    }, 'models/attention_cnn_best.pth')
    print("Model saved to models/attention_cnn_best.pth")

    # 6. Save Training Graphs
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs+1), history['train_loss'], label='Train Loss')
    plt.plot(range(1, epochs+1), history['val_loss'], label='Val Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs+1), history['train_acc'], label='Train Acc')
    plt.plot(range(1, epochs+1), history['val_acc'], label='Val Acc')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig('training_metrics.png')
    print("Training metrics saved to training_metrics.png")

    # 7. Extract Embeddings for t-SNE (Sample 500 from val_loader)
    print("Extracting embeddings for t-SNE plot...")
    model.eval()
    all_embeddings = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            _, embeddings = model(inputs, return_embeddings=True)
            all_embeddings.append(embeddings.cpu().numpy())
            all_labels.append(labels.numpy())
            if len(np.concatenate(all_labels)) >= 500:
                break
                
    all_embeddings = np.concatenate(all_embeddings)[:500]
    all_labels = np.concatenate(all_labels)[:500]
    
    # Save embeddings for the app to plot
    np.savez('data/val_embeddings.npz', embeddings=all_embeddings, labels=all_labels)
    print("Embeddings saved for Streamlit App.")

if __name__ == '__main__':
    main()
