import torch
import torch.nn as nn

class SEBlock(nn.Module):
    """Squeeze-and-Excitation attention module."""
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        # Squeeze: Global average pooling over spatial dimensions
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # Excitation: Two fully connected layers to learn channel weights
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c) # Squeeze
        y = self.fc(y).view(b, c, 1, 1) # Excitation
        return x * y.expand_as(x)       # Reweight

class AttentionCNN(nn.Module):
    def __init__(self, input_channels=1, num_classes=10, features_dim=128):
        super(AttentionCNN, self).__init__()
        
        # Block 1
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # Block 2 with Attention
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.se_block = SEBlock(channel=64, reduction=16) # Apply attention on the 64 feature maps
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Block 3 to extract deeper features for higher accuracy (95%+)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # We assume 28x28 input.
        # After Pool1 (28->14), Pool2 (14->7), Pool3 (7->3) (MaxPool with floor division)
        self.flatten_dim = 128 * 3 * 3
        
        # Embedding Layer (penultimate layer)
        self.fc_embed = nn.Linear(self.flatten_dim, features_dim)
        self.relu_embed = nn.ReLU()
        self.dropout = nn.Dropout(0.4) # Slightly lower dropout since we have more parameters
        
        # Final Classification Head
        self.fc_classifier = nn.Linear(features_dim, num_classes)

    def forward(self, x, return_embeddings=False):
        # Feature Extraction
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.se_block(x) # Apply SE Attention
        x = self.pool2(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        
        x = x.view(-1, self.flatten_dim)
        
        # Create Embeddings
        embeddings = self.fc_embed(x)
        features = self.relu_embed(embeddings)
        features = self.dropout(features)
        
        # Classification
        logits = self.fc_classifier(features)
        
        if return_embeddings:
            return logits, embeddings
        return logits
