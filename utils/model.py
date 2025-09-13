#!/usr/bin/env python3
"""
CNN model architecture for keyword spotting.
Lightweight model optimized for Raspberry Pi deployment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class KeywordSpottingCNN(nn.Module):
    """
    Lightweight CNN for keyword spotting.
    Input: MFCC features (n_mfcc, time_frames)
    Output: Binary classification (keyword vs other)
    """
    
    def __init__(self, n_mfcc=13, n_classes=2):
        super(KeywordSpottingCNN, self).__init__()
        
        self.n_mfcc = n_mfcc
        self.n_classes = n_classes
        
        # First convolutional block
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d((2, 2))
        
        # Second convolutional block
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d((2, 2))
        
        # Third convolutional block
        self.conv3 = nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d((2, 2))
        
        # Adaptive pooling to handle variable input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.dropout1 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, n_classes)
        
    def forward(self, x):
        # Input shape: (batch_size, n_mfcc, time_frames)
        # Add channel dimension: (batch_size, 1, n_mfcc, time_frames)
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        
        # First conv block
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        
        # Second conv block
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        
        # Third conv block
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        # Adaptive pooling to (batch_size, 128, 1, 1)
        x = self.adaptive_pool(x)
        
        # Flatten to (batch_size, 128)
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = self.dropout1(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        
        return x
    
    def predict_proba(self, x):
        """Return prediction probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            return probabilities
    
    def predict(self, x, threshold=0.5):
        """Return binary predictions."""
        probabilities = self.predict_proba(x)
        # Return 1 if keyword probability > threshold
        return (probabilities[:, 1] > threshold).long()

class CompactKeywordCNN(nn.Module):
    """
    Ultra-lightweight CNN optimized for Raspberry Pi.
    Fewer parameters for faster inference.
    """
    
    def __init__(self, n_mfcc=13, n_classes=2):
        super(CompactKeywordCNN, self).__init__()
        
        self.n_mfcc = n_mfcc
        self.n_classes = n_classes
        
        # Smaller convolutional layers
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(3, 3), padding=1)
        self.pool1 = nn.MaxPool2d((2, 2))
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=(3, 3), padding=1)
        self.pool2 = nn.MaxPool2d((2, 2))
        
        # Adaptive pooling
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Minimal fully connected layers
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(32, n_classes)
        
    def forward(self, x):
        # Add channel dimension if needed
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        
        # Conv layers
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        
        # Pooling and flatten
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        
        # Classification
        x = self.dropout(x)
        x = self.fc(x)
        
        return x
    
    def predict_proba(self, x):
        """Return prediction probabilities."""
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            return probabilities
    
    def predict(self, x, threshold=0.5):
        """Return binary predictions."""
        probabilities = self.predict_proba(x)
        return (probabilities[:, 1] > threshold).long()

def count_parameters(model):
    """Count the number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class AttentionKeywordCNN(nn.Module):
    """
    Enhanced CNN with attention mechanism for better accuracy.
    Features residual connections and channel attention.
    """
    
    def __init__(self, n_mfcc=13, n_classes=2):
        super(AttentionKeywordCNN, self).__init__()
        
        self.n_mfcc = n_mfcc
        self.n_classes = n_classes
        
        # First residual block with attention
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv1_res = nn.Conv2d(32, 32, kernel_size=(3, 3), padding=1)
        self.bn1_res = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d((2, 2))
        self.attention1 = ChannelAttention(32)
        
        # Second residual block with attention
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv2_res = nn.Conv2d(64, 64, kernel_size=(3, 3), padding=1)
        self.bn2_res = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d((2, 2))
        self.attention2 = ChannelAttention(64)
        
        # Third residual block with attention
        self.conv3 = nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv3_res = nn.Conv2d(128, 128, kernel_size=(3, 3), padding=1)
        self.bn3_res = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d((2, 2))
        self.attention3 = ChannelAttention(128)
        
        # Global attention pooling
        self.global_attention = GlobalAttentionPool(128)
        
        # Enhanced fully connected layers
        self.dropout1 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128, 128)
        self.bn_fc1 = nn.BatchNorm1d(128)
        self.dropout2 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, 64)
        self.bn_fc2 = nn.BatchNorm1d(64)
        self.dropout3 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(64, n_classes)
        
    def forward(self, x):
        # Input shape: (batch_size, n_mfcc, time_frames)
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        
        # First residual block with attention
        identity = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn1_res(self.conv1_res(x))
        # Skip connection (adjust dimensions if needed)
        if identity.shape[1] != x.shape[1]:
            identity = F.pad(identity, (0, 0, 0, 0, 0, x.shape[1] - identity.shape[1]))
        x = F.relu(x + identity)
        x = self.attention1(x) * x
        x = self.pool1(x)
        
        # Second residual block with attention
        identity = x
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn2_res(self.conv2_res(x))
        # Skip connection with dimension matching
        if identity.shape[1] != x.shape[1]:
            identity = F.pad(identity, (0, 0, 0, 0, 0, x.shape[1] - identity.shape[1]))
        x = F.relu(x + identity)
        x = self.attention2(x) * x
        x = self.pool2(x)
        
        # Third residual block with attention
        identity = x
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.bn3_res(self.conv3_res(x))
        # Skip connection with dimension matching
        if identity.shape[1] != x.shape[1]:
            identity = F.pad(identity, (0, 0, 0, 0, 0, x.shape[1] - identity.shape[1]))
        x = F.relu(x + identity)
        x = self.attention3(x) * x
        x = self.pool3(x)
        
        # Global attention pooling
        x = self.global_attention(x)
        
        # Enhanced fully connected layers
        x = self.dropout1(x)
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout2(x)
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout3(x)
        x = self.fc3(x)
        
        return x
    
    def predict_proba(self, x):
        """Return prediction probabilities with temperature scaling."""
        with torch.no_grad():
            logits = self.forward(x)
            # Apply temperature scaling for better calibration
            temperature = 1.2
            probabilities = F.softmax(logits / temperature, dim=1)
            return probabilities
    
    def predict(self, x, threshold=0.5):
        """Return binary predictions with confidence-based thresholding."""
        probabilities = self.predict_proba(x)
        confidence = torch.max(probabilities, dim=1)[0]
        
        # Dynamic threshold based on confidence
        dynamic_threshold = threshold * (1 + 0.1 * (confidence - 0.5))
        
        return (probabilities[:, 1] > dynamic_threshold).long()

class ChannelAttention(nn.Module):
    """Channel attention mechanism."""
    
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        b, c, _, _ = x.size()
        
        # Average pooling path
        avg_pool = self.avg_pool(x).view(b, c)
        avg_out = self.fc(avg_pool)
        
        # Max pooling path
        max_pool = self.max_pool(x).view(b, c)
        max_out = self.fc(max_pool)
        
        # Combine and apply sigmoid
        out = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return out

class GlobalAttentionPool(nn.Module):
    """Global attention pooling layer."""
    
    def __init__(self, channels):
        super(GlobalAttentionPool, self).__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Compute attention weights
        attention_weights = self.attention(x)
        
        # Apply attention and global average pooling
        attended_features = x * attention_weights
        pooled = F.adaptive_avg_pool2d(attended_features, 1)
        
        return pooled.view(pooled.size(0), -1)

def create_model(model_type='standard', n_mfcc=13):
    """Create and return a model instance."""
    if model_type == 'compact':
        model = CompactKeywordCNN(n_mfcc=n_mfcc)
    elif model_type == 'attention':
        model = AttentionKeywordCNN(n_mfcc=n_mfcc)
    else:
        model = KeywordSpottingCNN(n_mfcc=n_mfcc)
    
    print(f"Created {model_type} model with {count_parameters(model)} parameters")
    return model

if __name__ == "__main__":
    # Test model creation and forward pass
    print("Testing model architectures...")
    
    # Test standard model
    model_std = create_model('standard')
    
    # Test compact model
    model_compact = create_model('compact')
    
    # Test with dummy input (batch_size=4, n_mfcc=13, time_frames=32)
    dummy_input = torch.randn(4, 13, 32)
    
    print("\nTesting forward pass...")
    output_std = model_std(dummy_input)
    output_compact = model_compact(dummy_input)
    
    print(f"Standard model output shape: {output_std.shape}")
    print(f"Compact model output shape: {output_compact.shape}")
    
    print("\nTesting predictions...")
    pred_std = model_std.predict(dummy_input)
    pred_compact = model_compact.predict(dummy_input)
    
    print(f"Standard model predictions: {pred_std}")
    print(f"Compact model predictions: {pred_compact}")
    
    print("\nModel comparison:")
    print(f"Standard model parameters: {count_parameters(model_std)}")
    print(f"Compact model parameters: {count_parameters(model_compact)}")