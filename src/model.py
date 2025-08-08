"""
TICI AI Engine - Neural Network Model
====================================

This module implements the neural network architecture for TICI grade classification
from DSA (Digital Subtraction Angiography) images.

Based on the methodology described in:
"AI-Assisted TICI Assessment Methodology for Large Vessel Occlusion Treatment"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34
import math


class SpatialAttention(nn.Module):
    """Spatial attention mechanism for focusing on vessel regions."""
    
    def __init__(self, in_channels):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv2 = nn.Conv2d(in_channels // 8, 1, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # x: (batch_size, channels, height, width)
        attention = self.conv1(x)
        attention = F.relu(attention)
        attention = self.conv2(attention)
        attention = self.sigmoid(attention)
        return x * attention


class TemporalAttention(nn.Module):
    """Temporal attention mechanism for contrast phase analysis."""
    
    def __init__(self, in_channels):
        super(TemporalAttention, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, in_channels // 8, (3, 1, 1), padding=(1, 0, 0))
        self.conv2 = nn.Conv3d(in_channels // 8, 1, (3, 1, 1), padding=(1, 0, 0))
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # x: (batch_size, channels, depth, height, width)
        attention = self.conv1(x)
        attention = F.relu(attention)
        attention = self.conv2(attention)
        attention = self.sigmoid(attention)
        return x * attention


class CrossAttention(nn.Module):
    """Cross-attention mechanism for territory-specific perfusion patterns."""
    
    def __init__(self, in_channels, num_heads=8):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        
        self.query = nn.Linear(in_channels, in_channels)
        self.key = nn.Linear(in_channels, in_channels)
        self.value = nn.Linear(in_channels, in_channels)
        self.out = nn.Linear(in_channels, in_channels)
        
    def forward(self, x):
        batch_size, seq_len, embed_dim = x.shape
        
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        attended = torch.matmul(attention_weights, V)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        
        return self.out(attended)


class VesselEnhancementBlock(nn.Module):
    """Vessel enhancement block using Frangi-like filters."""
    
    def __init__(self, in_channels, out_channels):
        super(VesselEnhancementBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.vessel_filter = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        
        # Apply vessel enhancement
        vessel_enhanced = torch.sigmoid(self.vessel_filter(x))
        return x * vessel_enhanced


class TICIClassifier(nn.Module):
    """
    Main TICI classification model based on modified ResNet34 with attention mechanisms.
    
    Architecture:
    - ResNet34 backbone for feature extraction
    - Spatial and temporal attention modules
    - Cross-attention for territory-specific analysis
    - Multi-scale feature fusion
    - Classification head for 7 TICI categories
    """
    
    def __init__(self, num_classes=7, input_channels=1, temporal_frames=16):
        super(TICIClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.temporal_frames = temporal_frames
        
        # Vessel enhancement preprocessing
        self.vessel_enhancement = VesselEnhancementBlock(input_channels, 64)
        
        # Modified ResNet34 backbone
        self.backbone = resnet34(pretrained=True)
        # Modify first conv layer for medical images
        self.backbone.conv1 = nn.Conv2d(64, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Remove final classification layers
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
        
        # 3D convolutions for temporal processing
        self.temporal_conv = nn.Sequential(
            nn.Conv3d(512, 256, (3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 128, (3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True)
        )
        
        # Attention mechanisms
        self.spatial_attention = SpatialAttention(512)
        self.temporal_attention = TemporalAttention(128)
        self.cross_attention = CrossAttention(128)
        
        # Territory analysis branch
        self.territory_conv = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Global average pooling and classification head
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
        # Territory segmentation head (auxiliary task)
        self.territory_head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Forward pass of the TICI classifier.
        
        Args:
            x: Input tensor of shape (batch_size, temporal_frames, height, width)
            
        Returns:
            dict: Contains 'classification' logits and 'territory_map' for auxiliary task
        """
        batch_size, temporal_frames, height, width = x.shape
        
        # Process each frame through vessel enhancement and backbone
        frame_features = []
        for t in range(temporal_frames):
            frame = x[:, t:t+1, :, :]  # (batch_size, 1, height, width)
            
            # Vessel enhancement
            enhanced = self.vessel_enhancement(frame)
            
            # ResNet34 feature extraction
            features = self.backbone(enhanced)  # (batch_size, 512, h', w')
            
            # Apply spatial attention
            features = self.spatial_attention(features)
            
            frame_features.append(features)
        
        # Stack temporal features
        temporal_features = torch.stack(frame_features, dim=2)  # (batch_size, 512, temporal_frames, h', w')
        
        # 3D temporal convolution
        temporal_features = self.temporal_conv(temporal_features)  # (batch_size, 128, temporal_frames, h', w')
        
        # Apply temporal attention
        temporal_features = self.temporal_attention(temporal_features)
        
        # Global pooling for classification
        pooled_features = self.global_pool(temporal_features)  # (batch_size, 128, 1, 1, 1)
        pooled_features = pooled_features.view(batch_size, -1)  # (batch_size, 128)
        
        # Cross-attention (reshape for attention)
        attention_input = temporal_features.mean(dim=2)  # Average over temporal dimension
        attention_input = attention_input.view(batch_size, -1, 128)  # Flatten spatial dimensions
        attended_features = self.cross_attention(attention_input)
        attended_features = attended_features.mean(dim=1)  # Global average
        
        # Combine features
        combined_features = pooled_features + attended_features
        
        # Classification
        classification_logits = self.classifier(combined_features)
        
        # Territory analysis (using last frame features)
        last_frame_features = temporal_features[:, :, -1, :, :]  # (batch_size, 128, h', w')
        territory_features = self.territory_conv(last_frame_features)
        territory_map = self.territory_head(territory_features)
        
        return {
            'classification': classification_logits,
            'territory_map': territory_map,
            'features': combined_features
        }


class TICILoss(nn.Module):
    """
    Multi-component loss function for TICI classification.
    
    Combines:
    - Categorical cross-entropy for classification
    - Focal loss for class imbalance
    - Dice loss for territory segmentation
    - Temporal consistency loss
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, class_weights=None):
        super(TICILoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights
        
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.bce_loss = nn.BCELoss()
        
    def focal_loss(self, inputs, targets):
        """Focal loss for addressing class imbalance."""
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()
    
    def dice_loss(self, inputs, targets):
        """Dice loss for territory segmentation."""
        smooth = 1e-6
        inputs_flat = inputs.view(-1)
        targets_flat = targets.view(-1)
        
        intersection = (inputs_flat * targets_flat).sum()
        dice = (2. * intersection + smooth) / (inputs_flat.sum() + targets_flat.sum() + smooth)
        return 1 - dice
    
    def forward(self, outputs, targets):
        """
        Compute multi-component loss.
        
        Args:
            outputs: Model outputs dict
            targets: Dict with 'classification' and 'territory_map' targets
            
        Returns:
            dict: Loss components and total loss
        """
        classification_loss = self.ce_loss(outputs['classification'], targets['classification'])
        focal_loss = self.focal_loss(outputs['classification'], targets['classification'])
        
        # Territory segmentation loss (if available)
        territory_loss = 0
        if 'territory_map' in targets and targets['territory_map'] is not None:
            territory_loss = self.dice_loss(outputs['territory_map'], targets['territory_map'])
        
        # Total loss
        total_loss = classification_loss + 0.5 * focal_loss + 0.3 * territory_loss
        
        return {
            'total_loss': total_loss,
            'classification_loss': classification_loss,
            'focal_loss': focal_loss,
            'territory_loss': territory_loss
        }


def create_model(num_classes=7, input_channels=1, temporal_frames=16):
    """
    Factory function to create TICI classifier model.
    
    Args:
        num_classes: Number of TICI categories (default: 7)
        input_channels: Number of input channels (default: 1 for grayscale)
        temporal_frames: Number of temporal frames (default: 16)
        
    Returns:
        TICIClassifier: Initialized model
    """
    return TICIClassifier(
        num_classes=num_classes,
        input_channels=input_channels,
        temporal_frames=temporal_frames
    )


if __name__ == "__main__":
    # Test model creation and forward pass
    model = create_model()
    
    # Create dummy input
    batch_size = 2
    temporal_frames = 16
    height, width = 256, 256
    
    dummy_input = torch.randn(batch_size, temporal_frames, height, width)
    dummy_targets = {
        'classification': torch.randint(0, 7, (batch_size,)),
        'territory_map': torch.randn(batch_size, 1, height//8, width//8)
    }
    
    # Forward pass
    outputs = model(dummy_input)
    print(f"Classification output shape: {outputs['classification'].shape}")
    print(f"Territory map shape: {outputs['territory_map'].shape}")
    
    # Test loss computation
    loss_fn = TICILoss()
    losses = loss_fn(outputs, dummy_targets)
    print(f"Total loss: {losses['total_loss'].item():.4f}")
    print(f"Classification loss: {losses['classification_loss'].item():.4f}")
    print(f"Territory loss: {losses['territory_loss'].item():.4f}")

