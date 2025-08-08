"""
TICI AI Engine - Training Pipeline
=================================

This module implements the training pipeline for the TICI classification model,
including training loop, validation, metrics calculation, and model checkpointing.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from model import TICIClassifier, TICILoss, create_model
from preprocessing import create_data_loaders


class TICITrainer:
    """
    Trainer class for TICI classification model.
    
    Implements the training methodology described in the paper:
    - AdamW optimizer with learning rate 0.0003
    - Weight decay 0.05
    - Early stopping with patience 20
    - 5-fold cross-validation support
    """
    
    def __init__(self, model: TICIClassifier, device: str = 'cuda', 
                 learning_rate: float = 0.0003, weight_decay: float = 0.05,
                 patience: int = 20, save_dir: str = 'checkpoints'):
        """
        Initialize trainer.
        
        Args:
            model: TICI classification model
            device: Device to use for training ('cuda' or 'cpu')
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
            patience: Early stopping patience
            save_dir: Directory to save checkpoints
        """
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.patience = patience
        self.save_dir = save_dir
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Initialize optimizer and loss function
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Class weights for imbalanced dataset (based on typical TICI distribution)
        class_weights = torch.tensor([
            1.5,  # TICI 0 (rare)
            2.0,  # TICI 1 (rare)
            1.2,  # TICI 2a
            1.0,  # TICI 2b50 (common)
            1.0,  # TICI 2b67 (common)
            0.8,  # TICI 2c
            0.7   # TICI 3 (most common)
        ], dtype=torch.float32).to(device)
        
        self.criterion = TICILoss(class_weights=class_weights)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        
        # Training history
        self.train_history = {
            'loss': [], 'accuracy': [], 'kappa': []
        }
        self.val_history = {
            'loss': [], 'accuracy': [], 'kappa': []
        }
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_val_accuracy = 0.0
        self.best_val_kappa = 0.0
        self.epochs_without_improvement = 0
        
        # TICI class names
        self.class_names = ['TICI_0', 'TICI_1', 'TICI_2a', 'TICI_2b50', 'TICI_2b67', 'TICI_2c', 'TICI_3']
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            dict: Training metrics for the epoch
        """
        self.model.train()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        for batch_idx, batch in enumerate(train_loader):
            # Move data to device
            images = batch['images'].to(self.device)
            targets = {
                'classification': batch['tici_grade'].to(self.device)
            }
            
            # Add territory map if available
            if 'territory_map' in batch:
                targets['territory_map'] = batch['territory_map'].to(self.device)
            else:
                targets['territory_map'] = None
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Compute loss
            losses = self.criterion(outputs, targets)
            loss = losses['total_loss']
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Accumulate metrics
            total_loss += loss.item()
            
            # Get predictions
            predictions = torch.argmax(outputs['classification'], dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(targets['classification'].cpu().numpy())
            
            # Print progress
            if batch_idx % 10 == 0:
                print(f'Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(all_targets, all_predictions)
        kappa = cohen_kappa_score(all_targets, all_predictions, weights='quadratic')
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'kappa': kappa
        }
    
    def validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            dict: Validation metrics for the epoch
        """
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in val_loader:
                # Move data to device
                images = batch['images'].to(self.device)
                targets = {
                    'classification': batch['tici_grade'].to(self.device)
                }
                
                # Add territory map if available
                if 'territory_map' in batch:
                    targets['territory_map'] = batch['territory_map'].to(self.device)
                else:
                    targets['territory_map'] = None
                
                # Forward pass
                outputs = self.model(images)
                
                # Compute loss
                losses = self.criterion(outputs, targets)
                loss = losses['total_loss']
                
                # Accumulate metrics
                total_loss += loss.item()
                
                # Get predictions
                predictions = torch.argmax(outputs['classification'], dim=1)
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(targets['classification'].cpu().numpy())
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(all_targets, all_predictions)
        kappa = cohen_kappa_score(all_targets, all_predictions, weights='quadratic')
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'kappa': kappa,
            'predictions': all_predictions,
            'targets': all_targets
        }
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], is_best: bool = False):
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch
            metrics: Current metrics
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'train_history': self.train_history,
            'val_history': self.val_history,
            'best_val_loss': self.best_val_loss,
            'best_val_accuracy': self.best_val_accuracy,
            'best_val_kappa': self.best_val_kappa
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.save_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.save_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f'New best model saved with validation accuracy: {metrics["accuracy"]:.4f}')
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.train_history = checkpoint['train_history']
        self.val_history = checkpoint['val_history']
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_accuracy = checkpoint['best_val_accuracy']
        self.best_val_kappa = checkpoint['best_val_kappa']
        
        print(f'Checkpoint loaded from {checkpoint_path}')
        return checkpoint['epoch']
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """
        Plot training history.
        
        Args:
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Loss plot
        axes[0].plot(self.train_history['loss'], label='Train Loss')
        axes[0].plot(self.val_history['loss'], label='Val Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Accuracy plot
        axes[1].plot(self.train_history['accuracy'], label='Train Accuracy')
        axes[1].plot(self.val_history['accuracy'], label='Val Accuracy')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True)
        
        # Kappa plot
        axes[2].plot(self.train_history['kappa'], label='Train Kappa')
        axes[2].plot(self.val_history['kappa'], label='Val Kappa')
        axes[2].set_title('Training and Validation Kappa')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Kappa')
        axes[2].legend()
        axes[2].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, predictions: List[int], targets: List[int], 
                            save_path: Optional[str] = None):
        """
        Plot confusion matrix.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            save_path: Path to save the plot
        """
        cm = confusion_matrix(targets, predictions)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              num_epochs: int = 120, tensorboard_dir: Optional[str] = None) -> Dict:
        """
        Main training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of training epochs
            tensorboard_dir: Directory for tensorboard logs
            
        Returns:
            dict: Training results and best metrics
        """
        # Initialize tensorboard writer
        writer = None
        if tensorboard_dir:
            writer = SummaryWriter(tensorboard_dir)
        
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            
            print(f"\\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)
            
            # Training phase
            train_metrics = self.train_epoch(train_loader)
            
            # Validation phase
            val_metrics = self.validate_epoch(val_loader)
            
            # Update learning rate
            self.scheduler.step(val_metrics['loss'])
            
            # Update history
            self.train_history['loss'].append(train_metrics['loss'])
            self.train_history['accuracy'].append(train_metrics['accuracy'])
            self.train_history['kappa'].append(train_metrics['kappa'])
            
            self.val_history['loss'].append(val_metrics['loss'])
            self.val_history['accuracy'].append(val_metrics['accuracy'])
            self.val_history['kappa'].append(val_metrics['kappa'])
            
            # Check for improvement
            is_best = False
            if val_metrics['accuracy'] > self.best_val_accuracy:
                self.best_val_accuracy = val_metrics['accuracy']
                self.best_val_loss = val_metrics['loss']
                self.best_val_kappa = val_metrics['kappa']
                self.epochs_without_improvement = 0
                is_best = True
            else:
                self.epochs_without_improvement += 1
            
            # Save checkpoint
            self.save_checkpoint(epoch + 1, val_metrics, is_best)
            
            # Log to tensorboard
            if writer:
                writer.add_scalar('Loss/Train', train_metrics['loss'], epoch)
                writer.add_scalar('Loss/Val', val_metrics['loss'], epoch)
                writer.add_scalar('Accuracy/Train', train_metrics['accuracy'], epoch)
                writer.add_scalar('Accuracy/Val', val_metrics['accuracy'], epoch)
                writer.add_scalar('Kappa/Train', train_metrics['kappa'], epoch)
                writer.add_scalar('Kappa/Val', val_metrics['kappa'], epoch)
                writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Print epoch results
            epoch_time = time.time() - epoch_start_time
            print(f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Train Acc: {train_metrics['accuracy']:.4f}, "
                  f"Train Kappa: {train_metrics['kappa']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}, "
                  f"Val Acc: {val_metrics['accuracy']:.4f}, "
                  f"Val Kappa: {val_metrics['kappa']:.4f}")
            print(f"Epoch time: {epoch_time:.2f}s")
            
            # Early stopping
            if self.epochs_without_improvement >= self.patience:
                print(f"\\nEarly stopping triggered after {self.patience} epochs without improvement")
                break
        
        # Training completed
        total_time = time.time() - start_time
        print(f"\\nTraining completed in {total_time:.2f}s")
        print(f"Best validation accuracy: {self.best_val_accuracy:.4f}")
        print(f"Best validation kappa: {self.best_val_kappa:.4f}")
        
        # Generate final plots
        self.plot_training_history(os.path.join(self.save_dir, 'training_history.png'))
        
        # Generate classification report
        val_metrics = self.validate_epoch(val_loader)
        report = classification_report(
            val_metrics['targets'], 
            val_metrics['predictions'],
            target_names=self.class_names,
            output_dict=True
        )
        
        # Save classification report
        with open(os.path.join(self.save_dir, 'classification_report.json'), 'w') as f:
            json.dump(report, f, indent=2)
        
        # Plot confusion matrix
        self.plot_confusion_matrix(
            val_metrics['predictions'], 
            val_metrics['targets'],
            os.path.join(self.save_dir, 'confusion_matrix.png')
        )
        
        if writer:
            writer.close()
        
        return {
            'best_val_accuracy': self.best_val_accuracy,
            'best_val_kappa': self.best_val_kappa,
            'best_val_loss': self.best_val_loss,
            'total_epochs': epoch + 1,
            'total_time': total_time,
            'classification_report': report
        }


def train_model(data_dir: str, annotations_file: str, save_dir: str = 'checkpoints',
                batch_size: int = 12, num_epochs: int = 120, device: str = 'cuda') -> Dict:
    """
    Train TICI classification model.
    
    Args:
        data_dir: Directory containing DICOM files
        annotations_file: JSON file with annotations
        save_dir: Directory to save checkpoints
        batch_size: Batch size for training
        num_epochs: Number of training epochs
        device: Device to use for training
        
    Returns:
        dict: Training results
    """
    # Create data loaders
    train_loader, val_loader = create_data_loaders(
        data_dir, annotations_file, batch_size=batch_size
    )
    
    # Create model
    model = create_model(num_classes=7, input_channels=1, temporal_frames=16)
    
    # Create trainer
    trainer = TICITrainer(model, device=device, save_dir=save_dir)
    
    # Train model
    results = trainer.train(
        train_loader, val_loader, 
        num_epochs=num_epochs,
        tensorboard_dir=os.path.join(save_dir, 'tensorboard')
    )
    
    return results


if __name__ == "__main__":
    # Example usage
    print("TICI AI Engine Training Pipeline")
    print("=" * 50)
    
    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create dummy model for testing
    model = create_model()
    trainer = TICITrainer(model, device=device)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    print("Training pipeline ready!")
    
    # Test forward pass
    dummy_input = torch.randn(2, 16, 256, 256).to(device)
    model = model.to(device)
    
    with torch.no_grad():
        outputs = model(dummy_input)
        print(f"Test forward pass successful!")
        print(f"Classification output shape: {outputs['classification'].shape}")
        print(f"Territory map shape: {outputs['territory_map'].shape}")

