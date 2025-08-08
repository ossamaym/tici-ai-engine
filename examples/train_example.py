#!/usr/bin/env python3
"""
TICI AI Engine - Training Example
================================

Example script demonstrating how to train the TICI classification model
on DSA image data.

Usage:
    python train_example.py --data_dir /path/to/data --annotations /path/to/annotations.json
"""

import argparse
import os
import sys
import torch

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from training import train_model
from model import create_model


def main():
    parser = argparse.ArgumentParser(description='Train TICI AI Engine')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing DICOM files')
    parser.add_argument('--annotations', type=str, required=True,
                       help='JSON file with TICI grade annotations')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=12,
                       help='Batch size for training (default: 12)')
    parser.add_argument('--epochs', type=int, default=120,
                       help='Number of training epochs (default: 120)')
    parser.add_argument('--learning_rate', type=float, default=0.0003,
                       help='Learning rate (default: 0.0003)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                       help='Weight decay (default: 0.05)')
    
    # Model arguments
    parser.add_argument('--num_classes', type=int, default=7,
                       help='Number of TICI classes (default: 7)')
    parser.add_argument('--temporal_frames', type=int, default=16,
                       help='Number of temporal frames (default: 16)')
    
    # Output arguments
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save model checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training from')
    
    # Hardware arguments
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use for training')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loader workers')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print("TICI AI Engine Training")
    print("=" * 50)
    print(f"Data directory: {args.data_dir}")
    print(f"Annotations file: {args.annotations}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Save directory: {args.save_dir}")
    print()
    
    # Validate inputs
    if not os.path.exists(args.data_dir):
        raise ValueError(f"Data directory does not exist: {args.data_dir}")
    
    if not os.path.exists(args.annotations):
        raise ValueError(f"Annotations file does not exist: {args.annotations}")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    try:
        # Train model
        results = train_model(
            data_dir=args.data_dir,
            annotations_file=args.annotations,
            save_dir=args.save_dir,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            device=device
        )
        
        print("\\nTraining completed successfully!")
        print(f"Best validation accuracy: {results['best_val_accuracy']:.4f}")
        print(f"Best validation kappa: {results['best_val_kappa']:.4f}")
        print(f"Total training time: {results['total_time']:.2f} seconds")
        print(f"Model saved in: {args.save_dir}")
        
    except Exception as e:
        print(f"Training failed with error: {e}")
        raise


if __name__ == "__main__":
    main()

