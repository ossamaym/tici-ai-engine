"""
TICI AI Engine - Inference Pipeline
==================================

This module implements the inference pipeline for TICI grade prediction
from DSA images, including model loading, prediction, and result visualization.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import os
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from model import create_model, TICIClassifier
from preprocessing import DSAPreprocessor


class TICIPredictor:
    """
    TICI grade predictor for inference on new DSA images.
    
    Provides functionality for:
    - Loading trained models
    - Preprocessing new DSA sequences
    - Making TICI grade predictions
    - Generating confidence scores and visualizations
    - Territory perfusion analysis
    """
    
    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        Initialize TICI predictor.
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to use for inference ('cuda' or 'cpu')
        """
        self.device = device
        self.preprocessor = DSAPreprocessor()
        
        # TICI grade mapping
        self.tici_classes = ['TICI_0', 'TICI_1', 'TICI_2a', 'TICI_2b50', 'TICI_2b67', 'TICI_2c', 'TICI_3']
        self.tici_descriptions = {
            'TICI_0': 'No perfusion',
            'TICI_1': 'Penetration with minimal perfusion',
            'TICI_2a': 'Partial filling (<50% of territory)',
            'TICI_2b50': 'Partial filling (50-66% of territory)',
            'TICI_2b67': 'Partial filling (67-89% of territory)',
            'TICI_2c': 'Near complete perfusion (90-99% of territory)',
            'TICI_3': 'Complete perfusion'
        }
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        print(f"TICI Predictor initialized on {device}")
        print(f"Model loaded from: {model_path}")
    
    def _load_model(self, model_path: str) -> TICIClassifier:
        """
        Load trained model from checkpoint.
        
        Args:
            model_path: Path to model checkpoint
            
        Returns:
            TICIClassifier: Loaded model
        """
        # Create model
        model = create_model(num_classes=7, input_channels=1, temporal_frames=16)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Load state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.device)
        
        return model
    
    def predict(self, dicom_path: str, return_features: bool = False, 
                return_territory_map: bool = False) -> Dict:
        """
        Predict TICI grade for DSA sequence.
        
        Args:
            dicom_path: Path to DICOM file or directory
            return_features: Whether to return extracted features
            return_territory_map: Whether to return territory perfusion map
            
        Returns:
            dict: Prediction results including grade, confidence, and optional features
        """
        # Preprocess images
        images, metadata = self.preprocessor.preprocess(dicom_path)
        
        # Convert to tensor
        images_tensor = torch.from_numpy(images).float().unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(images_tensor)
            
            # Get classification probabilities
            logits = outputs['classification']
            probabilities = F.softmax(logits, dim=1)
            
            # Get predicted class
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0, predicted_class].item()
            
            # Get all class probabilities
            class_probabilities = probabilities[0].cpu().numpy()
        
        # Prepare results
        results = {
            'predicted_tici_grade': self.tici_classes[predicted_class],
            'predicted_class_index': predicted_class,
            'confidence': confidence,
            'class_probabilities': {
                self.tici_classes[i]: float(prob) 
                for i, prob in enumerate(class_probabilities)
            },
            'description': self.tici_descriptions[self.tici_classes[predicted_class]],
            'metadata': metadata,
            'timestamp': datetime.now().isoformat()
        }
        
        # Add features if requested
        if return_features:
            results['features'] = outputs['features'].cpu().numpy()
        
        # Add territory map if requested
        if return_territory_map:
            territory_map = outputs['territory_map'].cpu().numpy()[0, 0]  # Remove batch and channel dims
            results['territory_map'] = territory_map
        
        return results
    
    def predict_batch(self, dicom_paths: List[str]) -> List[Dict]:
        """
        Predict TICI grades for multiple DSA sequences.
        
        Args:
            dicom_paths: List of paths to DICOM files or directories
            
        Returns:
            list: List of prediction results
        """
        results = []
        
        for dicom_path in dicom_paths:
            try:
                result = self.predict(dicom_path)
                result['dicom_path'] = dicom_path
                results.append(result)
            except Exception as e:
                print(f"Error processing {dicom_path}: {e}")
                results.append({
                    'dicom_path': dicom_path,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        return results
    
    def visualize_prediction(self, dicom_path: str, save_path: Optional[str] = None) -> Dict:
        """
        Visualize prediction results with images and probability distribution.
        
        Args:
            dicom_path: Path to DICOM file or directory
            save_path: Path to save visualization
            
        Returns:
            dict: Prediction results
        """
        # Get prediction with territory map
        results = self.predict(dicom_path, return_territory_map=True)
        
        # Load and preprocess images for visualization
        images, _ = self.preprocessor.preprocess(dicom_path)
        
        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Show key frames
        key_frames = [0, len(images)//4, len(images)//2, 3*len(images)//4, -1]
        for i, frame_idx in enumerate(key_frames[:3]):
            axes[0, i].imshow(images[frame_idx], cmap='gray')
            axes[0, i].set_title(f'Frame {frame_idx}')
            axes[0, i].axis('off')
        
        # Show territory map
        if 'territory_map' in results:
            axes[1, 0].imshow(results['territory_map'], cmap='jet', alpha=0.7)
            axes[1, 0].set_title('Territory Perfusion Map')
            axes[1, 0].axis('off')
        
        # Show probability distribution
        classes = list(results['class_probabilities'].keys())
        probs = list(results['class_probabilities'].values())
        
        bars = axes[1, 1].bar(range(len(classes)), probs)
        axes[1, 1].set_xticks(range(len(classes)))
        axes[1, 1].set_xticklabels(classes, rotation=45)
        axes[1, 1].set_ylabel('Probability')
        axes[1, 1].set_title('TICI Grade Probabilities')
        
        # Highlight predicted class
        predicted_idx = results['predicted_class_index']
        bars[predicted_idx].set_color('red')
        
        # Show prediction summary
        axes[1, 2].text(0.1, 0.8, f"Predicted: {results['predicted_tici_grade']}", 
                        fontsize=14, fontweight='bold', transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.1, 0.6, f"Confidence: {results['confidence']:.3f}", 
                        fontsize=12, transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.1, 0.4, f"Description:", 
                        fontsize=12, fontweight='bold', transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.1, 0.2, results['description'], 
                        fontsize=10, wrap=True, transform=axes[1, 2].transAxes)
        axes[1, 2].axis('off')
        
        plt.suptitle(f'TICI Prediction Results - {os.path.basename(dicom_path)}', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return results
    
    def analyze_contrast_dynamics(self, dicom_path: str, save_path: Optional[str] = None) -> Dict:
        """
        Analyze and visualize contrast dynamics in DSA sequence.
        
        Args:
            dicom_path: Path to DICOM file or directory
            save_path: Path to save analysis plot
            
        Returns:
            dict: Contrast dynamics analysis
        """
        # Load and preprocess images
        images, metadata = self.preprocessor.preprocess(dicom_path)
        
        # Analyze contrast dynamics
        dynamics = self.preprocessor.analyze_contrast_dynamics(images)
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Plot intensity curve
        frames = range(len(dynamics['mean_intensities']))
        axes[0, 0].plot(frames, dynamics['mean_intensities'], 'b-', label='Raw')
        axes[0, 0].plot(frames, dynamics['smoothed_intensities'], 'r-', label='Smoothed')
        axes[0, 0].axvline(dynamics['peak_frame'], color='g', linestyle='--', label='Peak')
        axes[0, 0].axvline(dynamics['arrival_frame'], color='orange', linestyle='--', label='Arrival')
        axes[0, 0].set_xlabel('Frame')
        axes[0, 0].set_ylabel('Mean Intensity')
        axes[0, 0].set_title('Contrast Dynamics')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Show key phases
        phase_frames = [
            dynamics['arterial_phase'],
            dynamics['parenchymal_phase'],
            dynamics['venous_phase']
        ]
        phase_names = ['Arterial', 'Parenchymal', 'Venous']
        
        for i, (frame, name) in enumerate(zip(phase_frames, phase_names)):
            if frame < len(images):
                row, col = (i // 2, i % 2) if i > 0 else (0, 1)
                if i == 2:  # Venous phase
                    row, col = 1, 1
                axes[row, col].imshow(images[frame], cmap='gray')
                axes[row, col].set_title(f'{name} Phase (Frame {frame})')
                axes[row, col].axis('off')
        
        # Summary statistics
        axes[1, 0].text(0.1, 0.8, f"Peak Frame: {dynamics['peak_frame']}", 
                       fontsize=12, transform=axes[1, 0].transAxes)
        axes[1, 0].text(0.1, 0.6, f"Arrival Frame: {dynamics['arrival_frame']}", 
                       fontsize=12, transform=axes[1, 0].transAxes)
        axes[1, 0].text(0.1, 0.4, f"Peak Intensity: {dynamics['peak_intensity']:.3f}", 
                       fontsize=12, transform=axes[1, 0].transAxes)
        axes[1, 0].text(0.1, 0.2, f"Baseline: {dynamics['baseline_intensity']:.3f}", 
                       fontsize=12, transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Dynamics Summary')
        axes[1, 0].axis('off')
        
        plt.suptitle(f'Contrast Dynamics Analysis - {os.path.basename(dicom_path)}', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return dynamics
    
    def generate_report(self, dicom_path: str, save_path: Optional[str] = None) -> Dict:
        """
        Generate comprehensive TICI assessment report.
        
        Args:
            dicom_path: Path to DICOM file or directory
            save_path: Path to save report
            
        Returns:
            dict: Complete assessment report
        """
        # Get prediction results
        results = self.predict(dicom_path, return_features=True, return_territory_map=True)
        
        # Analyze contrast dynamics
        dynamics = self.analyze_contrast_dynamics(dicom_path)
        
        # Create comprehensive report
        report = {
            'assessment_summary': {
                'dicom_path': dicom_path,
                'predicted_tici_grade': results['predicted_tici_grade'],
                'confidence': results['confidence'],
                'description': results['description'],
                'assessment_timestamp': results['timestamp']
            },
            'classification_details': {
                'class_probabilities': results['class_probabilities'],
                'top_3_predictions': sorted(
                    results['class_probabilities'].items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:3]
            },
            'contrast_dynamics': {
                'peak_frame': dynamics['peak_frame'],
                'arrival_frame': dynamics['arrival_frame'],
                'arterial_phase': dynamics['arterial_phase'],
                'parenchymal_phase': dynamics['parenchymal_phase'],
                'venous_phase': dynamics['venous_phase'],
                'peak_intensity': float(dynamics['peak_intensity']),
                'baseline_intensity': float(dynamics['baseline_intensity'])
            },
            'technical_details': {
                'model_version': 'TICI-AI-Engine-v1.0',
                'preprocessing_applied': [
                    'Intensity normalization',
                    'Vessel enhancement (Frangi filter)',
                    'Noise reduction',
                    'Optimal frame selection'
                ],
                'input_dimensions': results['metadata'].get('rows', 'Unknown'),
                'temporal_frames': results['metadata'].get('temporal_frames', 'Unknown')
            },
            'quality_metrics': {
                'confidence_level': 'High' if results['confidence'] > 0.8 else 'Medium' if results['confidence'] > 0.6 else 'Low',
                'prediction_certainty': results['confidence'],
                'contrast_quality': 'Good' if dynamics['peak_intensity'] > dynamics['baseline_intensity'] * 1.5 else 'Fair'
            }
        }
        
        # Save report if path provided
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"Report saved to: {save_path}")
        
        return report


def load_predictor(model_path: str, device: str = 'cuda') -> TICIPredictor:
    """
    Load TICI predictor from trained model.
    
    Args:
        model_path: Path to trained model checkpoint
        device: Device to use for inference
        
    Returns:
        TICIPredictor: Initialized predictor
    """
    return TICIPredictor(model_path, device)


def predict_single(model_path: str, dicom_path: str, device: str = 'cuda') -> Dict:
    """
    Convenience function for single prediction.
    
    Args:
        model_path: Path to trained model checkpoint
        dicom_path: Path to DICOM file or directory
        device: Device to use for inference
        
    Returns:
        dict: Prediction results
    """
    predictor = TICIPredictor(model_path, device)
    return predictor.predict(dicom_path)


if __name__ == "__main__":
    # Example usage
    print("TICI AI Engine Inference Pipeline")
    print("=" * 50)
    
    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Test model creation (without loading checkpoint)
    try:
        model = create_model()
        print(f"Model architecture test successful!")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Test forward pass
        dummy_input = torch.randn(1, 16, 256, 256)
        with torch.no_grad():
            outputs = model(dummy_input)
            print(f"Test inference successful!")
            print(f"Output shape: {outputs['classification'].shape}")
            
    except Exception as e:
        print(f"Model test failed: {e}")
    
    print("\\nInference pipeline ready!")
    print("To use with a trained model:")
    print("predictor = TICIPredictor('path/to/model.pth')")
    print("results = predictor.predict('path/to/dicom')")

