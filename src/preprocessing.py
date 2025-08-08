"""
TICI AI Engine - Data Preprocessing
==================================

This module implements data preprocessing utilities for DSA images,
including DICOM handling, vessel enhancement, and frame selection.
"""

import numpy as np
import cv2
import pydicom
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from skimage import filters, morphology, measure
from skimage.feature import frangi
import torch
from torch.utils.data import Dataset, DataLoader
import os
import json
from typing import List, Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')


class DSAPreprocessor:
    """
    Preprocessor for Digital Subtraction Angiography (DSA) images.
    
    Implements the preprocessing pipeline described in the methodology:
    - DICOM loading and metadata extraction
    - Intensity normalization
    - Vessel enhancement using Frangi filters
    - Background noise reduction
    - Frame selection based on contrast dynamics
    """
    
    def __init__(self, target_size=(256, 256), temporal_frames=16):
        self.target_size = target_size
        self.temporal_frames = temporal_frames
        
    def load_dicom_sequence(self, dicom_path: str) -> Tuple[np.ndarray, dict]:
        """
        Load DICOM sequence and extract metadata.
        
        Args:
            dicom_path: Path to DICOM file or directory
            
        Returns:
            tuple: (image_sequence, metadata)
        """
        if os.path.isfile(dicom_path):
            # Single DICOM file
            ds = pydicom.dcmread(dicom_path)
            if hasattr(ds, 'pixel_array'):
                images = ds.pixel_array
                if len(images.shape) == 2:
                    images = images[np.newaxis, ...]  # Add temporal dimension
            else:
                raise ValueError("DICOM file does not contain pixel data")
                
        elif os.path.isdir(dicom_path):
            # Directory with multiple DICOM files
            dicom_files = [f for f in os.listdir(dicom_path) if f.endswith('.dcm')]
            dicom_files.sort()
            
            images = []
            for file in dicom_files:
                ds = pydicom.dcmread(os.path.join(dicom_path, file))
                if hasattr(ds, 'pixel_array'):
                    images.append(ds.pixel_array)
            
            images = np.stack(images, axis=0)
            ds = pydicom.dcmread(os.path.join(dicom_path, dicom_files[0]))  # Use first for metadata
        else:
            raise ValueError(f"Invalid DICOM path: {dicom_path}")
        
        # Extract metadata
        metadata = {
            'patient_id': getattr(ds, 'PatientID', 'Unknown'),
            'study_date': getattr(ds, 'StudyDate', 'Unknown'),
            'series_description': getattr(ds, 'SeriesDescription', 'Unknown'),
            'pixel_spacing': getattr(ds, 'PixelSpacing', [1.0, 1.0]),
            'slice_thickness': getattr(ds, 'SliceThickness', 1.0),
            'rows': getattr(ds, 'Rows', images.shape[-2]),
            'columns': getattr(ds, 'Columns', images.shape[-1]),
            'temporal_frames': images.shape[0] if len(images.shape) > 2 else 1
        }
        
        return images, metadata
    
    def normalize_intensity(self, images: np.ndarray) -> np.ndarray:
        """
        Normalize image intensities using Advanced Normalization Tools (ANTs) approach.
        
        Args:
            images: Input image sequence (T, H, W)
            
        Returns:
            np.ndarray: Normalized images
        """
        normalized = np.zeros_like(images, dtype=np.float32)
        
        for t in range(images.shape[0]):
            img = images[t].astype(np.float32)
            
            # Robust normalization using percentiles
            p1, p99 = np.percentile(img, [1, 99])
            img = np.clip(img, p1, p99)
            
            # Z-score normalization
            mean_val = np.mean(img)
            std_val = np.std(img)
            if std_val > 0:
                img = (img - mean_val) / std_val
            
            # Scale to [0, 1]
            img_min, img_max = np.min(img), np.max(img)
            if img_max > img_min:
                img = (img - img_min) / (img_max - img_min)
            
            normalized[t] = img
        
        return normalized
    
    def enhance_vessels(self, images: np.ndarray) -> np.ndarray:
        """
        Enhance vessel structures using Frangi vesselness filter.
        
        Args:
            images: Input image sequence (T, H, W)
            
        Returns:
            np.ndarray: Vessel-enhanced images
        """
        enhanced = np.zeros_like(images)
        
        for t in range(images.shape[0]):
            img = images[t]
            
            # Apply Frangi vesselness filter
            try:
                vessel_enhanced = frangi(
                    img,
                    sigmas=range(1, 4, 1),
                    scale_range=None,
                    scale_step=None,
                    alpha=0.5,
                    beta=0.5,
                    gamma=15,
                    black_ridges=False
                )
                
                # Combine original and enhanced
                enhanced[t] = img + 0.3 * vessel_enhanced
                
            except Exception as e:
                print(f"Warning: Frangi filter failed for frame {t}: {e}")
                enhanced[t] = img
        
        return enhanced
    
    def reduce_noise(self, images: np.ndarray) -> np.ndarray:
        """
        Reduce background noise using morphological operations and filtering.
        
        Args:
            images: Input image sequence (T, H, W)
            
        Returns:
            np.ndarray: Noise-reduced images
        """
        denoised = np.zeros_like(images)
        
        for t in range(images.shape[0]):
            img = images[t]
            
            # Gaussian filtering for noise reduction
            img_filtered = gaussian_filter(img, sigma=0.5)
            
            # Morphological opening to remove small noise
            kernel = morphology.disk(1)
            img_opened = morphology.opening(img_filtered, kernel)
            
            # Combine filtered and opened
            denoised[t] = 0.7 * img_filtered + 0.3 * img_opened
        
        return denoised
    
    def analyze_contrast_dynamics(self, images: np.ndarray) -> Dict:
        """
        Analyze contrast bolus dynamics for frame selection.
        
        Args:
            images: Input image sequence (T, H, W)
            
        Returns:
            dict: Contrast dynamics analysis
        """
        temporal_frames, height, width = images.shape
        
        # Calculate mean intensity over time
        mean_intensities = np.mean(images, axis=(1, 2))
        
        # Find contrast arrival and peak
        # Smooth the curve
        smoothed = gaussian_filter(mean_intensities, sigma=1.0)
        
        # Find peak contrast
        peak_frame = np.argmax(smoothed)
        peak_intensity = smoothed[peak_frame]
        
        # Find contrast arrival (significant increase from baseline)
        baseline = np.mean(smoothed[:min(3, len(smoothed))])
        threshold = baseline + 0.3 * (peak_intensity - baseline)
        
        arrival_frame = 0
        for i in range(len(smoothed)):
            if smoothed[i] > threshold:
                arrival_frame = i
                break
        
        # Identify phases
        arterial_phase = arrival_frame
        parenchymal_phase = min(peak_frame + 2, temporal_frames - 1)
        venous_phase = min(peak_frame + 5, temporal_frames - 1)
        
        return {
            'mean_intensities': mean_intensities,
            'smoothed_intensities': smoothed,
            'peak_frame': peak_frame,
            'arrival_frame': arrival_frame,
            'arterial_phase': arterial_phase,
            'parenchymal_phase': parenchymal_phase,
            'venous_phase': venous_phase,
            'baseline_intensity': baseline,
            'peak_intensity': peak_intensity
        }
    
    def select_optimal_frames(self, images: np.ndarray, dynamics: Dict) -> np.ndarray:
        """
        Select optimal frames based on contrast dynamics.
        
        Args:
            images: Input image sequence (T, H, W)
            dynamics: Contrast dynamics analysis
            
        Returns:
            np.ndarray: Selected frames (temporal_frames, H, W)
        """
        temporal_frames = images.shape[0]
        
        # Key frames to include
        key_frames = [
            dynamics['arrival_frame'],
            dynamics['arterial_phase'],
            dynamics['parenchymal_phase'],
            dynamics['venous_phase']
        ]
        
        # Ensure key frames are within bounds
        key_frames = [max(0, min(f, temporal_frames - 1)) for f in key_frames]
        
        # Add additional frames around key phases
        selected_indices = set(key_frames)
        
        # Add frames around arterial phase
        arterial = dynamics['arterial_phase']
        for offset in [-2, -1, 1, 2]:
            idx = arterial + offset
            if 0 <= idx < temporal_frames:
                selected_indices.add(idx)
        
        # Add frames around peak
        peak = dynamics['peak_frame']
        for offset in [-1, 0, 1]:
            idx = peak + offset
            if 0 <= idx < temporal_frames:
                selected_indices.add(idx)
        
        # Convert to sorted list
        selected_indices = sorted(list(selected_indices))
        
        # Ensure we have enough frames
        while len(selected_indices) < self.temporal_frames and len(selected_indices) < temporal_frames:
            # Add frames uniformly
            for i in range(temporal_frames):
                if i not in selected_indices:
                    selected_indices.append(i)
                    if len(selected_indices) >= self.temporal_frames:
                        break
        
        # Limit to target number of frames
        selected_indices = selected_indices[:self.temporal_frames]
        
        # Pad if necessary
        while len(selected_indices) < self.temporal_frames:
            selected_indices.append(selected_indices[-1])
        
        return images[selected_indices]
    
    def resize_images(self, images: np.ndarray) -> np.ndarray:
        """
        Resize images to target size.
        
        Args:
            images: Input image sequence (T, H, W)
            
        Returns:
            np.ndarray: Resized images
        """
        resized = np.zeros((images.shape[0], *self.target_size), dtype=images.dtype)
        
        for t in range(images.shape[0]):
            resized[t] = cv2.resize(images[t], self.target_size, interpolation=cv2.INTER_LINEAR)
        
        return resized
    
    def preprocess(self, dicom_path: str) -> Tuple[np.ndarray, Dict]:
        """
        Complete preprocessing pipeline.
        
        Args:
            dicom_path: Path to DICOM file or directory
            
        Returns:
            tuple: (preprocessed_images, metadata)
        """
        # Load DICOM sequence
        images, metadata = self.load_dicom_sequence(dicom_path)
        
        # Normalize intensities
        images = self.normalize_intensity(images)
        
        # Enhance vessels
        images = self.enhance_vessels(images)
        
        # Reduce noise
        images = self.reduce_noise(images)
        
        # Analyze contrast dynamics
        dynamics = self.analyze_contrast_dynamics(images)
        metadata['contrast_dynamics'] = dynamics
        
        # Select optimal frames
        images = self.select_optimal_frames(images, dynamics)
        
        # Resize to target size
        images = self.resize_images(images)
        
        return images, metadata


class TICIDataset(Dataset):
    """
    PyTorch Dataset for TICI classification.
    """
    
    def __init__(self, data_dir: str, annotations_file: str, preprocessor: DSAPreprocessor, 
                 transform=None, augment=False):
        """
        Initialize TICI dataset.
        
        Args:
            data_dir: Directory containing DICOM files
            annotations_file: JSON file with annotations
            preprocessor: DSA preprocessor instance
            transform: Optional transforms
            augment: Whether to apply data augmentation
        """
        self.data_dir = data_dir
        self.preprocessor = preprocessor
        self.transform = transform
        self.augment = augment
        
        # Load annotations
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)
        
        self.samples = list(self.annotations.keys())
        
        # TICI grade mapping
        self.tici_mapping = {
            'TICI_0': 0,
            'TICI_1': 1,
            'TICI_2a': 2,
            'TICI_2b50': 3,
            'TICI_2b67': 4,
            'TICI_2c': 5,
            'TICI_3': 6
        }
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample_id = self.samples[idx]
        annotation = self.annotations[sample_id]
        
        # Load and preprocess DICOM
        dicom_path = os.path.join(self.data_dir, annotation['dicom_file'])
        images, metadata = self.preprocessor.preprocess(dicom_path)
        
        # Convert to tensor
        images = torch.from_numpy(images).float()
        
        # Get TICI grade
        tici_grade = self.tici_mapping[annotation['tici_grade']]
        
        # Apply augmentation if enabled
        if self.augment:
            images = self.apply_augmentation(images)
        
        # Apply transforms
        if self.transform:
            images = self.transform(images)
        
        sample = {
            'images': images,
            'tici_grade': torch.tensor(tici_grade, dtype=torch.long),
            'sample_id': sample_id,
            'metadata': metadata
        }
        
        # Add territory map if available
        if 'territory_map' in annotation:
            territory_map = np.load(os.path.join(self.data_dir, annotation['territory_map']))
            territory_map = cv2.resize(territory_map, self.preprocessor.target_size)
            sample['territory_map'] = torch.from_numpy(territory_map).float().unsqueeze(0)
        
        return sample
    
    def apply_augmentation(self, images: torch.Tensor) -> torch.Tensor:
        """
        Apply data augmentation to images.
        
        Args:
            images: Input images tensor (T, H, W)
            
        Returns:
            torch.Tensor: Augmented images
        """
        # Random rotation
        if np.random.random() < 0.5:
            angle = np.random.uniform(-20, 20)
            for t in range(images.shape[0]):
                img_np = images[t].numpy()
                center = (img_np.shape[1] // 2, img_np.shape[0] // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(img_np, M, (img_np.shape[1], img_np.shape[0]))
                images[t] = torch.from_numpy(rotated)
        
        # Random brightness and contrast
        if np.random.random() < 0.5:
            brightness_factor = np.random.uniform(0.85, 1.15)
            contrast_factor = np.random.uniform(0.85, 1.15)
            images = images * contrast_factor + brightness_factor
            images = torch.clamp(images, 0, 1)
        
        return images


def create_data_loaders(data_dir: str, annotations_file: str, batch_size: int = 8,
                       val_split: float = 0.2, num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.
    
    Args:
        data_dir: Directory containing DICOM files
        annotations_file: JSON file with annotations
        batch_size: Batch size for data loaders
        val_split: Fraction of data for validation
        num_workers: Number of worker processes
        
    Returns:
        tuple: (train_loader, val_loader)
    """
    preprocessor = DSAPreprocessor()
    
    # Create full dataset
    full_dataset = TICIDataset(data_dir, annotations_file, preprocessor, augment=True)
    
    # Split into train and validation
    dataset_size = len(full_dataset)
    val_size = int(val_split * dataset_size)
    train_size = dataset_size - val_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test preprocessing pipeline
    preprocessor = DSAPreprocessor()
    
    # Create dummy DICOM-like data for testing
    dummy_images = np.random.rand(20, 512, 512).astype(np.float32)
    
    # Test contrast dynamics analysis
    dynamics = preprocessor.analyze_contrast_dynamics(dummy_images)
    print(f"Peak frame: {dynamics['peak_frame']}")
    print(f"Arterial phase: {dynamics['arterial_phase']}")
    print(f"Venous phase: {dynamics['venous_phase']}")
    
    # Test frame selection
    selected = preprocessor.select_optimal_frames(dummy_images, dynamics)
    print(f"Selected frames shape: {selected.shape}")
    
    # Test full preprocessing
    normalized = preprocessor.normalize_intensity(dummy_images)
    enhanced = preprocessor.enhance_vessels(normalized)
    denoised = preprocessor.reduce_noise(enhanced)
    resized = preprocessor.resize_images(denoised)
    
    print(f"Final preprocessed shape: {resized.shape}")
    print("Preprocessing pipeline test completed successfully!")

