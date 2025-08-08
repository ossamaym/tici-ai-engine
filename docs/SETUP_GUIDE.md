# TICI AI Engine - Setup Guide

This comprehensive guide will walk you through setting up the TICI AI Engine for development, training, and deployment.

## System Requirements

### Minimum Requirements
- **OS**: Ubuntu 18.04+, Windows 10+, or macOS 10.15+
- **Python**: 3.8 or higher
- **RAM**: 16GB system memory
- **Storage**: 50GB available space
- **GPU**: NVIDIA GPU with 8GB+ VRAM (recommended)

### Recommended Requirements
- **OS**: Ubuntu 20.04 LTS
- **Python**: 3.9 or 3.10
- **RAM**: 32GB system memory
- **Storage**: 100GB SSD storage
- **GPU**: NVIDIA RTX 3080/4080 or A100

## Installation Methods

### Method 1: Standard Installation

#### Step 1: System Preparation

**Ubuntu/Linux:**
```bash
# Update system packages
sudo apt update && sudo apt upgrade -y

# Install system dependencies
sudo apt install -y python3-dev python3-pip git curl wget
sudo apt install -y build-essential cmake pkg-config
sudo apt install -y libjpeg-dev libtiff5-dev libpng-dev
sudo apt install -y libavcodec-dev libavformat-dev libswscale-dev
sudo apt install -y libgtk2.0-dev libcanberra-gtk-module
sudo apt install -y libxvidcore-dev libx264-dev
```

**Windows:**
```powershell
# Install Python from python.org
# Install Git from git-scm.com
# Install Visual Studio Build Tools
# Install CUDA Toolkit (if using GPU)
```

**macOS:**
```bash
# Install Homebrew
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install dependencies
brew install python git cmake pkg-config
brew install jpeg libpng libtiff
```

#### Step 2: CUDA Installation (GPU Users)

**Check CUDA Compatibility:**
```bash
nvidia-smi  # Check GPU and driver version
```

**Install CUDA Toolkit:**
```bash
# Ubuntu 20.04 example
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-ubuntu2004.pin
sudo mv cuda-ubuntu2004.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda-repo-ubuntu2004-11-8-local_11.8.0-520.61.05-1_amd64.deb
sudo dpkg -i cuda-repo-ubuntu2004-11-8-local_11.8.0-520.61.05-1_amd64.deb
sudo cp /var/cuda-repo-ubuntu2004-11-8-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get -y install cuda
```

#### Step 3: Python Environment Setup

```bash
# Clone repository
git clone https://github.com/ossamaym/tici-ai-engine.git
cd tici-ai-engine

# Create virtual environment
python3 -m venv tici_env
source tici_env/bin/activate  # Linux/macOS
# tici_env\\Scripts\\activate  # Windows

# Upgrade pip
pip install --upgrade pip setuptools wheel
```

#### Step 4: Install Dependencies

```bash
# Install PyTorch (check pytorch.org for latest versions)
# For CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CPU only:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
pip install -r requirements.txt
```

#### Step 5: Verification

```bash
# Test installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torchvision; print(f'TorchVision: {torchvision.__version__}')"

# Test model creation
python -c "from src.model import create_model; model = create_model(); print('Model created successfully!')"
```

### Method 2: Docker Installation

#### Prerequisites
- Docker Engine 20.10+
- NVIDIA Docker runtime (for GPU support)

#### Build Docker Image

```bash
# Clone repository
git clone https://github.com/ossamaym/tici-ai-engine.git
cd tici-ai-engine

# Build image
docker build -t tici-ai-engine:latest .

# For development build
docker build -f Dockerfile.dev -t tici-ai-engine:dev .
```

#### Run Container

```bash
# CPU only
docker run -it --rm \\
    -v $(pwd)/data:/app/data \\
    -v $(pwd)/models:/app/models \\
    -v $(pwd)/results:/app/results \\
    tici-ai-engine:latest

# With GPU support
docker run -it --rm --gpus all \\
    -v $(pwd)/data:/app/data \\
    -v $(pwd)/models:/app/models \\
    -v $(pwd)/results:/app/results \\
    tici-ai-engine:latest
```

### Method 3: Conda Installation

```bash
# Create conda environment
conda create -n tici_env python=3.9
conda activate tici_env

# Install PyTorch
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install other dependencies
pip install -r requirements.txt
```

## Data Setup

### Directory Structure

Create the following directory structure for your data:

```
data/
├── training/
│   ├── dicoms/
│   │   ├── case_001.dcm
│   │   ├── case_002.dcm
│   │   └── ...
│   ├── annotations.json
│   └── territory_maps/
│       ├── case_001_territory.npy
│       ├── case_002_territory.npy
│       └── ...
├── validation/
│   └── (similar structure)
└── test/
    └── (similar structure)
```

### Annotation Format

Create an `annotations.json` file with the following structure:

```json
{
  "case_001": {
    "dicom_file": "case_001.dcm",
    "tici_grade": "TICI_2b67",
    "territory_map": "case_001_territory.npy",
    "metadata": {
      "patient_id": "P001",
      "age": 65,
      "sex": "M",
      "occlusion_site": "M1",
      "procedure_date": "2023-01-15",
      "operator": "Dr. Smith",
      "device_used": "Stent_Retriever",
      "passes": 2,
      "final_tici": "TICI_2b67"
    }
  },
  "case_002": {
    "dicom_file": "case_002.dcm",
    "tici_grade": "TICI_3",
    "territory_map": "case_002_territory.npy",
    "metadata": {
      "patient_id": "P002",
      "age": 72,
      "sex": "F",
      "occlusion_site": "ICA",
      "procedure_date": "2023-01-16",
      "operator": "Dr. Johnson",
      "device_used": "Aspiration",
      "passes": 1,
      "final_tici": "TICI_3"
    }
  }
}
```

### DICOM Requirements

Ensure your DICOM files meet these requirements:

- **Format**: Standard DICOM with pixel data
- **Modality**: Digital Subtraction Angiography (DSA)
- **Temporal**: Multiple frames showing contrast progression
- **Resolution**: Minimum 512×512 pixels
- **Bit Depth**: 8-bit or 16-bit grayscale
- **Compression**: Uncompressed or lossless compression

### Data Validation

```bash
# Validate DICOM files
python scripts/validate_data.py --data_dir data/training/dicoms/

# Check annotations
python scripts/validate_annotations.py --annotations data/training/annotations.json

# Generate data statistics
python scripts/data_statistics.py --data_dir data/training/
```

## Configuration

### Training Configuration

Create a `config/training_config.yaml` file:

```yaml
# Training Configuration
training:
  batch_size: 12
  epochs: 120
  learning_rate: 0.0003
  weight_decay: 0.05
  patience: 20
  
# Model Configuration
model:
  num_classes: 7
  input_channels: 1
  temporal_frames: 16
  
# Data Configuration
data:
  target_size: [256, 256]
  augmentation: true
  validation_split: 0.2
  num_workers: 4
  
# Hardware Configuration
hardware:
  device: "auto"  # auto, cuda, cpu
  mixed_precision: true
  gradient_accumulation: 1
```

### Inference Configuration

Create a `config/inference_config.yaml` file:

```yaml
# Inference Configuration
inference:
  batch_size: 4
  device: "auto"
  confidence_threshold: 0.5
  
# Output Configuration
output:
  save_visualizations: true
  save_reports: true
  save_territory_maps: true
  output_format: "json"  # json, csv, xml
  
# Preprocessing Configuration
preprocessing:
  normalize_intensity: true
  enhance_vessels: true
  reduce_noise: true
  auto_frame_selection: true
```

## Environment Variables

Set up environment variables for configuration:

```bash
# Linux/macOS
export TICI_DATA_DIR="/path/to/data"
export TICI_MODEL_DIR="/path/to/models"
export TICI_OUTPUT_DIR="/path/to/results"
export TICI_CONFIG_DIR="/path/to/config"

# Windows
set TICI_DATA_DIR=C:\\path\\to\\data
set TICI_MODEL_DIR=C:\\path\\to\\models
set TICI_OUTPUT_DIR=C:\\path\\to\\results
set TICI_CONFIG_DIR=C:\\path\\to\\config
```

Or create a `.env` file:

```bash
TICI_DATA_DIR=/path/to/data
TICI_MODEL_DIR=/path/to/models
TICI_OUTPUT_DIR=/path/to/results
TICI_CONFIG_DIR=/path/to/config
CUDA_VISIBLE_DEVICES=0
```

## Testing Installation

### Unit Tests

```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/test_model.py
pytest tests/test_preprocessing.py
pytest tests/test_training.py
pytest tests/test_inference.py

# Run with coverage
pytest --cov=src tests/
```

### Integration Tests

```bash
# Test complete pipeline
python tests/test_integration.py

# Test with sample data
python tests/test_sample_data.py
```

### Performance Tests

```bash
# Benchmark inference speed
python tests/benchmark_inference.py

# Memory usage test
python tests/test_memory_usage.py

# GPU utilization test
python tests/test_gpu_utilization.py
```

## Troubleshooting

### Common Issues

#### CUDA Out of Memory
```bash
# Reduce batch size
export TICI_BATCH_SIZE=4

# Enable gradient checkpointing
export TICI_GRADIENT_CHECKPOINTING=true

# Use mixed precision
export TICI_MIXED_PRECISION=true
```

#### DICOM Loading Errors
```bash
# Install additional DICOM codecs
pip install pydicom[gdcm]

# Check DICOM file integrity
python -c "import pydicom; ds = pydicom.dcmread('file.dcm'); print(ds)"
```

#### Slow Training
```bash
# Increase number of workers
export TICI_NUM_WORKERS=8

# Use faster data loading
export TICI_PIN_MEMORY=true

# Enable data prefetching
export TICI_PREFETCH_FACTOR=2
```

### Performance Optimization

#### GPU Optimization
```bash
# Set optimal GPU settings
nvidia-smi -pm 1  # Enable persistence mode
nvidia-smi -ac 1215,1410  # Set memory and GPU clocks
```

#### CPU Optimization
```bash
# Set CPU affinity
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
```

#### Memory Optimization
```bash
# Limit memory usage
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

## Development Setup

### Pre-commit Hooks

```bash
# Install pre-commit
pip install pre-commit

# Install hooks
pre-commit install

# Run manually
pre-commit run --all-files
```

### Code Formatting

```bash
# Format code
black src/ tests/ examples/

# Check style
flake8 src/ tests/ examples/

# Sort imports
isort src/ tests/ examples/
```

### Documentation

```bash
# Build documentation
cd docs/
make html

# Serve documentation
python -m http.server 8000 -d _build/html/
```

## Deployment

### Production Deployment

```bash
# Build production image
docker build -f Dockerfile.prod -t tici-ai-engine:prod .

# Deploy with docker-compose
docker-compose -f docker-compose.prod.yml up -d
```

### Cloud Deployment

#### AWS
```bash
# Deploy to AWS ECS
aws ecs create-cluster --cluster-name tici-ai-cluster
aws ecs register-task-definition --cli-input-json file://task-definition.json
```

#### Google Cloud
```bash
# Deploy to Google Cloud Run
gcloud run deploy tici-ai-engine --image gcr.io/project/tici-ai-engine
```

#### Azure
```bash
# Deploy to Azure Container Instances
az container create --resource-group myResourceGroup --name tici-ai-engine --image tici-ai-engine:latest
```

## Support

For additional support:

1. Check the [FAQ](FAQ.md)
2. Review [troubleshooting guide](TROUBLESHOOTING.md)
3. Search existing [GitHub issues](https://github.com/ossamaym/tici-ai-engine/issues)
4. Create a new issue with detailed information
5. Contact the development team

## Next Steps

After successful installation:

1. **Training**: Follow the [Training Guide](TRAINING_GUIDE.md)
2. **Inference**: Review the [Inference Guide](INFERENCE_GUIDE.md)
3. **Integration**: Check the [API Documentation](API_REFERENCE.md)
4. **Customization**: Read the [Customization Guide](CUSTOMIZATION_GUIDE.md)

