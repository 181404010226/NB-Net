# NB-Net: A Biologically-Inspired Framework for Neural Network Width Expansion

**Official Implementation of "NB-Net: A Biologically-Inspired Framework for Neural Network Width Expansion"**

This repository contains the official PyTorch implementation of **Neuron Bundle Network (NB-Net)**, a revolutionary neural network architecture that fundamentally transforms multi-branch feature integration through our groundbreaking dual 1×1 convolution fusion mechanism.

## 📁 Repository Structure

```
FBTG/
├── Paper_NeuronBundle.py          # Core NB-Net implementation
├── Paper_trainForSingle.py        # Single GPU training script
├── Paper_trainForMultiDDP.py      # Multi-GPU distributed training
├── Paper_DataSetCIFAR.py         # CIFAR-10/100 data loading and preprocessing
├── Paper_global_vars.py          # Global configuration variables
├── bundleconv.py                  # Bundle convolution utilities
├── model_comparison.py           # Model comparison utilities
├── check_model_params.py         # Parameter counting and analysis
├── test_model_analysis.py        # Model analysis tools
├── model_comparison_summary_cifar10_1.csv  # Experimental results
└── README.md                      # This file
```

## 🛠️ Installation

### Requirements
- Python 3.8+
- PyTorch 1.12+
- torchvision
- timm
- CUDA (for GPU training)

### Setup
```bash
git clone https://github.com/yourusername/NB-Net.git
cd NB-Net
pip install torch torchvision timm
```

## 🚀 Quick Start

### Single GPU Training
```bash
python Paper_trainForSingle.py
```

### Configuration
All training parameters can be adjusted in `Paper_global_vars.py`:

```python
# Key parameters
num_epochs = 200
train_batch_size = 128
max_lr = 0.001
dataset = 'cifar10'  # or 'cifar100'
input_size = (3, 32, 32)
```

## 📊 Experimental Results

Our comprehensive experiments demonstrate the revolutionary impact of the dual 1×1 convolution fusion mechanism across multiple datasets:

### CIFAR-10 Results
| Model | Parameters (M) | Epochs | Top-1 Acc (%) |
|-------|----------------|--------|----------------|
| ResNet-101 | 44.5 | 300 | 94.48 |
| GoogLeNet | 6.6 | 300 | 94.84 |
| DenseNet-BC (k=24) | 15.3 | 300 | 94.81 |
| ResNeXt-29 (8x64d) | 25 | 300 | 96.35 |
| PyramidNet | 26.2 | 300 | 97.5 |
| WRN-28-10 | 36.5 | 300 | 97.4 |
| ResFRI | 25 | 300 | 97.94 |
| MSCNN | 25 | 300 | 97.2 |
| **NB-Net (64:32)** | **25** | **300** | **97.85** |
| **NB-Net (256:8)** | **100** | **1000** | **98.41** |

### ImageNet-1k Results
| Model | Parameters (M) | Epochs | Top-1 Acc (%) |
|-------|----------------|--------|----------------|
| ResNeXt-50 (32x4d) | 25 | 100 | 77.8 |
| WideNet | 25 | 100 | 78.1 |
| **NB-Net (64:32)** | **25** | **100** | **78.32** |

## 📖 Usage Examples

### Creating a NB-Net Model
```python
from Paper_NeuronBundle import create_convmixer

# Create NB-Net with specific configuration
model = create_convmixer(
    dim=128,           # Base dimension
    depth=4,           # Network depth
    num_bundles=16,    # Number of parallel bundles
    kernel_size=5,     # Convolution kernel size
    patch_size=4,      # Initial patch size
    num_classes=10     # Number of output classes
)
```

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Inspired by biological neural network structures
- Built on PyTorch and timm libraries
- CIFAR datasets from the Canadian Institute for Advanced Research

---

**Keywords**: neural networks, network width, biologically-inspired architecture, feature fusion, dual convolution, gradient stability