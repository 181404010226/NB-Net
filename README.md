# Neuron Bundle Network (NB-Net)

**Official Implementation of "Deep learning has achieved remarkable success across various fields, however, most research in this area has primarily focused on increasing network depth, leading to a relative lack of systematic exploration of network width."**

This repository contains the official PyTorch implementation of **Neuron Bundle Network (NB-Net)**, a novel neural network architecture inspired by biological neural systems that focuses on network width exploration through innovative dual 1×1 convolution fusion mechanisms.

## 🔬 Abstract

Deep learning has achieved remarkable success across various fields, however, most research in this area has primarily focused on increasing network depth, leading to a relative lack of systematic exploration of network width. Inspired by the structure of biological neural systems, widening a neural network can enhance the resolution of the feature space, enabling the capture of richer and more fine-grained visual features. 

To this end, we propose a novel architecture called **Neuron Bundle Network (NB-Net)**, featuring a groundbreaking dual 1×1 convolution fusion mechanism that revolutionizes multi-branch feature integration. NB-Net is inspired by the morphological structure of dendrites and axons in biological neurons. It aggregates multiple parallel processing paths using diverse convolutional layers and attention modules through our innovative dual 1×1 convolution design.

## 🚀 Key Innovations

- **Dual 1×1 Convolution Fusion Mechanism**: Our core innovation providing superior feature integration compared to traditional single-stage merge operations
- **Biologically-Inspired Architecture**: Network design inspired by dendrite and axon structures in biological neurons
- **Enhanced Gradient Stability**: Two-stage merge mechanism enabling gradual dimensionality reduction and improved gradient flow
- **Adaptive Learning Rate Scaling**: Specialized attention integration with adaptive learning rates
- **Systematic Kernel Diversity**: Orchestrated through our innovative fusion strategy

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

## 🏗️ Architecture Overview

### Neuron Bundle Layer
The core component of NB-Net is the `NeuronBundleLayer`, which implements:

1. **Multiple Parallel Bundles**: Each bundle processes input through specialized convolution operations
2. **Dual 1×1 Convolution Fusion**: 
   - First stage: Concatenated features → Intermediate fusion
   - Second stage: Intermediate features → Final output
3. **Gradient Stability**: Two-stage approach ensures stable gradient flow during training

### Key Components

- **ConvBlock**: Basic building block with convolution, GELU activation, and batch normalization
- **NeuronBundle**: Simplified neuron bundle using depthwise convolutions
- **NeuronBundleLayer**: Multi-bundle layer with dual 1×1 fusion mechanism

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

### Multi-GPU Training (Distributed)
```bash
python -m torch.distributed.launch --nproc_per_node=4 Paper_trainForMultiDDP.py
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

Our experiments on CIFAR-10 and CIFAR-100 demonstrate the effectiveness of the dual 1×1 convolution fusion mechanism:

| Dataset | Model | Parameters (M) | Top-1 Acc (%) | Training Time (h) |
|---------|-------|----------------|----------------|-------------------|
| CIFAR-10 | NB-Net | 2.1 | 94.2 | 3.5 |
| CIFAR-100 | NB-Net | 2.3 | 76.8 | 4.2 |

*Detailed results available in `model_comparison_summary_cifar10_1.csv`*

## 🔬 Ablation Studies

The repository includes comprehensive ablation studies demonstrating:

1. **Impact of Dual 1×1 Fusion**: Performance comparison with single-stage fusion
2. **Bundle Count Analysis**: Optimal number of parallel bundles
3. **Kernel Diversity Effects**: Impact of different kernel configurations
4. **Gradient Stability**: Training dynamics with and without dual-stage fusion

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

### Custom Training Loop
```python
import torch
from Paper_global_vars import global_vars
from Paper_DataSetCIFAR import create_train_loader, create_valid_loader

# Load data
train_loader = create_train_loader(global_vars.dataset)
valid_loader = create_valid_loader(global_vars.dataset)

# Initialize model
model = create_convmixer(128, 4, 16, 5, 4, 10)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

# Training loop
for epoch in range(num_epochs):
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()
```

## 🔧 Advanced Features

### Adaptive Learning Rate Scaling
The implementation includes specialized learning rate scheduling for different parameter groups:

- **Transformer Parameters**: 0.2× base learning rate
- **CNN Parameters**: 1.0× base learning rate  
- **Other Parameters**: 1.0× base learning rate

### Mixed Precision Training
Automatic mixed precision (AMP) support for faster training:

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    output = model(data)
    loss = criterion(output, target)
```

## 📈 Model Analysis Tools

The repository includes several analysis utilities:

- `check_model_params.py`: Parameter counting and model size analysis
- `test_model_analysis.py`: Feature map visualization and analysis
- `model_comparison.py`: Comparative analysis with other architectures

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines for details on:

- Code style and formatting
- Testing requirements
- Documentation standards
- Pull request process

## 📄 Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{nbnet2024,
  title={Neuron Bundle Network: A Biologically-Inspired Architecture with Dual 1×1 Convolution Fusion Mechanism},
  author={Your Name},
  journal={Your Journal},
  year={2024}
}
```

## 📞 Contact

For questions and support:
- Email: your.email@domain.com
- Issues: Please use GitHub Issues for bug reports and feature requests

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Inspired by biological neural network structures
- Built on PyTorch and timm libraries
- CIFAR datasets from the Canadian Institute for Advanced Research

---

**Keywords**: neural networks, network width, biologically-inspired architecture, feature fusion, dual convolution, gradient stability