"""
Neuron Bundle Network (NB-Net) Implementation

This module implements the core components of NB-Net, a biologically-inspired
neural network architecture featuring dual 1×1 convolution fusion mechanisms.

Key Components:
- ConvBlock: Basic building block with convolution, activation, and normalization
- NeuronBundle: Individual neuron bundle with specialized convolution operations
- NeuronBundleLayer: Multi-bundle layer with dual 1×1 fusion mechanism
- create_convmixer: Factory function to create complete NB-Net models
"""

import torch
import torch.nn as nn
from typing import List, Optional


class ConvBlock(nn.Module):
    """
    Basic convolution block with convolution, activation, and batch normalization.
    
    This is the fundamental building block used throughout NB-Net, providing
    a standardized way to apply convolution operations with proper normalization
    and activation functions.
    
    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        **kwargs: Additional arguments passed to Conv2d layer
    """
    def __init__(self, in_channels: int, out_channels: int, **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv = nn.Conv2d(in_channels, out_channels, **kwargs)
        self.activation = nn.GELU()  # GELU activation for better gradient flow
        self.batchnorm = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: Conv -> GELU -> BatchNorm"""
        out = self.batchnorm(self.activation(self.conv(x)))
        return out


class NeuronBundle(nn.Module):
    """
    Individual neuron bundle inspired by biological neural structures.
    
    This component represents a single processing unit within the NB-Net
    architecture, using depthwise convolutions to process features while
    maintaining computational efficiency.
    
    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Size of the convolution kernel (default: 3)
        **kwargs: Additional arguments for convolution layer
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Use depthwise convolution for efficient feature processing
        self.layer = ConvBlock(
            in_channels, 
            out_channels, 
            kernel_size=kernel_size,
            padding=kernel_size//2,
            groups=in_channels  # Depthwise convolution
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the neuron bundle."""
        return self.layer(x)


class NeuronBundleLayer(nn.Module):
    """
    Multi-bundle layer implementing the core NB-Net architecture.
    
    This layer contains multiple parallel neuron bundles and implements the
    innovative dual 1×1 convolution fusion mechanism. The design is inspired
    by the parallel processing capabilities of biological neural networks.
    
    Key Features:
    - Multiple parallel processing paths (bundles)
    - Dual-stage 1×1 convolution fusion for stable gradient flow
    - Biologically-inspired parallel processing
    
    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        kernel_size (int): Kernel size for bundle convolutions
        num_bundles (int): Number of parallel bundles
        **kwargs: Additional arguments
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, 
                 num_bundles: int, **kwargs):
        super().__init__()
        
        # Create multiple parallel neuron bundles
        self.bundles = nn.ModuleList([
            NeuronBundle(in_channels, in_channels, kernel_size=kernel_size) 
            for _ in range(num_bundles)
        ])
        
        # Dual 1×1 convolution fusion mechanism
        # Stage 1: Reduce concatenated features to intermediate representation
        self.merge1 = ConvBlock(
            in_channels * num_bundles, 
            in_channels, 
            kernel_size=1
        )
        
        # Stage 2: Final fusion to output channels
        self.merge2 = ConvBlock(
            in_channels, 
            out_channels, 
            kernel_size=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass implementing dual 1×1 convolution fusion.
        
        Process:
        1. Parallel processing through multiple bundles
        2. Concatenate all bundle outputs
        3. First 1×1 convolution for intermediate fusion
        4. Second 1×1 convolution for final output
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            torch.Tensor: Fused output from all bundles
        """
        # Parallel processing through all bundles
        bundle_outputs = []
        
        for bundle in self.bundles:
            bundle_output = bundle(x)
            bundle_outputs.append(bundle_output)
            
        # Dual 1×1 convolution fusion mechanism
        # Stage 1: Concatenate and reduce dimensionality
        concatenated = torch.cat(bundle_outputs, dim=1)
        intermediate = self.merge1(concatenated)
        
        # Stage 2: Final fusion to output channels
        final_output = self.merge2(intermediate)
        
        return final_output


def create_convmixer(
    dim: int, 
    depth: int, 
    num_bundles: int, 
    kernel_size: int = 5, 
    patch_size: int = 7, 
    num_classes: int = 1000
) -> nn.Sequential:
    """
    Factory function to create a complete NB-Net model.
    
    This function constructs a ConvMixer-style architecture enhanced with
    Neuron Bundle layers, implementing the dual 1×1 convolution fusion
    mechanism throughout the network.
    
    Architecture:
    1. Initial patch embedding layer
    2. Multiple stages with NeuronBundleLayer blocks
    3. Progressive channel expansion with pooling
    4. Global average pooling and classification head
    
    Args:
        dim (int): Base dimension (number of channels)
        depth (int): Number of stages in the network
        num_bundles (int): Number of parallel bundles in each NeuronBundleLayer
        kernel_size (int): Kernel size for bundle convolutions (default: 5)
        patch_size (int): Patch size for initial embedding (default: 7)
        num_classes (int): Number of output classes (default: 1000)
        
    Returns:
        nn.Sequential: Complete NB-Net model
        
    Example:
        >>> model = create_convmixer(
        ...     dim=128, depth=4, num_bundles=16, 
        ...     kernel_size=5, patch_size=4, num_classes=10
        ... )
        >>> print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    """
    def create_bundle_block(in_dim: int, out_dim: int) -> nn.Module:
        """
        Create a NeuronBundleLayer block.
        
        Args:
            in_dim (int): Input dimension
            out_dim (int): Output dimension
            
        Returns:
            nn.Module: NeuronBundleLayer instance
        """
        return NeuronBundleLayer(
                in_dim, out_dim,
                kernel_size=kernel_size,
                num_bundles=num_bundles,
                groups=in_dim,
                padding="same"
        )

    # Initialize with patch embedding layer
    # This layer converts input patches into feature representations
    layers: List[nn.Module] = [
        ConvBlock(3, dim, kernel_size=patch_size, stride=patch_size)
    ]

    # Build the main network backbone
    for stage in range(depth):
        # Add same-dimension bundle block for feature refinement
        layers.append(create_bundle_block(dim, dim))
        
        # Add dimension expansion block and pooling for hierarchical features
        layers.extend([
            create_bundle_block(dim, dim * 2),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ])
        
        # Double the dimension for the next stage
        dim *= 2

    # Add classification head
    layers.extend([
        nn.AdaptiveAvgPool2d((1, 1)),  # Global average pooling
        nn.Flatten(),                   # Flatten for linear layer
        nn.Linear(dim, num_classes)     # Final classification layer
    ])

    return nn.Sequential(*layers)