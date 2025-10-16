"""
Global configuration variables for NB-Net (Neuron Bundle Network) training.

This module contains all the hyperparameters and configuration settings
for training the NB-Net model on CIFAR-10/100 datasets.
"""

import torch
import os

class GlobalVars:
    """Global configuration class for NB-Net training parameters."""
    
    def __init__(self):
        # Training Configuration
        self.num_epochs = 300
        self.max_lr = 0.0005
        self.train_batch_size = 64 // max(1, torch.cuda.device_count())
        self.test_batch_size = 64
        
        # Model Configuration
        self.input_size = (3, 32, 32)  # CIFAR-10/100 input size
        # self.input_size = (3, 224, 224)  # For ImageNet or larger inputs
        
        # Dataset Configuration
        self.dataset = 'cifar10'  # Options: 'cifar10', 'cifar100'
        
        # Optimizer Configuration
        self.optimizer = 'AdamW'  # Options: 'AdamW', 'SGD', 'Adam'
        
        # Model Saving Configuration
        # Automatically detect the best available path for model saving
        if os.path.exists("/root/autodl-tmp"):
            self.save_path = "/root/autodl-tmp/nb_net_models"
        elif os.path.exists("/hy-tmp"):
            self.save_path = "/hy-tmp/nb_net_models"
        else:
            self.save_path = "./saved_models"
        
        # Debug Configuration
        self.debug = True
        self.debug_period = 10  # Print debug info every N batches
        
        # NB-Net Specific Configuration
        self.nb_net_dim = 128        # Base dimension for NB-Net
        self.nb_net_depth = 4        # Network depth
        self.nb_net_bundles = 16     # Number of parallel bundles
        self.nb_net_kernel_size = 5  # Convolution kernel size
        self.nb_net_patch_size = 4   # Initial patch size

# Global instance
global_vars = GlobalVars()