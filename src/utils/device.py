"""Device utility functions for PyTorch"""

import torch


def get_device():
    """
    Get the best available device (CUDA if available, otherwise CPU)
    
    Returns:
        torch.device: The device to use for training
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    return device