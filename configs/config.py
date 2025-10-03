"""Configuration settings for the LSTM stock prediction model"""

import os
from pathlib import Path


class Config:
    """Configuration class for model parameters and paths"""
    
    # Data settings
    DATA_PATH = Path.cwd() / 'data' / 'MicrosoftStock.csv'
    SEQUENCE_LENGTH = 60
    TRAIN_SPLIT = 0.95
    
    # Model settings
    INPUT_SIZE = 1
    HIDDEN_SIZE = 64
    NUM_HEADS = 4
    DROPOUT = 0.5
    
    # Training settings
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    EPOCHS = 70
    
    # Device settings
    DEVICE = 'cuda'  # or 'cpu'
    
    # Output settings
    MODEL_SAVE_PATH = Path.cwd() / 'models' / 'lstm_attention_model.pth'
    PLOTS_SAVE_PATH = Path.cwd() / 'plots'
    
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories"""
        cls.MODEL_SAVE_PATH.parent.mkdir(exist_ok=True)
        cls.PLOTS_SAVE_PATH.mkdir(exist_ok=True)