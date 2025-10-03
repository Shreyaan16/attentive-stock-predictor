"""Data loading and preprocessing utilities"""

import torch
from torch.utils.data import Dataset, DataLoader as TorchDataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from datetime import datetime


class StockDataset(Dataset):
    """
    Custom Dataset class for stock data
    
    Args:
        X (torch.Tensor): Input sequences
        y (torch.Tensor): Target values
    """
    
    def __init__(self, X, y):
        self.X = X
        self.y = y
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class DataLoader:
    """
    Data loader class for stock price data
    """
    
    def __init__(self, data_path=None, sequence_length=60):
        """
        Initialize DataLoader
        
        Args:
            data_path (str): Path to the CSV file
            sequence_length (int): Length of input sequences
        """
        self.data_path = data_path
        self.sequence_length = sequence_length
        self.scaler = StandardScaler()
        
    def load_data(self, data_path=None):
        """
        Load data from CSV file
        
        Args:
            data_path (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded data
        """
            
        if data_path is None:
            # Default path relative to project root
            csv_path = Path.cwd().parent / 'data' / 'MicrosoftStock.csv'
        else:
            csv_path = Path(data_path)
            
        data = pd.read_csv(csv_path)
        data['date'] = pd.to_datetime(data['date'])
        return data
    
    def prepare_sequences(self, data, train_split=0.95):
        """
        Prepare sequences for training
        
        Args:
            data (pd.DataFrame): Stock data
            train_split (float): Training data split ratio
            
        Returns:
            tuple: (X_train, y_train, X_test, y_test, scaler, dataset)
        """
        # Filter close price data
        stock_close = data.filter(["close"])
        dataset = stock_close.values
        training_data_len = int(np.ceil(len(dataset) * train_split))
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(dataset)
        training_data = scaled_data[:training_data_len]
        
        # Create sequences
        X_train, y_train = [], []
        for i in range(self.sequence_length, len(training_data)):
            X_train.append(training_data[i-self.sequence_length:i, 0])
            y_train.append(training_data[i, 0])
        
        X_train, y_train = np.array(X_train), np.array(y_train)
        X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
        
        # Prepare test data
        test_data = scaled_data[training_data_len - self.sequence_length:]
        X_test, y_test = [], []
        
        # Create test sequences and corresponding targets
        for i in range(self.sequence_length, len(test_data)):
            X_test.append(test_data[i-self.sequence_length:i, 0])
            # The target is the actual value at the prediction point
            target_index = training_data_len - self.sequence_length + i
            if target_index < len(dataset):
                y_test.append(dataset[target_index, 0])
        
        X_test = np.array(X_test)
        y_test = np.array(y_test)
        X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
        
        # Ensure X_test and y_test have the same length
        min_length = min(len(X_test), len(y_test))
        X_test = X_test[:min_length]
        y_test = y_test[:min_length]
        
        return X_train, y_train, X_test, y_test, self.scaler, dataset
    
    def create_data_loaders(self, X_train, y_train, batch_size=32, device='cpu'):
        """
        Create PyTorch DataLoaders
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training targets
            batch_size (int): Batch size
            device (str): Device to move tensors to
            
        Returns:
            torch.utils.data.DataLoader: Training data loader
        """
        # Convert to PyTorch tensors and move to device
        X_train_tensor = torch.FloatTensor(X_train).to(device)
        y_train_tensor = torch.FloatTensor(y_train).to(device)
        
        # Create dataset and data loader
        train_dataset = StockDataset(X_train_tensor, y_train_tensor)
        train_loader = TorchDataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        return train_loader