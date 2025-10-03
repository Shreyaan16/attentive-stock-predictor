"""Training utilities and trainer class"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


class Trainer:
    """
    Trainer class for LSTM model training
    """
    
    def __init__(self, model, device='cpu', learning_rate=0.001):
        """
        Initialize trainer
        
        Args:
            model: PyTorch model to train
            device (str): Device to use for training
            learning_rate (float): Learning rate for optimizer
        """
        self.model = model
        self.device = device
        self.criterion = nn.L1Loss()  # MAE (Mean Absolute Error)
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.train_losses = []
        
    def train_epoch(self, train_loader):
        """
        Train for one epoch
        
        Args:
            train_loader: Training data loader
            
        Returns:
            float: Average loss for the epoch
        """
        self.model.train()
        epoch_loss = 0
        batch_count = 0
        
        for batch_X, batch_y in train_loader:
            # Forward pass
            outputs = self.model(batch_X)
            loss = self.criterion(outputs.squeeze(), batch_y)
            
            # Backward pass and optimization
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            epoch_loss += loss.item()
            batch_count += 1
        
        avg_loss = epoch_loss / batch_count
        return avg_loss
    
    def train(self, train_loader, epochs=70, verbose=True):
        """
        Train the model
        
        Args:
            train_loader: Training data loader
            epochs (int): Number of epochs to train
            verbose (bool): Whether to print training progress
            
        Returns:
            list: Training losses
        """
        if verbose:
            print("Starting training...")
            
        for epoch in range(epochs):
            avg_loss = self.train_epoch(train_loader)
            self.train_losses.append(avg_loss)
            
            if verbose:
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")
        
        if verbose:
            print("Training completed!")
            
        return self.train_losses
    
    def predict(self, X_test):
        """
        Make predictions on test data
        
        Args:
            X_test (torch.Tensor): Test data
            
        Returns:
            np.ndarray: Predictions
        """
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(X_test)
            predictions = predictions.cpu().numpy()
        return predictions