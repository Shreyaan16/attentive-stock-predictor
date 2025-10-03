"""Visualization utilities for stock price prediction"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


class StockPlotter:
    """
    Plotting utilities for stock data and predictions
    """
    
    def __init__(self, figsize=(12, 8)):
        """
        Initialize plotter
        
        Args:
            figsize (tuple): Default figure size
        """
        self.figsize = figsize
        
    def plot_stock_data(self, data, title="Stock Data"):
        """
        Plot basic stock data (open, close, volume)
        
        Args:
            data (pd.DataFrame): Stock data
            title (str): Plot title
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(title)
        
        # Plot 1 - Open and Close Prices
        axes[0, 0].plot(data['date'], data['open'], label="Open", color="blue")
        axes[0, 0].plot(data['date'], data['close'], label="Close", color="red")
        axes[0, 0].set_title("Open-Close Price over Time")
        axes[0, 0].legend()
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2 - Trading Volume
        axes[0, 1].plot(data['date'], data['volume'], label="Volume", color="orange")
        axes[0, 1].set_title("Stock Volume over Time")
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3 - Close Price
        axes[1, 0].plot(data['date'], data['close'], color="blue")
        axes[1, 0].set_xlabel("Date")
        axes[1, 0].set_ylabel("Close")
        axes[1, 0].set_title("Close Price over Time")
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Plot 4 - Price Range (High - Low)
        price_range = data['high'] - data['low']
        axes[1, 1].plot(data['date'], price_range, color="green")
        axes[1, 1].set_xlabel("Date")
        axes[1, 1].set_ylabel("Price Range")
        axes[1, 1].set_title("Daily Price Range")
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    def plot_predictions(self, data, training_data_len, predictions, title="Stock Price Predictions"):
        """
        Plot training data, actual test data, and predictions
        
        Args:
            data (pd.DataFrame): Original stock data
            training_data_len (int): Length of training data
            predictions (np.ndarray): Model predictions
            title (str): Plot title
        """
        # Prepare data
        train = data[:training_data_len]
        test = data[training_data_len:].copy()
        
        # Ensure predictions length matches test data length
        if len(predictions) != len(test):
            # Adjust to the minimum length to avoid index errors
            min_length = min(len(predictions), len(test))
            test = test.iloc[:min_length].copy()
            predictions = predictions[:min_length]
        
        # Flatten predictions if needed
        if predictions.ndim > 1:
            predictions = predictions.flatten()
            
        test['Predictions'] = predictions
        
        plt.figure(figsize=self.figsize)
        plt.plot(train['date'], train['close'], label="Train (Actual)", color='blue')
        plt.plot(test['date'], test['close'], label="Test (Actual)", color='orange')
        plt.plot(test['date'], test['Predictions'], label="Predictions", color='red')
        plt.title(title)
        plt.xlabel("Date")
        plt.ylabel("Close Price")
        plt.legend()
        plt.xticks(rotation=45)
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    
    def plot_training_loss(self, train_losses, title="Training Loss Over Epochs"):
        """
        Plot training loss over epochs
        
        Args:
            train_losses (list): List of training losses
            title (str): Plot title
        """
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(train_losses) + 1), train_losses, marker='o')
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel("Loss (MAE)")
        plt.grid(True)
        plt.show()
    
    def plot_correlation_heatmap(self, data, title="Feature Correlation Heatmap"):
        """
        Plot correlation heatmap of numeric features
        
        Args:
            data (pd.DataFrame): Data with numeric columns
            title (str): Plot title
        """
        import seaborn as sns
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
        plt.title(title)
        plt.show()