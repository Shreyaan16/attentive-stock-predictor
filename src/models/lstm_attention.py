"""LSTM Model with Multi-Head Attention for Stock Price Prediction"""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """
    LSTM Model with Multi-Head Attention for time series forecasting
    
    Args:
        input_size (int): Number of input features (default: 1)
        hidden_size (int): Number of hidden units in LSTM (default: 64)
        num_heads (int): Number of attention heads (default: 4)
        dropout (float): Dropout rate (default: 0.5)
    """
    
    def __init__(self, input_size=1, hidden_size=64, num_heads=4, dropout=0.5):
        super().__init__()
        
        # First LSTM layer
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True)
        
        # Second LSTM layer
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        
        # Multi-Head Self-Attention layer
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,  # Must match LSTM hidden size
            num_heads=num_heads,     # Number of attention heads
            dropout=dropout,
            batch_first=True         # Match LSTM batch_first=True
        )
        
        # Layer Normalization (helps stabilize training)
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        # Dense layer
        self.fc1 = nn.Linear(hidden_size, 128)
        self.relu = nn.ReLU()
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.fc2 = nn.Linear(128, 1)
    
    def forward(self, x):
        """
        Forward pass through the model
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, input_size)
            
        Returns:
            torch.Tensor: Output predictions of shape (batch_size, 1)
        """
        # LSTM layers
        out, _ = self.lstm1(x)
        out, _ = self.lstm2(out)
        # out shape: (batch_size, seq_len, hidden_size)
        
        # Apply Multi-Head Self-Attention
        # In self-attention: query = key = value = out
        attn_output, attn_weights = self.multihead_attn(
            query=out,
            key=out,
            value=out
        )
        # attn_output shape: (batch_size, seq_len, hidden_size)
        # attn_weights shape: (batch_size, seq_len, seq_len)
        
        # Add residual connection and layer normalization
        out = self.layer_norm(out + attn_output)
        
        # Global average pooling across time dimension
        out = torch.mean(out, dim=1)  # (batch_size, hidden_size)
        
        # Dense layers
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out