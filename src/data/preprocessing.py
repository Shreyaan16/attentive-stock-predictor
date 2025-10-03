"""Data preprocessing utilities"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from datetime import datetime


class DataPreprocessor:
    """
    Data preprocessing utilities for stock data
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
    
    def filter_by_date(self, data, start_date, end_date):
        """
        Filter data by date range
        
        Args:
            data (pd.DataFrame): Stock data
            start_date (datetime): Start date
            end_date (datetime): End date
            
        Returns:
            pd.DataFrame: Filtered data
        """
        data['date'] = pd.to_datetime(data['date'])
        filtered_data = data.loc[
            (data['date'] > start_date) &
            (data['date'] < end_date)
        ]
        return filtered_data
    
    def get_numeric_columns(self, data):
        """
        Get numeric columns from dataframe
        
        Args:
            data (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with only numeric columns
        """
        return data.select_dtypes(include=["int64", "float64"])
    
    def scale_data(self, data):
        """
        Scale data using StandardScaler
        
        Args:
            data (np.ndarray): Data to scale
            
        Returns:
            np.ndarray: Scaled data
        """
        return self.scaler.fit_transform(data)
    
    def inverse_transform(self, data):
        """
        Inverse transform scaled data
        
        Args:
            data (np.ndarray): Scaled data
            
        Returns:
            np.ndarray: Original scale data
        """
        return self.scaler.inverse_transform(data)