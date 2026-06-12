import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Optional, Union

class DataLoader:
    """
    Wrapper for fetching and caching financial data, primarily using yfinance.
    """
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize the DataLoader.
        
        Args:
            data_dir (str, optional): Directory to cache downloaded data. 
                                      Defaults to None (no caching).
        """
        self.data_dir = data_dir
        # In a production environment, implement caching logic here.

    def fetch_daily_ohlcv(
        self, 
        tickers: Union[str, List[str]], 
        start_date: str, 
        end_date: str,
        adjust_prices: bool = True
    ) -> pd.DataFrame:
        """
        Fetch daily OHLCV data for given tickers.
        
        Args:
            tickers: A single ticker string or a list of ticker strings.
            start_date: Start date 'YYYY-MM-DD'
            end_date: End date 'YYYY-MM-DD'
            adjust_prices: Whether to return adjusted close prices.
            
        Returns:
            pd.DataFrame: MultiIndex DataFrame if multiple tickers, 
                          otherwise standard DataFrame.
        """
        if isinstance(tickers, str):
            tickers = [tickers]
            
        print(f"Fetching data for {len(tickers)} tickers from {start_date} to {end_date}...")
        
        # yf.download returns a MultiIndex DataFrame if len(tickers) > 1
        data = yf.download(
            tickers, 
            start=start_date, 
            end=end_date, 
            auto_adjust=adjust_prices, 
            progress=False
        )
        
        return data

    def get_close_prices(
        self, 
        tickers: Union[str, List[str]], 
        start_date: str, 
        end_date: str
    ) -> pd.DataFrame:
        """
        Helper method to fetch only the close (or adjusted close) prices.
        
        Returns:
            pd.DataFrame: DataFrame where columns are tickers and rows are dates.
        """
        data = self.fetch_daily_ohlcv(tickers, start_date, end_date)
        
        if len(data.columns.levels[0]) > 1 if isinstance(data.columns, pd.MultiIndex) else False:
            # If multiple tickers and auto_adjust=True, yf returns 'Close' which is adjusted
            if 'Close' in data.columns.levels[0]:
                 return data['Close']
            elif 'Adj Close' in data.columns.levels[0]:
                 return data['Adj Close']
        
        # Fallback for single ticker or flat index
        if 'Close' in data.columns:
            return data[['Close']]
        
        return data
