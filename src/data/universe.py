from typing import List, Dict

class UniverseBuilder:
    """
    Builds candidate universes for pairs trading.
    """
    
    # Standard SPDR Sector ETFs
    SECTOR_ETFS = {
        "Technology": ["XLK"],
        "Health Care": ["XLV"],
        "Financials": ["XLF"],
        "Consumer Discretionary": ["XLY"],
        "Communication Services": ["XLC"],
        "Industrials": ["XLI"],
        "Consumer Staples": ["XLP"],
        "Energy": ["XLE"],
        "Utilities": ["XLU"],
        "Real Estate": ["XLRE"],
        "Materials": ["XLB"]
    }
    
    # Highly correlated/cointegrated liquid ETFs for testing
    TEST_PAIRS = [
        ("EWA", "EWC"), # Australia vs Canada
        ("QQQ", "XLK"), # Nasdaq vs Tech
        ("SPY", "DIA"), # S&P 500 vs Dow
        ("GLD", "IAU"), # Gold
        ("SLV", "GLD"), # Silver vs Gold (historically linked)
        ("XOM", "CVX"), # Exxon vs Chevron
    ]

    def __init__(self):
        pass

    def get_sector_etfs(self) -> List[str]:
        """Returns a list of all major sector ETF tickers."""
        tickers = []
        for sector_tickers in self.SECTOR_ETFS.values():
            tickers.extend(sector_tickers)
        return tickers

    def get_test_pairs(self) -> List[tuple]:
        """Returns a list of known highly correlated pairs for initial testing."""
        return self.TEST_PAIRS

    def get_sp500_constituents(self, sector: str = None) -> List[str]:
        """
        Get S&P 500 constituents. 
        Note: Fetching current constituents introduces survivorship bias if backtesting historically.
        For production, use historical constituent data (e.g., from Sharadar).
        
        Args:
            sector (str, optional): Filter by sector name.
            
        Returns:
            List[str]: List of ticker symbols.
        """
        import pandas as pd
        
        # Read current constituents from Wikipedia
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        try:
            table = pd.read_html(url)[0]
            if sector:
                table = table[table['GICS Sector'] == sector]
            
            # Clean ticker symbols (e.g., BRK.B to BRK-B for yfinance)
            tickers = table['Symbol'].str.replace('.', '-', regex=False).tolist()
            return tickers
        except Exception as e:
            print(f"Failed to fetch S&P 500 constituents: {e}")
            return []
