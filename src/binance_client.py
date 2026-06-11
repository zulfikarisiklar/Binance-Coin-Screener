"""
Binance Futures API client with retry logic and caching
"""
import time
import requests
from typing import List, Dict, Optional, Any
from datetime import datetime, timedelta
import config


class BinanceAPIError(RuntimeError):
    """Raised when the Binance Futures API request cannot be completed."""


class BinanceClient:
    """Robust Binance Futures API client"""

    def __init__(self):
        self.base_url = config.BINANCE_API_BASE
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
        self._cache = {}
        self._cache_ttl = {}

    def _request(self, endpoint: str, params: Optional[Dict] = None,
                 retries: int = config.MAX_RETRIES) -> Any:
        """Make API request with retry logic"""
        url = f"{self.base_url}{endpoint}"
        max_attempts = max(1, retries)
        last_error = None

        for attempt in range(max_attempts):
            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=config.REQUEST_TIMEOUT
                )

                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 429:  # Rate limit
                    wait_time = int(response.headers.get('Retry-After', config.RETRY_DELAY * (attempt + 1)))
                    last_error = BinanceAPIError(
                        f"Rate limited fetching {endpoint}; retrying in {wait_time}s"
                    )
                    time.sleep(wait_time)
                elif response.status_code >= 500:  # Server error
                    last_error = BinanceAPIError(
                        f"Server error {response.status_code} fetching {endpoint}"
                    )
                    time.sleep(config.RETRY_DELAY * (attempt + 1))
                else:
                    # Client error, don't retry
                    raise BinanceAPIError(
                        f"Client error {response.status_code} fetching {endpoint}: {response.text[:200]}"
                    )

            except requests.exceptions.RequestException as e:
                last_error = e
                if attempt == max_attempts - 1:
                    raise BinanceAPIError(f"Request failed fetching {endpoint}: {e}") from e
                time.sleep(config.RETRY_DELAY * (attempt + 1))

        raise BinanceAPIError(
            f"Failed to fetch {endpoint} after {max_attempts} attempt(s): {last_error}"
        )

    def get_exchange_info(self) -> Dict:
        """Get exchange information (cached for 1 hour)"""
        cache_key = 'exchange_info'

        if cache_key in self._cache:
            if datetime.now() < self._cache_ttl[cache_key]:
                return self._cache[cache_key]

        data = self._request('/fapi/v1/exchangeInfo')
        self._cache[cache_key] = data
        self._cache_ttl[cache_key] = datetime.now() + timedelta(hours=1)

        return data

    def get_usdt_symbols(self, min_volume: float = config.MIN_QUOTE_VOLUME) -> List[str]:
        """Get all USDT perpetual futures symbols with sufficient volume"""
        exchange_info = self.get_exchange_info()
        symbols = []

        for symbol_info in exchange_info['symbols']:
            if (symbol_info['symbol'].endswith('USDT') and
                symbol_info['contractType'] == 'PERPETUAL' and
                symbol_info['status'] == 'TRADING'):
                symbols.append(symbol_info['symbol'])

        # Filter by volume (using 24h ticker)
        filtered_symbols = []
        ticker_data = self.get_24h_ticker()
        ticker_map = {t['symbol']: float(t['quoteVolume']) for t in ticker_data}

        for symbol in symbols:
            if ticker_map.get(symbol, 0) >= min_volume:
                filtered_symbols.append(symbol)

        return filtered_symbols

    def get_24h_ticker(self) -> List[Dict]:
        """Get 24-hour ticker data for all symbols"""
        return self._request('/fapi/v1/ticker/24hr')

    def get_klines(self, symbol: str, interval: str = config.TIMEFRAME,
                   limit: int = config.KLINE_LIMIT) -> List[List]:
        """
        Get klines/candlestick data

        Returns: List of [
            open_time, open, high, low, close, volume,
            close_time, quote_volume, trades, taker_buy_base, taker_buy_quote, ignore
        ]
        """
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }

        return self._request('/fapi/v1/klines', params=params)

    def get_current_price(self, symbol: str) -> float:
        """Get current mark price for a symbol"""
        data = self._request('/fapi/v1/premiumIndex', params={'symbol': symbol})
        return float(data['markPrice'])

    def get_ticker(self, symbol: str) -> Dict:
        """Get 24hr ticker for a symbol"""
        data = self._request('/fapi/v1/ticker/24hr', params={'symbol': symbol})
        return data

    def ping(self) -> bool:
        """Test connectivity"""
        try:
            self._request('/fapi/v1/ping')
            return True
        except BinanceAPIError:
            return False

    def get_server_time(self) -> int:
        """Get server time"""
        data = self._request('/fapi/v1/time')
        return data['serverTime']
