# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import abc
import sys
import copy
import time
import datetime
import importlib
from abc import ABC
import multiprocessing
from pathlib import Path
from typing import Iterable

import fire
import requests
import numpy as np
import pandas as pd
from loguru import logger
from yahooquery import Ticker
from dateutil.tz import tzlocal

import qlib
from qlib.data import D
from qlib.tests.data import GetData
from qlib.utils import code_to_fname, fname_to_code, exists_qlib_data
from qlib.constant import REG_CN as REGION_CN

CUR_DIR = Path(__file__).resolve().parent
sys.path.append(str(CUR_DIR.parent.parent))

from dump_bin import DumpDataUpdate
from data_collector.base import BaseCollector, BaseNormalize, BaseRun, Normalize
from data_collector.utils import (
    deco_retry,
    get_calendar_list,
    get_hs_stock_symbols,
    get_us_stock_symbols,
    get_in_stock_symbols,
    get_br_stock_symbols,
    generate_minutes_calendar_from_daily,
    calc_adjusted_price,
)

INDEX_BENCH_URL = "http://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.{index_code}&fields1=f1%2Cf2%2Cf3%2Cf4%2Cf5&fields2=f51%2Cf52%2Cf53%2Cf54%2Cf55%2Cf56%2Cf57%2Cf58&klt=101&fqt=0&beg={begin}&end={end}"


class YahooCollector(BaseCollector):
    retry = 5  # Configuration attribute.  How many times will it try to re-request the data if the network fails.

    def __init__(
        self,
        save_dir: [str, Path],
        start=None,
        end=None,
        interval="1d",
        max_workers=4,
        max_collector_count=2,
        delay=0,
        check_data_length: int = None,
        limit_nums: int = None,
    ):
        """

        Parameters
        ----------
        save_dir: str
            stock save dir
        max_workers: int
            workers, default 4
        max_collector_count: int
            default 2
        delay: float
            time.sleep(delay), default 0
        interval: str
            freq, value from [1min, 5min, 15min, 30min, 1h, 1d], default 1d
        start: str
            start datetime, default None
        end: str
            end datetime, default None
        check_data_length: int
            check data length, by default None
        limit_nums: int
            using for debug, by default None
        """
        super(YahooCollector, self).__init__(
            save_dir=save_dir,
            start=start,
            end=end,
            interval=interval,
            max_workers=max_workers,
            max_collector_count=max_collector_count,
            delay=delay,
            check_data_length=check_data_length,
            limit_nums=limit_nums,
        )

        self.init_datetime()

    def init_datetime(self):
        if self.interval == self.INTERVAL_1min:
            # Convert DEFAULT_START_DATETIME_1MIN to Timestamp for comparison
            default_start = pd.Timestamp(self.DEFAULT_START_DATETIME_1MIN)
            self.start_datetime = max(self.start_datetime, default_start)
        elif self.interval in [self.INTERVAL_5min, self.INTERVAL_15min, self.INTERVAL_30min, self.INTERVAL_1h]:
            # Use same default start as 1min for intraday intervals
            # Convert DEFAULT_START_DATETIME_1MIN to Timestamp for comparison
            default_start = pd.Timestamp(self.DEFAULT_START_DATETIME_1MIN)
            self.start_datetime = max(self.start_datetime, default_start)
        elif self.interval == self.INTERVAL_1d:
            pass
        else:
            raise ValueError(f"interval error: {self.interval}")

        self.start_datetime = self.convert_datetime(self.start_datetime, self._timezone)
        self.end_datetime = self.convert_datetime(self.end_datetime, self._timezone)

    @staticmethod
    def convert_datetime(dt: [pd.Timestamp, datetime.date, str], timezone):
        try:
            dt = pd.Timestamp(dt, tz=timezone).timestamp()
            dt = pd.Timestamp(dt, tz=tzlocal(), unit="s")
        except ValueError as e:
            pass
        return dt

    @property
    @abc.abstractmethod
    def _timezone(self):
        raise NotImplementedError("rewrite get_timezone")

    @staticmethod
    def get_data_from_remote(symbol, interval, start, end, show_1min_logging: bool = False):
        error_msg = f"{symbol}-{interval}-{start}-{end}"

        def _show_logging_func():
            if interval in [YahooCollector.INTERVAL_1min, "1m", "1min"] and show_1min_logging:
                logger.warning(f"{error_msg}:{_resp}")

        # Map Qlib interval names to Yahoo Finance interval names
        interval_map = {
            "1min": "1m",
            "1m": "1m",
            "5min": "5m",
            "5m": "5m",
            "15min": "15m",
            "15m": "15m",
            "30min": "30m",
            "30m": "30m",
            "1h": "1h",
            "60m": "1h",
            "1d": "1d",
        }
        interval = interval_map.get(interval.lower(), interval)
        try:
            _resp = Ticker(symbol, asynchronous=False).history(interval=interval, start=start, end=end)
            if isinstance(_resp, pd.DataFrame):
                return _resp.reset_index()
            elif isinstance(_resp, dict):
                _temp_data = _resp.get(symbol, {})
                if isinstance(_temp_data, str) or (
                    isinstance(_resp, dict) and _temp_data.get("indicators", {}).get("quote", None) is None
                ):
                    _show_logging_func()
            else:
                _show_logging_func()
        except Exception as e:
            logger.warning(
                f"get data error: {symbol}--{start}--{end}"
                + "Your data request fails. This may be caused by your firewall (e.g. GFW). Please switch your network if you want to access Yahoo! data"
            )

    def get_data(
        self, symbol: str, interval: str, start_datetime: pd.Timestamp, end_datetime: pd.Timestamp
    ) -> pd.DataFrame:
        @deco_retry(retry_sleep=self.delay, retry=self.retry)
        def _get_simple(start_, end_):
            self.sleep()
            # Map interval to Yahoo Finance format
            interval_map = {
                self.INTERVAL_1min: "1m",
                self.INTERVAL_5min: "5m",
                self.INTERVAL_15min: "15m",
                self.INTERVAL_30min: "30m",
                self.INTERVAL_1h: "1h",
                self.INTERVAL_1d: "1d",
            }
            _remote_interval = interval_map.get(interval, interval)
            resp = self.get_data_from_remote(
                symbol,
                interval=_remote_interval,
                start=start_,
                end=end_,
            )
            if resp is None or resp.empty:
                raise ValueError(
                    f"get data error: {symbol}--{start_}--{end_}" + "The stock may be delisted, please check"
                )
            return resp

        _result = None
        if interval == self.INTERVAL_1d:
            try:
                _result = _get_simple(start_datetime, end_datetime)
            except ValueError as e:
                pass
        elif interval in [self.INTERVAL_1min, self.INTERVAL_5min, self.INTERVAL_15min, self.INTERVAL_30min, self.INTERVAL_1h]:
            # For intraday intervals, chunk requests to avoid API limits
            # Use 7 days for 1min, longer periods for larger intervals
            chunk_days_map = {
                self.INTERVAL_1min: 7,
                self.INTERVAL_5min: 30,
                self.INTERVAL_15min: 60,
                self.INTERVAL_30min: 90,
                self.INTERVAL_1h: 180,
            }
            chunk_days = chunk_days_map.get(interval, 7)
            _res = []
            _start = self.start_datetime
            while _start < self.end_datetime:
                _tmp_end = min(_start + pd.Timedelta(days=chunk_days), self.end_datetime)
                try:
                    _resp = _get_simple(_start, _tmp_end)
                    _res.append(_resp)
                except ValueError as e:
                    pass
                _start = _tmp_end
            if _res:
                _result = pd.concat(_res, sort=False).sort_values(["symbol", "date"])
        else:
            raise ValueError(f"cannot support {self.interval}")
        return pd.DataFrame() if _result is None else _result

    def collector_data(self):
        """collector data"""
        super(YahooCollector, self).collector_data()
        self.download_index_data()

    @abc.abstractmethod
    def download_index_data(self):
        """download index data"""
        raise NotImplementedError("rewrite download_index_data")


class YahooCollectorCN(YahooCollector, ABC):
    def get_instrument_list(self):
        logger.info("get HS stock symbols......")
        symbols = get_hs_stock_symbols()
        logger.info(f"get {len(symbols)} symbols.")
        return symbols

    def normalize_symbol(self, symbol):
        symbol_s = symbol.split(".")
        symbol = f"sh{symbol_s[0]}" if symbol_s[-1] == "ss" else f"sz{symbol_s[0]}"
        return symbol

    @property
    def _timezone(self):
        return "Asia/Shanghai"


class YahooCollectorCN1d(YahooCollectorCN):
    def download_index_data(self):
        # TODO: from MSN
        _format = "%Y%m%d"
        _begin = self.start_datetime.strftime(_format)
        _end = self.end_datetime.strftime(_format)
        for _index_name, _index_code in {"csi300": "000300", "csi100": "000903", "csi500": "000905"}.items():
            logger.info(f"get bench data: {_index_name}({_index_code})......")
            try:
                df = pd.DataFrame(
                    map(
                        lambda x: x.split(","),
                        requests.get(
                            INDEX_BENCH_URL.format(index_code=_index_code, begin=_begin, end=_end), timeout=None
                        ).json()["data"]["klines"],
                    )
                )
            except Exception as e:
                logger.warning(f"get {_index_name} error: {e}")
                continue
            df.columns = ["date", "open", "close", "high", "low", "volume", "money", "change"]
            df["date"] = pd.to_datetime(df["date"])
            df = df.astype(float, errors="ignore")
            df["adjclose"] = df["close"]
            df["symbol"] = f"sh{_index_code}"
            _path = self.save_dir.joinpath(f"sh{_index_code}.csv")
            if _path.exists():
                _old_df = pd.read_csv(_path)
                df = pd.concat([_old_df, df], sort=False)
            df.to_csv(_path, index=False)
            time.sleep(5)


class YahooCollectorCN1min(YahooCollectorCN):
    def get_instrument_list(self):
        symbols = super(YahooCollectorCN1min, self).get_instrument_list()
        return symbols + ["000300.ss", "000905.ss", "000903.ss"]

    def download_index_data(self):
        pass


class YahooCollectorUS(YahooCollector, ABC):
    def get_instrument_list(self):
        # CUSTOM_SYMBOLS_PATCH: Allow custom symbols via environment variable
        import os
        custom_symbols = os.environ.get('QLIB_CUSTOM_SYMBOLS')
        if custom_symbols:
            symbols = custom_symbols.split(',') + [
                "^GSPC",
                "^NDX",
                "^DJI",
            ]
            logger.info(f"Using custom symbols: {len(symbols)} symbols")
            return symbols
        
        logger.info("get US stock symbols......")
        
        # Try to get symbols from S&P 500 list using multiple methods
        try:
            logger.info("Attempting to fetch S&P 500 symbols...")
            
            # Method 1: Try Wikipedia with lxml parser
            try:
                from io import StringIO
                url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    # Try with lxml first (faster)
                    try:
                        tables = pd.read_html(StringIO(response.text), flavor='lxml')
                    except:
                        # Fallback to html5lib
                        tables = pd.read_html(StringIO(response.text), flavor='html5lib')
                    
                    if tables:
                        sp500_df = tables[0]
                        if 'Symbol' in sp500_df.columns:
                            sp500_symbols = sp500_df['Symbol'].tolist()
                            logger.info(f"Successfully fetched {len(sp500_symbols)} S&P 500 symbols from Wikipedia")
                            
                            # Add major indices
                            symbols = sp500_symbols + [
                                "^GSPC",  # S&P 500 index
                                "^NDX",   # NASDAQ 100 index
                                "^DJI",   # Dow Jones index
                            ]
                            logger.info(f"Total symbols: {len(symbols)}")
                            return symbols
            except Exception as e1:
                logger.warning(f"Wikipedia method failed: {e1}")
            
            # Method 2: Try direct CSV from GitHub or other reliable source
            try:
                # Use a GitHub gist or raw CSV file with S&P 500 symbols
                csv_url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
                response = requests.get(csv_url, timeout=10)
                if response.status_code == 200:
                    df = pd.read_csv(StringIO(response.text))
                    if 'Symbol' in df.columns:
                        sp500_symbols = df['Symbol'].tolist()
                        logger.info(f"Successfully fetched {len(sp500_symbols)} S&P 500 symbols from GitHub")
                        symbols = sp500_symbols + ["^GSPC", "^NDX", "^DJI"]
                        logger.info(f"Total symbols: {len(symbols)}")
                        return symbols
            except Exception as e2:
                logger.warning(f"GitHub CSV method failed: {e2}")
                
        except Exception as e:
            logger.warning(f"Failed to fetch S&P 500 symbols: {e}")
        
        # Fallback: Try original method
        try:
            symbols = get_us_stock_symbols() + [
                "^GSPC",
                "^NDX",
                "^DJI",
            ]
            logger.info(f"get {len(symbols)} symbols from original method.")
            return symbols
        except Exception as e:
            logger.error(f"Failed to fetch symbols from original method: {e}")
            logger.error("Trying to use existing Qlib instruments as fallback...")
            
            # Final fallback: Use existing Qlib instruments
            try:
                import qlib
                from qlib.config import REG_US
                from qlib.data import D
                
                qlib_data_path = os.environ.get('QLIB_DATA_PATH', '~/.qlib/qlib_data/us_data')
                qlib.init(provider_uri=qlib_data_path, region=REG_US)
                instruments = D.instruments('all')
                
                # Filter out non-stock symbols
                stock_symbols = [s for s in instruments if not s.startswith('^') and s not in ['market', 'filter_pipe']]
                
                if stock_symbols:
                    symbols = stock_symbols + ["^GSPC", "^NDX", "^DJI"]
                    logger.info(f"Using {len(stock_symbols)} existing Qlib instruments")
                    return symbols
            except Exception as e2:
                logger.error(f"Failed to get existing instruments: {e2}")
            
            logger.error("All methods failed. Set QLIB_CUSTOM_SYMBOLS environment variable with comma-separated symbols")
            raise ValueError("Could not fetch symbol list. Please set QLIB_CUSTOM_SYMBOLS environment variable.")

    def download_index_data(self):
        pass

    def normalize_symbol(self, symbol):
        return code_to_fname(symbol).upper()

    @property
    def _timezone(self):
        return "America/New_York"


class YahooCollectorUS1d(YahooCollectorUS):
    pass


class YahooCollectorUS1min(YahooCollectorUS):
    pass


class YahooCollectorUS5min(YahooCollectorUS):
    pass


class YahooCollectorUS15min(YahooCollectorUS):
    pass


class YahooCollectorUS30min(YahooCollectorUS):
    pass


class YahooCollectorUS1h(YahooCollectorUS):
    pass


class YahooCollectorIN(YahooCollector, ABC):
    def get_instrument_list(self):
        logger.info("get INDIA stock symbols......")
        symbols = get_in_stock_symbols()
        logger.info(f"get {len(symbols)} symbols.")
        return symbols

    def download_index_data(self):
        pass

    def normalize_symbol(self, symbol):
        return code_to_fname(symbol).upper()

    @property
    def _timezone(self):
        return "Asia/Kolkata"


class YahooCollectorIN1d(YahooCollectorIN):
    pass


class YahooCollectorIN1min(YahooCollectorIN):
    pass


class YahooCollectorBR(YahooCollector, ABC):
    def retry(cls):  # pylint: disable=E0213
        """
        The reason to use retry=2 is due to the fact that
        Yahoo Finance unfortunately does not keep track of some
        Brazilian stocks.

        Therefore, the decorator deco_retry with retry argument
        set to 5 will keep trying to get the stock data up to 5 times,
        which makes the code to download Brazilians stocks very slow.

        In future, this may change, but for now
        I suggest to leave retry argument to 1 or 2 in
        order to improve download speed.

        To achieve this goal an abstract attribute (retry)
        was added into YahooCollectorBR base class
        """
        raise NotImplementedError

    def get_instrument_list(self):
        logger.info("get BR stock symbols......")
        symbols = get_br_stock_symbols() + [
            "^BVSP",
        ]
        logger.info(f"get {len(symbols)} symbols.")
        return symbols

    def download_index_data(self):
        pass

    def normalize_symbol(self, symbol):
        return code_to_fname(symbol).upper()

    @property
    def _timezone(self):
        return "Brazil/East"


class YahooCollectorBR1d(YahooCollectorBR):
    retry = 2


class YahooCollectorBR1min(YahooCollectorBR):
    retry = 2


class YahooNormalize(BaseNormalize):
    COLUMNS = ["open", "close", "high", "low", "volume"]
    DAILY_FORMAT = "%Y-%m-%d"

    @staticmethod
    def calc_change(df: pd.DataFrame, last_close: float) -> pd.Series:
        df = df.copy()
        _tmp_series = df["close"].ffill()
        _tmp_shift_series = _tmp_series.shift(1)
        if last_close is not None:
            _tmp_shift_series.iloc[0] = float(last_close)
        change_series = _tmp_series / _tmp_shift_series - 1
        return change_series

    @staticmethod
    def normalize_yahoo(
        df: pd.DataFrame,
        calendar_list: list = None,
        date_field_name: str = "date",
        symbol_field_name: str = "symbol",
        last_close: float = None,
    ):
        if df.empty:
            return df
        
        # Get first valid index for symbol field
        first_valid_idx = df[symbol_field_name].first_valid_index()
        if first_valid_idx is None:
            logger.warning(f"DataFrame has no valid {symbol_field_name} values, skipping normalization")
            return pd.DataFrame()
        symbol = df.loc[first_valid_idx, symbol_field_name]
        
        # Validate symbol is not None/NaN
        if pd.isna(symbol) or symbol is None:
            logger.warning(f"Symbol is None/NaN in DataFrame, skipping normalization")
            return pd.DataFrame()
        columns = copy.deepcopy(YahooNormalize.COLUMNS)
        df = df.copy()
        df.set_index(date_field_name, inplace=True)
        # Handle mixed date formats (date-only vs datetime strings)
        try:
            df.index = pd.to_datetime(df.index, format='mixed', errors='coerce')
        except (ValueError, TypeError):
            # Fallback: try without format specification
            df.index = pd.to_datetime(df.index, errors='coerce')
        # Remove any NaT values that couldn't be parsed
        df = df[~df.index.isna()]
        # Ensure index is DatetimeIndex before calling tz_localize
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors='coerce')
            df = df[~df.index.isna()]
        # Remove timezone info if present
        if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df = df[~df.index.duplicated(keep="first")]
        if calendar_list is not None:
            # Convert calendar_list to timezone-naive Timestamps
            calendar_ts_list = []
            for cal in calendar_list:
                if isinstance(cal, pd.Timestamp):
                    cal_ts = cal.tz_localize(None) if cal.tz is not None else cal
                else:
                    cal_ts = pd.to_datetime(cal)
                    if cal_ts.tz is not None:
                        cal_ts = cal_ts.tz_localize(None)
                # Only normalize if the calendar timestamp is at midnight (daily data)
                # For intraday data, preserve the time component
                if cal_ts.hour == 0 and cal_ts.minute == 0 and cal_ts.second == 0:
                    calendar_ts_list.append(cal_ts.normalize())
                else:
                    calendar_ts_list.append(cal_ts)
            
            # Use Timestamp for slicing - preserve time component for intraday data
            min_date = pd.Timestamp(df.index.min())
            max_date = pd.Timestamp(df.index.max())
            
            # For intraday data, check if we need to extend the calendar
            # If data has dates beyond the calendar, generate additional calendar entries
            if min_date.hour != 0 or min_date.minute != 0:
                # Intraday data - check if we need to extend calendar
                data_dates = set(pd.to_datetime(df.index).date)
                calendar_dates = set(pd.to_datetime(calendar_ts_list).date)
                missing_dates = data_dates - calendar_dates
                
                if missing_dates:
                    # Generate additional calendar entries for missing dates
                    # Extract the time pattern from existing calendar entries
                    if len(calendar_ts_list) > 0:
                        # Get unique times from existing calendar (for intraday data)
                        existing_times = sorted(set([pd.Timestamp(ts).time() for ts in calendar_ts_list 
                                                     if pd.Timestamp(ts).hour != 0 or pd.Timestamp(ts).minute != 0]))
                        
                        if not existing_times:
                            # No intraday times found, generate standard 5min intervals
                            # US market hours: 09:30:00 to 15:59:00
                            existing_times = []
                            for hour in range(9, 16):
                                for minute in range(0, 60, 5):
                                    if hour == 9 and minute < 30:
                                        continue
                                    if hour == 15 and minute > 59:
                                        break
                                    existing_times.append(pd.Timestamp(f"2025-01-01 {hour:02d}:{minute:02d}:00").time())
                        
                        # Generate timestamps for missing dates using the same time pattern
                        for missing_date in missing_dates:
                            missing_date_ts = pd.Timestamp(missing_date)
                            for time_val in existing_times:
                                combined_ts = pd.Timestamp.combine(missing_date_ts.date(), time_val)
                                calendar_ts_list.append(combined_ts)
                        
                        # Sort and deduplicate
                        calendar_ts_list = sorted(set(calendar_ts_list))
            
            # For daily data, normalize to date range; for intraday, use exact timestamps
            if min_date.hour == 0 and min_date.minute == 0:
                # Daily data - normalize to date range
                min_date = min_date.normalize()
                max_date = max_date.normalize() + pd.Timedelta(hours=23, minutes=59)
            else:
                # Intraday data - use exact timestamps
                pass
            
            try:
                calendar_df = pd.DataFrame(index=calendar_ts_list)
                df = df.reindex(
                    calendar_df.loc[min_date:max_date].index
                )
            except (KeyError, ValueError) as e:
                # Fallback: filter calendar_list to date range and reindex
                calendar_ts = pd.DatetimeIndex(calendar_ts_list)
                mask = (calendar_ts >= min_date) & (calendar_ts <= max_date)
                filtered_calendar = [cal for cal, m in zip(calendar_ts_list, mask) if m]
                df = df.reindex(pd.DatetimeIndex(filtered_calendar))
        df.sort_index(inplace=True)
        df.loc[(df["volume"] <= 0) | np.isnan(df["volume"]), list(set(df.columns) - {symbol_field_name})] = np.nan

        change_series = YahooNormalize.calc_change(df, last_close)
        # NOTE: The data obtained by Yahoo finance sometimes has exceptions
        # WARNING: If it is normal for a `symbol(exchange)` to differ by a factor of *89* to *111* for consecutive trading days,
        # WARNING: the logic in the following line needs to be modified
        _count = 0
        while True:
            # NOTE: may appear unusual for many days in a row
            change_series = YahooNormalize.calc_change(df, last_close)
            _mask = (change_series >= 89) & (change_series <= 111)
            if not _mask.any():
                break
            _tmp_cols = ["high", "close", "low", "open", "adjclose"]
            df.loc[_mask, _tmp_cols] = df.loc[_mask, _tmp_cols] / 100
            _count += 1
            if _count >= 10:
                first_valid_idx = df[symbol_field_name].first_valid_index()
                if first_valid_idx is not None:
                    _symbol = df.loc[first_valid_idx, symbol_field_name]
                else:
                    _symbol = "UNKNOWN"
                logger.warning(
                    f"{_symbol} `change` is abnormal for {_count} consecutive days, please check the specific data file carefully"
                )

        df["change"] = YahooNormalize.calc_change(df, last_close)

        columns += ["change"]
        df.loc[(df["volume"] <= 0) | np.isnan(df["volume"]), columns] = np.nan

        df[symbol_field_name] = symbol
        df.index.names = [date_field_name]
        return df.reset_index()

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        # normalize
        df = self.normalize_yahoo(df, self._calendar_list, self._date_field_name, self._symbol_field_name)
        # adjusted price
        df = self.adjusted_price(df)
        return df

    @abc.abstractmethod
    def adjusted_price(self, df: pd.DataFrame) -> pd.DataFrame:
        """adjusted price"""
        raise NotImplementedError("rewrite adjusted_price")


class YahooNormalize1d(YahooNormalize, ABC):
    DAILY_FORMAT = "%Y-%m-%d"

    def adjusted_price(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        df = df.copy()
        df.set_index(self._date_field_name, inplace=True)
        if "adjclose" in df:
            df["factor"] = df["adjclose"] / df["close"]
            df["factor"] = df["factor"].ffill()
        else:
            df["factor"] = 1
        for _col in self.COLUMNS:
            if _col not in df.columns:
                continue
            if _col == "volume":
                df[_col] = df[_col] / df["factor"]
            else:
                df[_col] = df[_col] * df["factor"]
        df.index.names = [self._date_field_name]
        return df.reset_index()

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        df = super(YahooNormalize1d, self).normalize(df)
        df = self._manual_adj_data(df)
        return df

    def _get_first_close(self, df: pd.DataFrame) -> float:
        """get first close value

        Notes
        -----
            For incremental updates(append) to Yahoo 1D data, user need to use a close that is not 0 on the first trading day of the existing data
        """
        first_close_idx = df["close"].first_valid_index()
        if first_close_idx is None:
            # No valid close prices, return 0 or raise error
            raise ValueError("No valid close prices found in DataFrame")
        df = df.loc[first_close_idx:]
        _close = df["close"].iloc[0]
        return _close

    def _manual_adj_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """manual adjust data: All fields (except change) are standardized according to the close of the first day"""
        if df.empty:
            return df
        df = df.copy()
        df.sort_values(self._date_field_name, inplace=True)
        df = df.set_index(self._date_field_name)
        _close = self._get_first_close(df)
        for _col in df.columns:
            # NOTE: retain original adjclose, required for incremental updates
            if _col in [self._symbol_field_name, "adjclose", "change"]:
                continue
            if _col == "volume":
                df[_col] = df[_col] * _close
            else:
                df[_col] = df[_col] / _close
        return df.reset_index()


class YahooNormalize1dExtend(YahooNormalize1d):
    def __init__(
        self, old_qlib_data_dir: [str, Path], date_field_name: str = "date", symbol_field_name: str = "symbol", **kwargs
    ):
        """

        Parameters
        ----------
        old_qlib_data_dir: str, Path
            the qlib data to be updated for yahoo, usually from: https://github.com/microsoft/qlib/tree/main/scripts#download-cn-data
        date_field_name: str
            date field name, default is date
        symbol_field_name: str
            symbol field name, default is symbol
        """
        super(YahooNormalize1dExtend, self).__init__(date_field_name, symbol_field_name)
        self.column_list = ["open", "high", "low", "close", "volume", "factor", "change"]
        self.old_qlib_data = self._get_old_data(old_qlib_data_dir)

    def _get_old_data(self, qlib_data_dir: [str, Path]):
        qlib_data_dir = str(Path(qlib_data_dir).expanduser().resolve())
        qlib.init(provider_uri=qlib_data_dir, expression_cache=None, dataset_cache=None)
        df = D.features(D.instruments("all"), ["$" + col for col in self.column_list])
        df.columns = self.column_list
        return df

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        df = super(YahooNormalize1dExtend, self).normalize(df)
        df.set_index(self._date_field_name, inplace=True)
        symbol_name = df[self._symbol_field_name].iloc[0]
        old_symbol_list = self.old_qlib_data.index.get_level_values("instrument").unique().to_list()
        if str(symbol_name).upper() not in old_symbol_list:
            return df.reset_index()
        old_df = self.old_qlib_data.loc[str(symbol_name).upper()]
        latest_date = old_df.index[-1]
        df = df.loc[latest_date:]
        new_latest_data = df.iloc[0]
        old_latest_data = old_df.loc[latest_date]
        for col in self.column_list[:-1]:
            if col == "volume":
                df[col] = df[col] / (new_latest_data[col] / old_latest_data[col])
            else:
                df[col] = df[col] * (old_latest_data[col] / new_latest_data[col])
        return df.drop(df.index[0]).reset_index()


class YahooNormalize1min(YahooNormalize, ABC):
    """Normalised to 1min using local 1d data"""

    AM_RANGE = None  # type: tuple  # eg: ("09:30:00", "11:29:00")
    PM_RANGE = None  # type: tuple  # eg: ("13:00:00", "14:59:00")

    # Whether the trading day of 1min data is consistent with 1d
    CONSISTENT_1d = True
    CALC_PAUSED_NUM = True

    def __init__(
        self, qlib_data_1d_dir: [str, Path], date_field_name: str = "date", symbol_field_name: str = "symbol", **kwargs
    ):
        """

        Parameters
        ----------
        qlib_data_1d_dir: str, Path
            the qlib data to be updated for yahoo, usually from: Normalised to 1min using local 1d data
        date_field_name: str
            date field name, default is date
        symbol_field_name: str
            symbol field name, default is symbol
        """
        super(YahooNormalize1min, self).__init__(date_field_name, symbol_field_name)
        qlib.init(provider_uri=qlib_data_1d_dir)
        
        # Try to load 1d data to verify the directory is properly set up
        try:
            # Try to get calendar first (this is a simpler check)
            try:
                calendar = D.calendar(freq="day")
                if len(calendar) == 0:
                    raise ValueError("Calendar is empty")
            except Exception as cal_e:
                raise ValueError(
                    f"Qlib data directory {qlib_data_1d_dir} does not have a valid calendar for 'day' frequency.\n"
                    f"Calendar error: {cal_e}\n"
                    f"Please ensure you have 1d data properly set up in Qlib before normalizing intraday data."
                ) from cal_e
            
            # Try to load a small sample of data to verify instruments exist
            self.all_1d_data = D.features(D.instruments("all"), ["$paused", "$volume", "$factor", "$close"], freq="day")
            
            # Check if we got any actual stock data (not just empty DataFrame)
            if self.all_1d_data.empty:
                raise ValueError("Loaded data is empty - no stock instruments found")
            
            # Check if we have actual stock symbols (not just system instruments)
            if hasattr(self.all_1d_data.index, 'get_level_values'):
                instrument_level = self.all_1d_data.index.get_level_values('instrument').unique()
                stock_instruments = [inst for inst in instrument_level if inst not in ['market', 'filter_pipe']]
                if len(stock_instruments) == 0:
                    raise ValueError("No stock instruments found in loaded data")
                    
        except ValueError as ve:
            # Re-raise our custom ValueError as-is
            raise
        except Exception as e:
            # Wrap other errors with helpful message
            error_msg = str(e)
            if "does not contain data for" in error_msg or "can't find a freq" in error_msg or "instrument" in error_msg.lower():
                raise ValueError(
                    f"Qlib data directory {qlib_data_1d_dir} does not contain proper 1d data.\n"
                    f"Error: {error_msg}\n"
                    f"Please ensure you have 1d data properly set up in Qlib before normalizing intraday data.\n"
                    f"You can download 1d data using:\n"
                    f"  python collector.py download_data --source_dir <source> --normalize_dir <normalize> --region US --interval 1d\n"
                    f"  python collector.py update_data_to_bin --qlib_data_1d_dir {qlib_data_1d_dir} --trading_date <date>"
                ) from e
            raise

    def _get_1d_calendar_list(self) -> Iterable[pd.Timestamp]:
        return list(D.calendar(freq="day"))

    @property
    def calendar_list_1d(self):
        calendar_list_1d = getattr(self, "_calendar_list_1d", None)
        if calendar_list_1d is None:
            calendar_list_1d = self._get_1d_calendar_list()
            setattr(self, "_calendar_list_1d", calendar_list_1d)
        return calendar_list_1d

    def generate_1min_from_daily(self, calendars: Iterable) -> pd.Index:
        return generate_minutes_calendar_from_daily(
            calendars, freq="1min", am_range=self.AM_RANGE, pm_range=self.PM_RANGE
        )

    def adjusted_price(self, df: pd.DataFrame) -> pd.DataFrame:
        df = calc_adjusted_price(
            df=df,
            _date_field_name=self._date_field_name,
            _symbol_field_name=self._symbol_field_name,
            frequence="1min",
            consistent_1d=self.CONSISTENT_1d,
            calc_paused=self.CALC_PAUSED_NUM,
            _1d_data_all=self.all_1d_data,
        )
        return df

    @abc.abstractmethod
    def symbol_to_yahoo(self, symbol):
        raise NotImplementedError("rewrite symbol_to_yahoo")


class YahooNormalizeUS:
    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        # TODO: from MSN
        return get_calendar_list("US_ALL")


class YahooNormalizeUS1d(YahooNormalizeUS, YahooNormalize1d):
    pass


class YahooNormalizeUS1dExtend(YahooNormalizeUS, YahooNormalize1dExtend):
    pass


class YahooNormalizeUS1min(YahooNormalizeUS, YahooNormalize1min):
    CALC_PAUSED_NUM = False

    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        # TODO: support 1min
        raise ValueError("Does not support 1min")

    def _get_1d_calendar_list(self):
        return get_calendar_list("US_ALL")

    def symbol_to_yahoo(self, symbol):
        return fname_to_code(symbol)


class YahooNormalizeUS5min(YahooNormalizeUS, YahooNormalize1min):
    """Normalize 5min data using 1d data as reference"""
    CALC_PAUSED_NUM = False
    # US market hours: 9:30 AM - 4:00 PM ET (continuous, no lunch break)
    # For continuous trading, set pm_range to None and handle in generate method
    AM_RANGE = ("09:30:00", "15:59:00")
    PM_RANGE = None

    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        # Use 1d calendar as base, but we'll extend it in normalize_yahoo if needed
        return self.generate_5min_from_daily(self.calendar_list_1d)
    
    def adjusted_price(self, df: pd.DataFrame) -> pd.DataFrame:
        """Override to pass correct market hours for US 5min data"""
        df = calc_adjusted_price(
            df=df,
            _date_field_name=self._date_field_name,
            _symbol_field_name=self._symbol_field_name,
            frequence="5min",  # Use correct frequency
            consistent_1d=self.CONSISTENT_1d,
            calc_paused=self.CALC_PAUSED_NUM,
            _1d_data_all=self.all_1d_data,
            am_range=self.AM_RANGE,  # Pass US market hours
            pm_range=self.PM_RANGE,  # None for continuous trading
        )
        return df

    def generate_5min_from_daily(self, calendars: Iterable) -> pd.Index:
        # For US markets with continuous trading, only use AM_RANGE
        # The utility function will skip None pm_range
        if self.PM_RANGE is None:
            # Generate calendar for continuous trading hours
            daily_format = "%Y-%m-%d"
            res = []
            for _day in calendars:
                res.append(
                    pd.date_range(
                        f"{pd.Timestamp(_day).strftime(daily_format)} {self.AM_RANGE[0]}",
                        f"{pd.Timestamp(_day).strftime(daily_format)} {self.AM_RANGE[1]}",
                        freq="5min",
                    )
                )
            return pd.Index(sorted(set(np.hstack(res))))
        else:
            return generate_minutes_calendar_from_daily(
                calendars, freq="5min", am_range=self.AM_RANGE, pm_range=self.PM_RANGE
            )

    def _get_1d_calendar_list(self):
        return get_calendar_list("US_ALL")

    def symbol_to_yahoo(self, symbol):
        return fname_to_code(symbol)


class YahooNormalizeUS15min(YahooNormalizeUS, YahooNormalize1min):
    """Normalize 15min data using 1d data as reference"""
    CALC_PAUSED_NUM = False
    # US market hours: 9:30 AM - 4:00 PM ET (continuous, no lunch break)
    AM_RANGE = ("09:30:00", "15:59:00")
    PM_RANGE = None

    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        return self.generate_15min_from_daily(self.calendar_list_1d)

    def generate_15min_from_daily(self, calendars: Iterable) -> pd.Index:
        if self.PM_RANGE is None:
            daily_format = "%Y-%m-%d"
            res = []
            for _day in calendars:
                res.append(
                    pd.date_range(
                        f"{pd.Timestamp(_day).strftime(daily_format)} {self.AM_RANGE[0]}",
                        f"{pd.Timestamp(_day).strftime(daily_format)} {self.AM_RANGE[1]}",
                        freq="15min",
                    )
                )
            return pd.Index(sorted(set(np.hstack(res))))
        else:
            return generate_minutes_calendar_from_daily(
                calendars, freq="15min", am_range=self.AM_RANGE, pm_range=self.PM_RANGE
            )

    def _get_1d_calendar_list(self):
        return get_calendar_list("US_ALL")

    def adjusted_price(self, df: pd.DataFrame) -> pd.DataFrame:
        """Override to pass correct market hours and frequency for US 15min data"""
        df = calc_adjusted_price(
            df=df,
            _date_field_name=self._date_field_name,
            _symbol_field_name=self._symbol_field_name,
            frequence="15min",
            consistent_1d=self.CONSISTENT_1d,
            calc_paused=self.CALC_PAUSED_NUM,
            _1d_data_all=self.all_1d_data,
            am_range=self.AM_RANGE,
            pm_range=self.PM_RANGE,
        )
        return df

    def symbol_to_yahoo(self, symbol):
        return fname_to_code(symbol)


class YahooNormalizeUS30min(YahooNormalizeUS, YahooNormalize1min):
    """Normalize 30min data using 1d data as reference"""
    CALC_PAUSED_NUM = False
    # US market hours: 9:30 AM - 4:00 PM ET (continuous, no lunch break)
    AM_RANGE = ("09:30:00", "15:59:00")
    PM_RANGE = None

    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        return self.generate_30min_from_daily(self.calendar_list_1d)

    def generate_30min_from_daily(self, calendars: Iterable) -> pd.Index:
        if self.PM_RANGE is None:
            daily_format = "%Y-%m-%d"
            res = []
            for _day in calendars:
                res.append(
                    pd.date_range(
                        f"{pd.Timestamp(_day).strftime(daily_format)} {self.AM_RANGE[0]}",
                        f"{pd.Timestamp(_day).strftime(daily_format)} {self.AM_RANGE[1]}",
                        freq="30min",
                    )
                )
            return pd.Index(sorted(set(np.hstack(res))))
        else:
            return generate_minutes_calendar_from_daily(
                calendars, freq="30min", am_range=self.AM_RANGE, pm_range=self.PM_RANGE
            )

    def _get_1d_calendar_list(self):
        return get_calendar_list("US_ALL")

    def adjusted_price(self, df: pd.DataFrame) -> pd.DataFrame:
        """Override to pass correct market hours and frequency for US 30min data"""
        df = calc_adjusted_price(
            df=df,
            _date_field_name=self._date_field_name,
            _symbol_field_name=self._symbol_field_name,
            frequence="30min",
            consistent_1d=self.CONSISTENT_1d,
            calc_paused=self.CALC_PAUSED_NUM,
            _1d_data_all=self.all_1d_data,
            am_range=self.AM_RANGE,
            pm_range=self.PM_RANGE,
        )
        return df

    def symbol_to_yahoo(self, symbol):
        return fname_to_code(symbol)


class YahooNormalizeUS1h(YahooNormalizeUS, YahooNormalize1min):
    """Normalize 1h data using 1d data as reference"""
    CALC_PAUSED_NUM = False
    # US market hours: 9:30 AM - 4:00 PM ET (continuous, no lunch break)
    AM_RANGE = ("09:30:00", "15:59:00")
    PM_RANGE = None

    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        return self.generate_1h_from_daily(self.calendar_list_1d)

    def generate_1h_from_daily(self, calendars: Iterable) -> pd.Index:
        if self.PM_RANGE is None:
            daily_format = "%Y-%m-%d"
            res = []
            for _day in calendars:
                res.append(
                    pd.date_range(
                        f"{pd.Timestamp(_day).strftime(daily_format)} {self.AM_RANGE[0]}",
                        f"{pd.Timestamp(_day).strftime(daily_format)} {self.AM_RANGE[1]}",
                        freq="1h",
                    )
                )
            return pd.Index(sorted(set(np.hstack(res))))
        else:
            return generate_minutes_calendar_from_daily(
                calendars, freq="1h", am_range=self.AM_RANGE, pm_range=self.PM_RANGE
            )

    def _get_1d_calendar_list(self):
        return get_calendar_list("US_ALL")

    def adjusted_price(self, df: pd.DataFrame) -> pd.DataFrame:
        """Override to pass correct market hours and frequency for US 1h data"""
        df = calc_adjusted_price(
            df=df,
            _date_field_name=self._date_field_name,
            _symbol_field_name=self._symbol_field_name,
            frequence="1h",
            consistent_1d=self.CONSISTENT_1d,
            calc_paused=self.CALC_PAUSED_NUM,
            _1d_data_all=self.all_1d_data,
            am_range=self.AM_RANGE,
            pm_range=self.PM_RANGE,
        )
        return df

    def symbol_to_yahoo(self, symbol):
        return fname_to_code(symbol)


class YahooNormalizeIN:
    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        return get_calendar_list("IN_ALL")


class YahooNormalizeIN1d(YahooNormalizeIN, YahooNormalize1d):
    pass


class YahooNormalizeIN1min(YahooNormalizeIN, YahooNormalize1min):
    CALC_PAUSED_NUM = False

    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        # TODO: support 1min
        raise ValueError("Does not support 1min")

    def _get_1d_calendar_list(self):
        return get_calendar_list("IN_ALL")

    def symbol_to_yahoo(self, symbol):
        return fname_to_code(symbol)


class YahooNormalizeCN:
    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        # TODO: from MSN
        return get_calendar_list("ALL")


class YahooNormalizeCN1d(YahooNormalizeCN, YahooNormalize1d):
    pass


class YahooNormalizeCN1dExtend(YahooNormalizeCN, YahooNormalize1dExtend):
    pass


class YahooNormalizeCN1min(YahooNormalizeCN, YahooNormalize1min):
    AM_RANGE = ("09:30:00", "11:29:00")
    PM_RANGE = ("13:00:00", "14:59:00")

    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        return self.generate_1min_from_daily(self.calendar_list_1d)

    def symbol_to_yahoo(self, symbol):
        if "." not in symbol:
            _exchange = symbol[:2]
            _exchange = ("ss" if _exchange.islower() else "SS") if _exchange.lower() == "sh" else _exchange
            symbol = symbol[2:] + "." + _exchange
        return symbol

    def _get_1d_calendar_list(self) -> Iterable[pd.Timestamp]:
        return get_calendar_list("ALL")


class YahooNormalizeBR:
    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        return get_calendar_list("BR_ALL")


class YahooNormalizeBR1d(YahooNormalizeBR, YahooNormalize1d):
    pass


class YahooNormalizeBR1min(YahooNormalizeBR, YahooNormalize1min):
    CALC_PAUSED_NUM = False

    def _get_calendar_list(self) -> Iterable[pd.Timestamp]:
        # TODO: support 1min
        raise ValueError("Does not support 1min")

    def _get_1d_calendar_list(self):
        return get_calendar_list("BR_ALL")

    def symbol_to_yahoo(self, symbol):
        return fname_to_code(symbol)


class Run(BaseRun):
    def __init__(self, source_dir=None, normalize_dir=None, max_workers=1, interval="1d", region=REGION_CN):
        """

        Parameters
        ----------
        source_dir: str
            The directory where the raw data collected from the Internet is saved, default "Path(__file__).parent/source"
        normalize_dir: str
            Directory for normalize data, default "Path(__file__).parent/normalize"
        max_workers: int
            Concurrent number, default is 1; when collecting data, it is recommended that max_workers be set to 1
        interval: str
            freq, value from [1min, 1d], default 1d
        region: str
            region, value from ["CN", "US", "BR"], default "CN"
        """
        super().__init__(source_dir, normalize_dir, max_workers, interval)
        self.region = region

    @property
    def collector_class_name(self):
        return f"YahooCollector{self.region.upper()}{self.interval}"

    @property
    def normalize_class_name(self):
        return f"YahooNormalize{self.region.upper()}{self.interval}"

    @property
    def default_base_dir(self) -> [Path, str]:
        return CUR_DIR

    def download_data(
        self,
        max_collector_count=2,
        delay=0.5,
        start=None,
        end=None,
        check_data_length=None,
        limit_nums=None,
        auto_normalize=False,
        qlib_data_1d_dir=None,
    ):
        """download data from Internet

        Parameters
        ----------
        max_collector_count: int
            default 2
        delay: float
            time.sleep(delay), default 0.5
        start: str
            start datetime, default "2000-01-01"; closed interval(including start)
        end: str
            end datetime, default ``pd.Timestamp(datetime.datetime.now() + pd.Timedelta(days=1))``; open interval(excluding end)
        check_data_length: int
            check data length, if not None and greater than 0, each symbol will be considered complete if its data length is greater than or equal to this value, otherwise it will be fetched again, the maximum number of fetches being (max_collector_count). By default None.
        limit_nums: int
            using for debug, by default None
        auto_normalize: bool
            if True, automatically normalize data after download. For intraday intervals (1min, 5min, 15min, 30min, 1h), qlib_data_1d_dir must be provided. Default False.
        qlib_data_1d_dir: str
            required if auto_normalize=True and interval is intraday (1min, 5min, 15min, 30min, 1h). Path to existing 1d Qlib data directory.

        Notes
        -----
            check_data_length, example:
                daily, one year: 252 // 4
                us 1min, a week: 6.5 * 60 * 5
                cn 1min, a week: 4 * 60 * 5

        Examples
        ---------
            # get daily data
            $ python collector.py download_data --source_dir ~/.qlib/stock_data/source --region CN --start 2020-11-01 --end 2020-11-10 --delay 0.1 --interval 1d
            # get 1m data
            $ python collector.py download_data --source_dir ~/.qlib/stock_data/source --region CN --start 2020-11-01 --end 2020-11-10 --delay 0.1 --interval 1m
            # get 5m, 15m, 30m, 1h data
            $ python collector.py download_data --source_dir ~/.qlib/stock_data/source --region CN --start 2020-11-01 --end 2020-11-10 --delay 0.1 --interval 5m
            # download and auto-normalize
            $ python collector.py download_data --source_dir ~/.qlib/stock_data/source --normalize_dir ~/.qlib/stock_data/normalize --region US --start 2025-01-01 --end 2025-12-30 --interval 5min --auto_normalize --qlib_data_1d_dir ~/.qlib/qlib_data/us_data
        """
        if self.interval == "1d" and pd.Timestamp(end) > pd.Timestamp(datetime.datetime.now().strftime("%Y-%m-%d")):
            raise ValueError(f"end_date: {end} is greater than the current date.")

        # Download data
        super(Run, self).download_data(max_collector_count, delay, start, end, check_data_length, limit_nums)
        
        # Auto-normalize if requested
        if auto_normalize:
            logger.info("Auto-normalizing downloaded data...")
            intraday_intervals = ["1min", "5min", "15min", "30min", "1h"]
            if self.interval.lower() in intraday_intervals:
                if qlib_data_1d_dir is None or not Path(qlib_data_1d_dir).expanduser().exists():
                    raise ValueError(
                        f"For intraday intervals ({self.interval}), qlib_data_1d_dir must be provided when auto_normalize=True. "
                        f"Please provide --qlib_data_1d_dir <path_to_1d_data>"
                    )
            self.normalize_data(qlib_data_1d_dir=qlib_data_1d_dir)
            logger.info("Normalization complete!")

    def normalize_data(
        self,
        date_field_name: str = "date",
        symbol_field_name: str = "symbol",
        end_date: str = None,
        qlib_data_1d_dir: str = None,
        symbols: list = None,
    ):
        """normalize data

        Parameters
        ----------
        date_field_name: str
            date field name, default date
        symbol_field_name: str
            symbol field name, default symbol
        end_date: str
            if not None, normalize the last date saved (including end_date); if None, it will ignore this parameter; by default None
        qlib_data_1d_dir: str
            if interval==1min, qlib_data_1d_dir cannot be None, normalize 1min needs to use 1d data;

                qlib_data_1d can be obtained like this:
                    $ python scripts/get_data.py qlib_data --target_dir <qlib_data_1d_dir> --interval 1d
                    $ python scripts/data_collector/yahoo/collector.py update_data_to_bin --qlib_data_1d_dir <qlib_data_1d_dir> --trading_date 2021-06-01
                or:
                    download 1d data, reference: https://github.com/microsoft/qlib/tree/main/scripts/data_collector/yahoo#1d-from-yahoo
        symbols: list or str, optional
            List of specific symbols to normalize, or a single symbol as string.
            If None, normalizes all symbols.
            Symbols should match CSV filenames exactly (case-insensitive).
            When using Fire from command line with multiple symbols, use: --symbols='["AAPL","MSFT"]' or pass as separate arguments.

        Examples
        ---------
            $ python collector.py normalize_data --source_dir ~/.qlib/stock_data/source --normalize_dir ~/.qlib/stock_data/normalize --region cn --interval 1d
            $ python collector.py normalize_data --qlib_data_1d_dir ~/.qlib/qlib_data/cn_data --source_dir ~/.qlib/stock_data/source_cn_1min --normalize_dir ~/.qlib/stock_data/normalize_cn_1min --region CN --interval 1min
            $ python collector.py normalize_data --qlib_data_1d_dir ~/.qlib/qlib_data/cn_data --source_dir ~/.qlib/stock_data/source_cn_5min --normalize_dir ~/.qlib/stock_data/normalize_cn_5min --region CN --interval 5min --symbols AAPL MSFT
        """
        # Intraday intervals (1min, 5min, 15min, 30min, 1h) require 1d data for normalization
        intraday_intervals = ["1min", "5min", "15min", "30min", "1h"]
        if self.interval.lower() in intraday_intervals:
            if qlib_data_1d_dir is None or not Path(qlib_data_1d_dir).expanduser().exists():
                raise ValueError(
                    f"If normalize {self.interval}, the qlib_data_1d_dir parameter must be set: --qlib_data_1d_dir <user qlib 1d data >, Reference: https://github.com/microsoft/qlib/tree/main/scripts/data_collector/yahoo#automatic-update-of-daily-frequency-datafrom-yahoo-finance"
                )
        super(Run, self).normalize_data(
            date_field_name, symbol_field_name, end_date=end_date, qlib_data_1d_dir=qlib_data_1d_dir, symbols=symbols
        )

    def normalize_data_1d_extend(
        self, old_qlib_data_dir, date_field_name: str = "date", symbol_field_name: str = "symbol"
    ):
        """normalize data extend; extending yahoo qlib data(from: https://github.com/microsoft/qlib/tree/main/scripts#download-cn-data)

        Notes
        -----
            Steps to extend yahoo qlib data:

                1. download qlib data: https://github.com/microsoft/qlib/tree/main/scripts#download-cn-data; save to <dir1>

                2. collector source data: https://github.com/microsoft/qlib/tree/main/scripts/data_collector/yahoo#collector-data; save to <dir2>

                3. normalize new source data(from step 2): python scripts/data_collector/yahoo/collector.py normalize_data_1d_extend --old_qlib_dir <dir1> --source_dir <dir2> --normalize_dir <dir3> --region CN --interval 1d

                4. dump data: python scripts/dump_bin.py dump_update --data_path <dir3> --qlib_dir <dir1> --freq day --date_field_name date --symbol_field_name symbol --exclude_fields symbol,date

                5. update instrument(eg. csi300): python python scripts/data_collector/cn_index/collector.py --index_name CSI300 --qlib_dir <dir1> --method parse_instruments

        Parameters
        ----------
        old_qlib_data_dir: str
            the qlib data to be updated for yahoo, usually from: https://github.com/microsoft/qlib/tree/main/scripts#download-cn-data
        date_field_name: str
            date field name, default date
        symbol_field_name: str
            symbol field name, default symbol

        Examples
        ---------
            $ python collector.py normalize_data_1d_extend --old_qlib_dir ~/.qlib/qlib_data/cn_data --source_dir ~/.qlib/stock_data/source --normalize_dir ~/.qlib/stock_data/normalize --region CN --interval 1d
        """
        _class = getattr(self._cur_module, f"{self.normalize_class_name}Extend")
        yc = Normalize(
            source_dir=self.source_dir,
            target_dir=self.normalize_dir,
            normalize_class=_class,
            max_workers=self.max_workers,
            date_field_name=date_field_name,
            symbol_field_name=symbol_field_name,
            old_qlib_data_dir=old_qlib_data_dir,
        )
        yc.normalize()

    def download_today_data(
        self,
        max_collector_count=2,
        delay=0.5,
        check_data_length=None,
        limit_nums=None,
    ):
        """download today data from Internet

        Parameters
        ----------
        max_collector_count: int
            default 2
        delay: float
            time.sleep(delay), default 0.5
        check_data_length: int
            check data length, if not None and greater than 0, each symbol will be considered complete if its data length is greater than or equal to this value, otherwise it will be fetched again, the maximum number of fetches being (max_collector_count). By default None.
        limit_nums: int
            using for debug, by default None

        Notes
        -----
            Download today's data:
                start_time = datetime.datetime.now().date(); closed interval(including start)
                end_time = pd.Timestamp(start_time + pd.Timedelta(days=1)).date(); open interval(excluding end)

            check_data_length, example:
                daily, one year: 252 // 4
                us 1min, a week: 6.5 * 60 * 5
                cn 1min, a week: 4 * 60 * 5

        Examples
        ---------
            # get daily data
            $ python collector.py download_today_data --source_dir ~/.qlib/stock_data/source --region CN --delay 0.1 --interval 1d
            # get 1m data
            $ python collector.py download_today_data --source_dir ~/.qlib/stock_data/source --region CN --delay 0.1 --interval 1m
            # get 5m, 15m, 30m, 1h data
            $ python collector.py download_today_data --source_dir ~/.qlib/stock_data/source --region CN --delay 0.1 --interval 5m
        """
        start = datetime.datetime.now().date()
        end = pd.Timestamp(start + pd.Timedelta(days=1)).date()
        self.download_data(
            max_collector_count,
            delay,
            start.strftime("%Y-%m-%d"),
            end.strftime("%Y-%m-%d"),
            check_data_length,
            limit_nums,
        )

    def update_data_to_bin(
        self,
        qlib_data_1d_dir: str,
        trading_date: str = None,
        end_date: str = None,
        check_data_length: int = None,
        delay: float = 1,
        exists_skip: bool = False,
        skip_download: bool = False,
    ):
        """update yahoo data to bin

        Parameters
        ----------
        qlib_data_1d_dir: str
            the qlib data to be updated for yahoo, usually from: https://github.com/microsoft/qlib/tree/main/scripts#download-cn-data

        trading_date: str
            start datetime for data update (YYYY-MM-DD). If None, automatically determined from calendar (last date - 1 day)
        end_date: str
            end datetime, default ``pd.Timestamp(trading_date + pd.Timedelta(days=1))``; open interval(excluding end)
        check_data_length: int
            check data length, if not None and greater than 0, each symbol will be considered complete if its data length is greater than or equal to this value, otherwise it will be fetched again, the maximum number of fetches being (max_collector_count). By default None.
        delay: float
            time.sleep(delay), default 1
        exists_skip: bool
            exists skip, by default False
        skip_download: bool
            skip download step and go directly to normalization (useful if data is already downloaded), by default False
        Notes
        -----
            If the data in qlib_data_dir is incomplete, np.nan will be populated to trading_date for the previous trading day

        Examples
        -------
            $ python collector.py update_data_to_bin --qlib_data_1d_dir <user data dir> --trading_date <start date> --end_date <end date>
            $ python collector.py update_data_to_bin --qlib_data_1d_dir <user data dir> --skip_download  # Skip download, only normalize
        """

        # Note: update_data_to_bin is primarily designed for 1d data
        # For intraday intervals (5min, 15min, 30min, 1h), you may need to use download_data + normalize_data separately
        if self.interval.lower() not in ["1d", "1min", "5min", "15min", "30min", "1h"]:
            logger.warning(f"interval {self.interval} may not be fully supported in update_data_to_bin")

        # download qlib 1d data
        qlib_data_1d_dir = str(Path(qlib_data_1d_dir).expanduser().resolve())
        if not exists_qlib_data(qlib_data_1d_dir):
            GetData().qlib_data(
                target_dir=qlib_data_1d_dir, interval=self.interval, region=self.region, exists_skip=exists_skip
            )

        # start/end date
        if trading_date is None:
            # Automatically determine trading_date from calendar (last date - 1 day)
            calendar_df = pd.read_csv(Path(qlib_data_1d_dir).joinpath("calendars/day.txt"))
            trading_date = (pd.Timestamp(calendar_df.iloc[-1, 0]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            logger.info(f"Auto-determined trading_date from calendar: {trading_date}")
        else:
            logger.info(f"Using provided trading_date: {trading_date}")

        if end_date is None:
            end_date = (pd.Timestamp(trading_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        # download data from yahoo (skip if requested)
        if not skip_download:
            logger.info("Downloading data from Yahoo Finance...")
            # NOTE: when downloading data from YahooFinance, max_workers is recommended to be 1
            self.download_data(delay=delay, start=trading_date, end=end_date, check_data_length=check_data_length)
        else:
            logger.info("Skipping download step (--skip_download=True). Proceeding directly to normalization...")
            # Check if source directory exists and has files
            csv_files = list(self.source_dir.glob("*.csv")) if self.source_dir.exists() else []
            if len(csv_files) == 0:
                logger.warning(f"Source directory {self.source_dir} is empty or doesn't exist!")
                logger.warning(f"Found {len(csv_files)} CSV files in source directory.")
                logger.warning("Cannot proceed with normalization without source data.")
                logger.warning("Either run without --skip_download or ensure source data exists.")
                return
            else:
                logger.info(f"Found {len(csv_files)} CSV files in source directory. Proceeding with normalization...")
        
        # NOTE: a larger max_workers setting here would be faster
        self.max_workers = (
            max(multiprocessing.cpu_count() - 2, 1)
            if self.max_workers is None or self.max_workers <= 1
            else self.max_workers
        )
        # normalize data
        self.normalize_data_1d_extend(qlib_data_1d_dir)

        # dump bin
        _dump = DumpDataUpdate(
            data_path=self.normalize_dir,
            qlib_dir=qlib_data_1d_dir,
            exclude_fields="symbol,date",
            max_workers=self.max_workers,
        )
        _dump.dump()

        # parse index
        _region = self.region.lower()
        if _region not in ["cn", "us"]:
            logger.warning(f"Unsupported region: region={_region}, component downloads will be ignored")
            return
        index_list = ["CSI100", "CSI300"] if _region == "cn" else ["SP500", "NASDAQ100", "DJIA", "SP400"]
        get_instruments = getattr(
            importlib.import_module(f"data_collector.{_region}_index.collector"), "get_instruments"
        )
        for _index in index_list:
            get_instruments(str(qlib_data_1d_dir), _index, market_index=f"{_region}_index")


if __name__ == "__main__":
    fire.Fire(Run)
