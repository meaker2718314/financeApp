import pandas as pd
import numpy as np
import yfinance as yf


df = pd.read_csv('data/sp500tickers.csv')
tickers = list(df['Symbol'])

yf_data = yf.download(tickers, interval='1d', start='2021-01-03',
                      end='2026-11-24', group_by='ticker')

historical_closes = {}
historical_window = len(list(yf_data[tickers[0]]["Close"].dropna()))
return_metrics = {}
for ticker in tickers:
    price_data = yf_data[ticker]["Close"].dropna()
    historical_closes[ticker] = list(price_data)
    # Get sorted daily gains, will use as empirical daily gains distribution
    log_returns_daily = np.log(list(price_data / price_data.shift(1)))[1:]
    if log_returns_daily.size < historical_window - 1:
        continue
    mean_daily_returns = np.mean(np.exp(log_returns_daily))-1
    std_daily_returns = np.sqrt(np.var(np.exp(log_returns_daily)))
    return_metrics[ticker] = (np.round(mean_daily_returns, 6), np.round(std_daily_returns, 6))

results = pd.DataFrame(return_metrics)
results.to_csv('data/stock_metrics.csv')
