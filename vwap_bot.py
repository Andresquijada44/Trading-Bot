import pandas as pd
import numpy as np
import yfinance as yf
from ta.momentum import RSIIndicator
from ta.trend import MACD
import warnings
warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
symbol = "BTC-USD"

# ========== Load Intraday (5m) ==========
intraday = yf.download(symbol, interval="5m", period="7d")
intraday.dropna(inplace=True)

# Typical Price = (High + Low + Close) / 3
intraday['Typical_Price'] = (intraday['High'] + intraday['Low'] + intraday['Close']) / 3

# Ensure Volume is float
intraday['Volume'] = intraday['Volume'].astype(float)

# TPV = Typical Price * Volume
intraday['TPV'] = (intraday['Typical_Price'] * intraday['Volume']).astype(float)

# VWAP = cumulative TPV / cumulative Volume
intraday['VWAP'] = intraday['TPV'].cumsum() / intraday['Volume'].cumsum()

# Add date column for daily grouping
intraday['Date'] = intraday.index.date

# === Daily VWAP + 2SD ===
intraday['VWAP_D'] = intraday.groupby('Date')['TPV'].cumsum() / intraday.groupby('Date')['Volume'].cumsum()
intraday['STD_D'] = intraday.groupby('Date')['Typical_Price'].transform(lambda x: x.rolling(window=20).std())
intraday['Upper_2SD_D'] = intraday['VWAP_D'] + 2 * intraday['STD_D']
intraday['Lower_2SD_D'] = intraday['VWAP_D'] - 2 * intraday['STD_D']

# === Weekly VWAP + 2SD ===
intraday['Week'] = pd.to_datetime(intraday.index).to_period('W')
for week, group in intraday.groupby('Week'):
    cum_tpv = group['TPV'].cumsum()
    cum_vol = group['Volume'].cumsum()
    vwap = cum_tpv / cum_vol
    std = group['Typical_Price'].rolling(window=20).std()
    intraday.loc[group.index, 'VWAP_W'] = vwap.values
    intraday.loc[group.index, 'Upper_2SD_W'] = (vwap + 2 * std).values
    intraday.loc[group.index, 'Lower_2SD_W'] = (vwap - 2 * std).values

# === RSI + MACD Indicators ===
intraday['RSI'] = RSIIndicator(close=intraday['Close'], window=14).rsi()
macd = MACD(close=intraday['Close'])
intraday['MACD'] = macd.macd()
intraday['MACD_Signal'] = macd.macd_signal()

# ========== Load Daily Data ==========
daily = yf.download(symbol, interval="1d", period="1y")
daily.dropna(inplace=True)
daily['Typical_Price'] = (daily['High'] + daily['Low'] + daily['Close']) / 3
daily['TPV'] = daily['Typical_Price'] * daily['Volume']

# === Monthly VWAP + 2SD ===
daily['Month'] = daily.index.to_period('M')
for month, group in daily.groupby('Month'):
    cum_tpv = group['TPV'].cumsum()
    cum_vol = group['Volume'].cumsum()
    vwap = cum_tpv / cum_vol
    std = group['Typical_Price'].rolling(window=20).std()
    daily.loc[group.index, 'VWAP_M'] = vwap.values
    daily.loc[group.index, 'Upper_2SD_M'] = (vwap + 2 * std).values
    daily.loc[group.index, 'Lower_2SD_M'] = (vwap - 2 * std).values

# === Yearly VWAP + 2SD ===
daily['Year'] = daily.index.to_series().dt.year
for year, group in daily.groupby('Year'):
    cum_tpv = group['TPV'].cumsum()
    cum_vol = group['Volume'].cumsum()
    vwap = cum_tpv / cum_vol
    std = group['Typical_Price'].rolling(window=20).std()
    daily.loc[group.index, 'VWAP_Y'] = vwap.values
    daily.loc[group.index, 'Upper_2SD_Y'] = (vwap + 2 * std).values
    daily.loc[group.index, 'Lower_2SD_Y'] = (vwap - 2 * std).values

# ========== SIGNAL LOGIC (Weekly VWAP) ==========
signals = []
in_position = None

for i in range(1, len(intraday)):
    row = intraday.iloc[i]
    prev = intraday.iloc[i - 1]

    if pd.isna(row['Upper_2SD_W']) or pd.isna(row['Lower_2SD_W']):
        continue

    if abs(row['Close'] - row['VWAP_W']) < 1e-5:
        continue

    rsi_ok = row['RSI'] > 50 if row['Close'] > row['VWAP_W'] else row['RSI'] < 50
    macd_ok = row['MACD'] > row['MACD_Signal'] if row['Close'] > row['VWAP_W'] else row['MACD'] < row['MACD_Signal']

    # Cross above Upper Band (SHORT)
    if prev['Close'] < prev['Upper_2SD_W'] and row['Close'] >= row['Upper_2SD_W'] and rsi_ok and macd_ok and in_position != "short":
        signals.append((row.name, "SHORT", row['Close']))
        in_position = "short"

    # Cross below Lower Band (LONG)
    elif prev['Close'] > prev['Lower_2SD_W'] and row['Close'] <= row['Lower_2SD_W'] and rsi_ok and macd_ok and in_position != "long":
        signals.append((row.name, "LONG", row['Close']))
        in_position = "long"

# ========== SIGNAL OUTPUT ==========
signals_df = pd.DataFrame(signals, columns=["Timestamp", "Signal", "Price"])
print(signals_df.tail())
