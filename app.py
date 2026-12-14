import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import EMAIndicator, MACD
from ta.volatility import BollingerBands
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title='Signal App', page_icon='📈')
st.title('📈 Next Candle Signal')
st.caption('Signals only. No trades are placed. Practice on a demo account first.')

PAIRS = {
    'EUR/USD': 'EURUSD=X',
    'GBP/USD': 'GBPUSD=X',
    'USD/JPY': 'USDJPY=X',
    'AUD/USD': 'AUDUSD=X',
    'USD/CAD': 'USDCAD=X',
    'USD/CHF': 'USDCHF=X',
    'NZD/USD': 'NZDUSD=X',
    'EUR/GBP': 'EURGBP=X',
    'EUR/JPY': 'EURJPY=X',
    'GBP/JPY': 'GBPJPY=X',
}

pair_name = st.selectbox('Pair', list(PAIRS.keys()))
expiry = st.radio('Trade time', [1, 3], format_func=lambda x: f'{x} minute', horizontal=True)
confidence = st.slider('Minimum confidence (higher = fewer but stronger signals)', 55, 70, 58) / 100

FEATURES = ['rsi','rsi_fast','ema_diff','macd','stoch','bb_pos','ret1','ret3','ret5','body','range','upper_wick','lower_wick']

@st.cache_data(ttl=60)
def load_data(symbol):
    df = yf.download(symbol, interval='1m', period='7d', auto_adjust=True, progress=False)
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df.dropna()

def add_features(df):
    df = df.copy()
    df['rsi'] = RSIIndicator(df['Close'], 14).rsi()
    df['rsi_fast'] = RSIIndicator(df['Close'], 5).rsi()
    df['ema_diff'] = EMAIndicator(df['Close'], 5).ema_indicator() - EMAIndicator(df['Close'], 20).ema_indicator()
    df['macd'] = MACD(df['Close']).macd_diff()
    df['stoch'] = StochasticOscillator(df['High'], df['Low'], df['Close'], 14).stoch()
    bb = BollingerBands(df['Close'], 20, 2)
    df['bb_pos'] = (df['Close'] - bb.bollinger_lband()) / (bb.bollinger_hband() - bb.bollinger_lband())
    df['ret1'] = df['Close'].pct_change(1)
    df['ret3'] = df['Close'].pct_change(3)
    df['ret5'] = df['Close'].pct_change(5)
    df['body'] = (df['Close'] - df['Open']) / df['Open']
    df['range'] = (df['High'] - df['Low']) / df['Open']
    df['upper_wick'] = (df['High'] - df[['Open','Close']].max(axis=1)) / df['Open']
    df['lower_wick'] = (df[['Open','Close']].min(axis=1) - df['Low']) / df['Open']
    return df

if st.button('🔔 Get Signal', type='primary', use_container_width=True):
    with st.spinner('Downloading live data and training model...'):
        raw = load_data(PAIRS[pair_name])
        if len(raw) < 500:
            st.error('Not enough data. The market may be closed (weekend). Try again when the market is open.')
            st.stop()

        df = add_features(raw)
        latest_row = df[FEATURES].iloc[[-1]]
        last_time = df.index[-1]
        last_price = df['Close'].iloc[-1]

        df['target'] = (df['Close'].shift(-expiry) > df['Close']).astype(int)
        df = df.dropna()
        X, y = df[FEATURES], df['target']
        split = int(len(df) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        model = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=30, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba > 0.5).astype(int)
        overall_acc = accuracy_score(y_test, pred)
        mask = (proba > confidence) | (proba < 1 - confidence)
        if mask.sum() > 0:
            conf_acc = accuracy_score(y_test[mask], pred[mask])
            conf_count = int(mask.sum())
        else:
            conf_acc, conf_count = None, 0

        prob_up = model.predict_proba(latest_row)[0][1]

    st.write(f'**{pair_name}** | last price: {last_price:.5f} | last candle: {last_time}')

    if prob_up > confidence:
        st.success(f'🟢 GREEN (CALL / UP) for {expiry} minute')
    elif prob_up < 1 - confidence:
        st.error(f'🔴 RED (PUT / DOWN) for {expiry} minute')
    else:
        st.warning('⚪ NO TRADE: model is not confident. Skip this one.')

    c1, c2, c3 = st.columns(3)
    c1.metric('Chance UP', f'{prob_up*100:.1f}%')
    c2.metric('Overall accuracy', f'{overall_acc*100:.1f}%')
    if conf_acc is not None:
        c3.metric('Accuracy on strong signals', f'{conf_acc*100:.1f}%', f'{conf_count} signals tested')
    else:
        c3.metric('Accuracy on strong signals', 'n/a')

    st.info('Accuracy is measured on old data the model had not seen. Real results are usually lower. Yahoo data can be a few minutes late, so only trust the signal if the last candle time above is very recent. Track your own results on a demo account first.')
