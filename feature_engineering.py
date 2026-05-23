import pandas as pd

def create_features(data):
    df = data.copy()

    df['MA10'] = df['Close'].rolling(10).mean()
    df['MA50'] = df['Close'].rolling(50).mean()

    df['Return'] = df['Close'].pct_change()
    df['Volatility'] = df['Return'].rolling(10).std()

    df['Next_Close'] = df['Close'].shift(-1)

    df.dropna(inplace=True)

    features = ['Open', 'High', 'Low', 'Volume',
                'MA10', 'MA50', 'Return', 'Volatility']

    return df[features], df['Next_Close']