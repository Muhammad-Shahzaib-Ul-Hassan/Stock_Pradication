import yfinance as yf

def load_data(stock, start, end):
    data = yf.download(stock, start=start, end=end)
    return data