from config import STOCKS, START_DATE, END_DATE, TEST_SIZE
from data_loader import load_data
from feature_engineering import create_features
from model import get_model
from utils import evaluate, plot_results

from sklearn.preprocessing import StandardScaler
import numpy as np

results = {}

for stock in STOCKS:
    print(f"\nProcessing {stock}")

    data = load_data(stock, START_DATE, END_DATE)

    X, y = create_features(data)

    split = int(len(X) * (1 - TEST_SIZE))

    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    #================================================
    #  SCALING FEATURES (IMPORTANT FOR RANDOM FOREST)
    #================================================

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = get_model()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    rmse = evaluate(y_test, preds)
    print(f"{stock} RMSE: {rmse:.2f}")

    results[stock] = y_test.values

    plot_results(y_test, preds, f"{stock} Prediction")

#----- IF YOU USE MORE THAN ONE STOCK YOU CAN UNCOMMENT THIS TO COMPARE THEM ALL IN ONE PLOT -----

# #===========================
# # COMBINED STOCK COMPARISON
# #===========================
# import matplotlib.pyplot as plt

# plt.figure(figsize=(12,6))

# for stock in results:
#     plt.plot(results[stock], label=stock)

# plt.title("Stock Comparison")
# plt.legend()
# plt.grid()
# plt.show()