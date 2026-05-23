import matplotlib.pyplot as plt
import numpy as np

def evaluate(y_test, preds):
    rmse = np.sqrt(((y_test - preds) ** 2).mean())
    return rmse

#==================================
# LINE GRAPH PLOTTING FUNCTION
#==================================

def plot_results(y_test, preds, title):
    plt.figure(figsize=(10,5))
    plt.plot(y_test.values, label="Actual")
    plt.plot(preds, label="Predicted")
    plt.title(title)
    plt.legend()
    plt.grid()
    plt.show()