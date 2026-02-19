import numpy as np
import pandas as pd
from sktime.performance_metrics.forecasting import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)


def mase(train, test, pred):
    naive_forecast = train.shift(1)
    naive_mae = np.mean(np.abs(train[1:] - naive_forecast[1:]))
    model_mae = np.mean(np.abs(test - pred))
    return model_mae / naive_mae


def evaluate_models(train, test, predictions_dict):
    results = []

    for name, pred in predictions_dict.items():
        results.append([
            name,
            mean_absolute_error(test, pred),
            np.sqrt(mean_squared_error(test, pred)),
            mean_absolute_percentage_error(test, pred),
            mase(train, test, pred)
        ])

    return pd.DataFrame(
        results,
        columns=["Modelo", "MAE", "RMSE", "MAPE", "MASE"]
    )
