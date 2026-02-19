from sktime.forecasting.arima import AutoARIMA


def arima_model(train, fh, sp=12):
    model = AutoARIMA(sp=sp, suppress_warnings=True)
    model.fit(train)
    return model.predict(fh)
