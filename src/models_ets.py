from sktime.forecasting.exp_smoothing import ExponentialSmoothing


def ets_model(train, fh, sp=12):
    model = ExponentialSmoothing(
        trend="add",
        seasonal="add",
        sp=sp
    )
    model.fit(train)
    return model.predict(fh)
