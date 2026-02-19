from sktime.forecasting.compose import make_reduction
from sklearn.linear_model import LinearRegression


def regression_model(train, fh, window_length=12):
    reg = make_reduction(
        LinearRegression(),
        window_length=window_length,
        strategy="recursive"
    )
    reg.fit(train)
    return reg.predict(fh)
