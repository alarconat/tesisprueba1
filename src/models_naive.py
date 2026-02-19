from sktime.forecasting.naive import NaiveForecaster

def naive_last(train, fh):
    """Predicción basada en el último valor observado."""
    model = NaiveForecaster(strategy="last")
    model.fit(train)
    return model.predict(fh)

def naive_seasonal(train, fh, sp=12):
    """
    Predicción Naive Estacional. 
    Para datos mensuales de inflación, sp=12 (un año).
    """
    # En sktime, el 'Seasonal Naive' se hace con strategy='last' y definiendo el sp
    model = NaiveForecaster(strategy="last", sp=sp)
    model.fit(train)
    return model.predict(fh)