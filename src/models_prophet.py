from prophet import Prophet
import pandas as pd

def prophet_model(train, test_index):
    # 1. Convertir la serie de entrenamiento (PeriodIndex) a DataFrame (Timestamp)
    df_train = train.to_timestamp().reset_index()
    df_train.columns = ['ds', 'y']
    
    # 2. Configurar y entrenar el modelo
    model = Prophet(yearly_seasonality=True, daily_seasonality=False, weekly_seasonality=False)
    model.fit(df_train)
    
    # 3. Crear el horizonte de predicción usando el índice de test convertido
    future = test_index.to_timestamp().to_frame(index=False, name='ds')
    
    # 4. Predecir
    forecast = model.predict(future)
    
    # 5. Devolver como Serie con el índice original (PeriodIndex) para que coincida con los demás
    return pd.Series(forecast['yhat'].values, index=test_index)