import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

def lstm_model(train, test):
    # Convertir a valores numéricos (ignorar el PeriodIndex para la red neuronal)
    train_values = train.values.reshape(-1, 1)
    test_values = test.values.reshape(-1, 1)
    
    # (Aquí va tu lógica de creación de ventanas/lags para el LSTM)
    # ... ejemplo simplificado ...
    
    model = Sequential([
        LSTM(50, activation='relu', input_shape=(1, 1)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    
    # Entrenar (usamos datos ficticios de ejemplo para la estructura)
    X_train = train_values[:-1].reshape(-1, 1, 1)
    y_train = train_values[1:]
    model.fit(X_train, y_train, epochs=10, verbose=0)
    
    # Predecir (simplificado)
    # Debes asegurarte de que la salida tenga el mismo índice que 'test'
    predictions = model.predict(test_values.reshape(-1, 1, 1))
    
    return pd.Series(predictions.flatten(), index=test.index)