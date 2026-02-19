import pandas as pd
import numpy as np
from sktime.forecasting.model_selection import temporal_train_test_split
from sktime.forecasting.base import ForecastingHorizon

def load_data(file_path):
    """
    Carga el CSV del IPC, transforma de formato ancho a largo y 
    devuelve una Serie de pandas con PeriodIndex.
    """
    # 1. Leer el archivo con los separadores correctos según el archivo 
    df = pd.read_csv(file_path, sep=';', decimal=',', thousands='.')

    # 2. Seleccionar solo las columnas de meses y el año
    meses_cols = ['ENE.', 'FEB.', 'MAR.', 'ABR.', 'MAY.', 'JUN.', 
                  'JUL.', 'AGO.', 'SET.', 'OCT.', 'NOV.', 'DIC.']
    df_months = df[['ANO'] + meses_cols]

    # 3. Transformar de formato ancho a largo (Melt)
    df_long = df_months.melt(id_vars=['ANO'], var_name='MES', value_name='IPC')

    # 4. Mapear meses abreviados a números
    mes_map = {
        'ENE.': 1, 'FEB.': 2, 'MAR.': 3, 'ABR.': 4, 'MAY.': 5, 'JUN.': 6,
        'JUL.': 7, 'AGO.': 8, 'SET.': 9, 'OCT.': 10, 'NOV.': 11, 'DIC.': 12
    }
    df_long['MES_NUM'] = df_long['MES'].map(mes_map)

    # 5. Crear columna de fecha y ordenar
    df_long['FECHA'] = pd.to_datetime(df_long['ANO'].astype(str) + '-' + 
                                     df_long['MES_NUM'].astype(str) + '-01')
    df_long = df_long.sort_values('FECHA')

    # 6. Convertir a Serie con PeriodIndex (Requerido por sktime)
    y = df_long.set_index('FECHA')['IPC']
    y.index = y.index.to_period('M')
    
    return y

def train_test_split(y, test_size=12):
    """
    Divide los datos. Por defecto toma los últimos 12 meses como test.
    """
    # Usamos temporal_train_test_split para series temporales
    y_train, y_test = temporal_train_test_split(y, test_size=test_size)
    return y_train, y_test

def create_forecasting_horizon(test_index):
    """
    Crea el objeto ForecastingHorizon necesario para sktime.
    """
    return ForecastingHorizon(test_index, is_relative=False)