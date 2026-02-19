from src.preprocessing import load_data, train_test_split, create_forecasting_horizon
from src.models_naive import naive_last, naive_seasonal
from src.models_ets import ets_model
from src.models_arima import arima_model
from src.models_regression import regression_model
from src.models_prophet import prophet_model
from src.models_lstm import lstm_model
from src.evaluation import evaluate_models

import os
import matplotlib.pyplot as plt
import pandas as pd

def main():
    # 1. Cargar datos (Asegúrate que load_data use sep=';' y decimales=',')
    path = "data/8.1.4.ÍNDICE DE PRECIOS AL CONSUMIDOR (base 1982=100) POR MES, SEGÚN AÑO. PERIODO 2010-2021.csv"
    y = load_data(path)

    # Verificación de seguridad
    if y is None or len(y) == 0:
        print("Error: No se pudieron cargar los datos. Revisa el formato del CSV.")
        return

    # 2. División de datos
    train, test = train_test_split(y)

    # Verificación de seguridad para el conjunto de prueba
    if len(test) == 0:
        print(f"Error: El conjunto de test está vacío. Total datos: {len(y)}. Ajusta el split.")
        return

    # 3. Crear Horizonte de Predicción (fh)
    fh = create_forecasting_horizon(test.index)
    
    print(f"--- Iniciando Experimento ---")
    print(f"Datos de entrenamiento: {len(train)} meses")
    print(f"Datos de prueba: {len(test)} meses")

    predictions = {}

    # 4. Ejecución de Modelos
    try:
        predictions["Naive"] = naive_last(train, fh)
        predictions["Seasonal Naive"] = naive_seasonal(train, fh)
        predictions["ETS"] = ets_model(train, fh)
        predictions["ARIMA"] = arima_model(train, fh)
        predictions["Regresion"] = regression_model(train, fh)
        
        # Prophet suele requerir el índice de test completo para generar fechas
        predictions["Prophet"] = prophet_model(train, test.index)
        
        # LSTM requiere el set de test para validación interna o forma
        predictions["LSTM"] = lstm_model(train, test)

        # 5. Evaluación
        results = evaluate_models(train, test, predictions)
        print("\nResultados de Métricas:")
        print(results)

        # 6. Guardar Resultados
        os.makedirs("results/plots", exist_ok=True)
        os.makedirs("results/tables", exist_ok=True)

        results.to_csv("results/metrics.csv", index=False)
        # Intentar guardar a LaTeX (requiere jinja2 o tabulate a veces)
        try:
            results.to_latex("results/tables/metrics_table.tex", index=False)
        except:
            print("Nota: No se pudo exportar a LaTeX (posible falta de librería jinja2).")

        # 7. Gráfico comparativo
        plt.figure(figsize=(12, 6))
        plt.plot(train.index.to_timestamp(), train, label="Entrenamiento", color='black', linewidth=1.5)
        plt.plot(test.index.to_timestamp(), test, label="Real (Test)", color='blue', linestyle='--')

        for name, pred in predictions.items():
            # Convertimos el índice a timestamp para que Matplotlib no falle con PeriodIndex
            plt.plot(pred.index.to_timestamp(), pred, label=f"Pred: {name}")

        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.title("Comparación de Modelos - Inflación Paraguay (IPC 1982=100)")
        plt.xlabel("Fecha")
        plt.ylabel("Valor IPC / Inflación")
        
        plot_path = "results/plots/comparacion_modelos.png"
        plt.savefig(plot_path)
        plt.close()
        print(f"\nGráfico guardado en: {plot_path}")

    except Exception as e:
        print(f"Ocurrió un error durante la ejecución: {e}")

if __name__ == "__main__":
    main()