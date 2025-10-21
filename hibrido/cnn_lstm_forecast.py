"""
Modelo Híbrido CNN-LSTM para Forecasting de Consumo de Energía
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo para gráficos
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (15, 6)

class EnergyForecastCNNLSTM:
    """
    Modelo híbrido CNN-LSTM para forecasting de consumo de energía
    """

    def __init__(self, sequence_length=30, forecast_horizon=7):
        """
        Args:
            sequence_length: Número de días históricos a usar
            forecast_horizon: Número de días a predecir hacia adelante
        """
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.scaler_features = StandardScaler()
        self.scaler_target = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None
        self.history = None

    def load_and_preprocess_data(self, filepath):
        """
        Carga y preprocesa los datos del CSV
        """
        print("Cargando datos...")
        df = pd.read_csv(filepath)

        # Convertir fecha
        df['fecha'] = pd.to_datetime(df['fecha'], format='%d/%m/%Y')
        df = df.sort_values('fecha').reset_index(drop=True)

        # Reemplazar comas por puntos en columnas numéricas
        numeric_cols = ['consumo', 'potencia_pico', 'hora_potencia_pico', 'temp_media_gba']
        for col in numeric_cols:
            df[col] = df[col].astype(str).str.replace(',', '.').astype(float)

        # Codificar tipo de día
        df['tipo_dia_encoded'] = self.label_encoder.fit_transform(df['tipo_dia'])

        # Crear características temporales
        df['dia_semana'] = df['fecha'].dt.dayofweek
        df['mes'] = df['fecha'].dt.month
        df['dia_mes'] = df['fecha'].dt.day
        df['trimestre'] = df['fecha'].dt.quarter
        df['dia_año'] = df['fecha'].dt.dayofyear

        # Características cíclicas (importante para series temporales)
        df['dia_semana_sin'] = np.sin(2 * np.pi * df['dia_semana'] / 7)
        df['dia_semana_cos'] = np.cos(2 * np.pi * df['dia_semana'] / 7)
        df['mes_sin'] = np.sin(2 * np.pi * df['mes'] / 12)
        df['mes_cos'] = np.cos(2 * np.pi * df['mes'] / 12)
        df['dia_año_sin'] = np.sin(2 * np.pi * df['dia_año'] / 365)
        df['dia_año_cos'] = np.cos(2 * np.pi * df['dia_año'] / 365)

        # Características de lag
        for lag in [1, 7, 14, 30]:
            df[f'consumo_lag_{lag}'] = df['consumo'].shift(lag)
            df[f'temp_lag_{lag}'] = df['temp_media_gba'].shift(lag)

        # Rolling statistics
        for window in [7, 14, 30]:
            df[f'consumo_rolling_mean_{window}'] = df['consumo'].rolling(window=window).mean()
            df[f'consumo_rolling_std_{window}'] = df['consumo'].rolling(window=window).std()
            df[f'temp_rolling_mean_{window}'] = df['temp_media_gba'].rolling(window=window).mean()

        # Eliminar NaN generados por lags y rolling
        df = df.dropna().reset_index(drop=True)

        self.df = df
        print(f"Datos cargados: {len(df)} registros")
        print(f"Rango de fechas: {df['fecha'].min()} a {df['fecha'].max()}")
        print(f"\nColumnas creadas: {len(df.columns)}")

        return df

    def create_sequences(self, df):
        """
        Crea secuencias para el modelo CNN-LSTM
        """
        print("\nCreando secuencias temporales...")

        # Seleccionar features
        feature_cols = [col for col in df.columns if col not in ['fecha', 'tipo_dia', 'consumo']]
        target_col = 'consumo'

        # Normalizar
        features_scaled = self.scaler_features.fit_transform(df[feature_cols])
        target_scaled = self.scaler_target.fit_transform(df[[target_col]])

        X, y = [], []

        for i in range(len(df) - self.sequence_length - self.forecast_horizon + 1):
            # Secuencia de features
            X.append(features_scaled[i:i + self.sequence_length])
            # Target (puede ser 1 día o múltiples días)
            if self.forecast_horizon == 1:
                y.append(target_scaled[i + self.sequence_length])
            else:
                y.append(target_scaled[i + self.sequence_length:i + self.sequence_length + self.forecast_horizon])

        X = np.array(X)
        y = np.array(y)

        print(f"Shape de X: {X.shape}")  # (samples, sequence_length, features)
        print(f"Shape de y: {y.shape}")

        self.feature_cols = feature_cols
        return X, y

    def build_cnn_lstm_model(self, input_shape):
        """
        Construye la arquitectura híbrida CNN-LSTM

        Arquitectura:
        1. CNN layers: Extraen características locales de la serie temporal
        2. LSTM layers: Capturan dependencias temporales de largo plazo
        3. Dense layers: Realizan la predicción final
        """
        print("\nConstruyendo modelo híbrido CNN-LSTM...")

        model = models.Sequential([
            # Bloque CNN 1: Extracción de características locales
            layers.Conv1D(filters=64, kernel_size=3, activation='relu',
                         input_shape=input_shape, padding='same'),
            layers.BatchNormalization(),
            layers.Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),

            # Bloque CNN 2: Características más abstractas
            layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.Dropout(0.3),

            # Bloque LSTM: Captura de dependencias temporales
            layers.LSTM(units=128, return_sequences=True),
            layers.Dropout(0.3),
            layers.LSTM(units=64, return_sequences=False),
            layers.Dropout(0.3),

            # Capas densas para predicción
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),

            # Capa de salida
            layers.Dense(self.forecast_horizon if self.forecast_horizon > 1 else 1)
        ])

        # Compilar modelo
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mse']
        )

        print(model.summary())
        self.model = model
        return model

    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """
        Entrena el modelo con callbacks
        """
        print("\nEntrenando modelo...")

        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'best_cnn_lstm_model.keras',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]

        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        self.history = history
        return history

    def evaluate(self, X_test, y_test):
        """
        Evalúa el modelo en el conjunto de prueba
        """
        print("\nEvaluando modelo...")

        # Predicciones
        y_pred_scaled = self.model.predict(X_test)

        # Desnormalizar
        y_test_original = self.scaler_target.inverse_transform(
            y_test.reshape(-1, self.forecast_horizon if self.forecast_horizon > 1 else 1)
        )
        y_pred_original = self.scaler_target.inverse_transform(
            y_pred_scaled.reshape(-1, self.forecast_horizon if self.forecast_horizon > 1 else 1)
        )

        # Métricas
        mae = mean_absolute_error(y_test_original, y_pred_original)
        mse = mean_squared_error(y_test_original, y_pred_original)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_original, y_pred_original)
        mape = np.mean(np.abs((y_test_original - y_pred_original) / y_test_original)) * 100

        print("\n" + "="*50)
        print("MÉTRICAS DEL MODELO CNN-LSTM")
        print("="*50)
        print(f"MAE (Mean Absolute Error):      {mae:.2f} GWh")
        print(f"MSE (Mean Squared Error):       {mse:.2f}")
        print(f"RMSE (Root Mean Squared Error): {rmse:.2f} GWh")
        print(f"R² Score:                       {r2:.4f}")
        print(f"MAPE (Mean Absolute % Error):   {mape:.2f}%")
        print("="*50)

        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'mape': mape,
            'y_test': y_test_original,
            'y_pred': y_pred_original
        }

    def plot_training_history(self):
        """
        Visualiza el historial de entrenamiento
        """
        if self.history is None:
            print("No hay historial de entrenamiento disponible")
            return

        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Loss
        axes[0].plot(self.history.history['loss'], label='Train Loss', linewidth=2)
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_title('Model Loss During Training', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss (MSE)', fontsize=12)
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)

        # MAE
        axes[1].plot(self.history.history['mae'], label='Train MAE', linewidth=2)
        axes[1].plot(self.history.history['val_mae'], label='Validation MAE', linewidth=2)
        axes[1].set_title('Model MAE During Training', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('MAE', fontsize=12)
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('training_history_cnn_lstm.png', dpi=300, bbox_inches='tight')
        print("\nGráfico guardado: training_history_cnn_lstm.png")
        plt.show()

    def plot_predictions(self, results, n_samples=200):
        """
        Visualiza predicciones vs valores reales
        """
        y_test = results['y_test'].flatten()
        y_pred = results['y_pred'].flatten()

        # Tomar solo las últimas n_samples para mejor visualización
        y_test_plot = y_test[-n_samples:]
        y_pred_plot = y_pred[-n_samples:]

        fig, axes = plt.subplots(2, 2, figsize=(18, 12))

        # 1. Serie temporal de predicciones
        axes[0, 0].plot(y_test_plot, label='Consumo Real', linewidth=2, alpha=0.8)
        axes[0, 0].plot(y_pred_plot, label='Predicción CNN-LSTM', linewidth=2, alpha=0.8)
        axes[0, 0].set_title(f'Predicciones CNN-LSTM (últimos {n_samples} días)',
                            fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Días', fontsize=12)
        axes[0, 0].set_ylabel('Consumo (GWh)', fontsize=12)
        axes[0, 0].legend(fontsize=11)
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Scatter plot
        axes[0, 1].scatter(y_test, y_pred, alpha=0.5, s=20)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        axes[0, 1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Línea ideal')
        axes[0, 1].set_title('Predicciones vs Valores Reales', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Consumo Real (GWh)', fontsize=12)
        axes[0, 1].set_ylabel('Consumo Predicho (GWh)', fontsize=12)
        axes[0, 1].legend(fontsize=11)
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Distribución de errores
        errors = y_test - y_pred
        axes[1, 0].hist(errors, bins=50, edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(x=0, color='r', linestyle='--', linewidth=2, label='Error = 0')
        axes[1, 0].set_title('Distribución de Errores', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Error (GWh)', fontsize=12)
        axes[1, 0].set_ylabel('Frecuencia', fontsize=12)
        axes[1, 0].legend(fontsize=11)
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Errores a lo largo del tiempo
        axes[1, 1].plot(errors[-n_samples:], linewidth=1.5, alpha=0.7)
        axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[1, 1].fill_between(range(len(errors[-n_samples:])), errors[-n_samples:], 0, alpha=0.3)
        axes[1, 1].set_title(f'Errores de Predicción (últimos {n_samples} días)',
                            fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Días', fontsize=12)
        axes[1, 1].set_ylabel('Error (GWh)', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('predictions_cnn_lstm.png', dpi=300, bbox_inches='tight')
        print("Gráfico guardado: predictions_cnn_lstm.png")
        plt.show()

    def predict_future(self, n_days=30):
        """
        Realiza predicciones para los próximos n_days
        """
        print(f"\nGenerando predicciones para los próximos {n_days} días...")

        # Tomar los últimos datos
        last_sequence = self.scaler_features.transform(
            self.df[self.feature_cols].iloc[-self.sequence_length:]
        )

        predictions = []
        current_sequence = last_sequence.copy()

        for _ in range(n_days):
            # Predecir siguiente valor
            pred_scaled = self.model.predict(current_sequence.reshape(1, self.sequence_length, -1), verbose=0)
            pred_original = self.scaler_target.inverse_transform(pred_scaled.reshape(-1, 1))
            predictions.append(pred_original[0, 0])

            # Actualizar secuencia (simplificado - en producción necesitaría actualizar todas las features)
            current_sequence = np.roll(current_sequence, -1, axis=0)

        # Crear DataFrame con predicciones
        last_date = self.df['fecha'].iloc[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=n_days, freq='D')

        forecast_df = pd.DataFrame({
            'fecha': future_dates,
            'consumo_predicho': predictions
        })

        print("\nPredicciones futuras:")
        print(forecast_df.head(10))

        # Visualizar
        plt.figure(figsize=(15, 6))
        plt.plot(self.df['fecha'].iloc[-90:], self.df['consumo'].iloc[-90:],
                label='Histórico', linewidth=2, marker='o', markersize=3)
        plt.plot(forecast_df['fecha'], forecast_df['consumo_predicho'],
                label='Predicción', linewidth=2, marker='s', markersize=4, color='red')
        plt.axvline(x=last_date, color='gray', linestyle='--', linewidth=2, alpha=0.7,
                   label='Inicio predicción')
        plt.title(f'Forecast de Consumo - Próximos {n_days} días', fontsize=14, fontweight='bold')
        plt.xlabel('Fecha', fontsize=12)
        plt.ylabel('Consumo (GWh)', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('future_forecast_cnn_lstm.png', dpi=300, bbox_inches='tight')
        print("\nGráfico guardado: future_forecast_cnn_lstm.png")
        plt.show()

        return forecast_df


def main():
    """
    Función principal para ejecutar el pipeline completo
    """
    print("="*70)
    print("MODELO HÍBRIDO CNN-LSTM PARA FORECASTING DE CONSUMO DE ENERGÍA")
    print("="*70)

    # Parámetros
    SEQUENCE_LENGTH = 30  # Usar 30 días históricos
    FORECAST_HORIZON = 1  # Predecir 1 día adelante
    TEST_SIZE = 0.15
    VAL_SIZE = 0.15
    EPOCHS = 100
    BATCH_SIZE = 32

    # 1. Inicializar modelo
    forecaster = EnergyForecastCNNLSTM(
        sequence_length=SEQUENCE_LENGTH,
        forecast_horizon=FORECAST_HORIZON
    )

    # 2. Cargar y preprocesar datos
    df = forecaster.load_and_preprocess_data('data.csv')

    # 3. Crear secuencias
    X, y = forecaster.create_sequences(df)

    # 4. Dividir datos
    # Primero separar test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, shuffle=False
    )

    # Luego separar train y validation del resto
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE/(1-TEST_SIZE), shuffle=False
    )

    print(f"\nDivisión de datos:")
    print(f"  Train:      {len(X_train)} muestras")
    print(f"  Validation: {len(X_val)} muestras")
    print(f"  Test:       {len(X_test)} muestras")

    # 5. Construir modelo
    input_shape = (X_train.shape[1], X_train.shape[2])  # (sequence_length, n_features)
    forecaster.build_cnn_lstm_model(input_shape)

    # 6. Entrenar
    history = forecaster.train(
        X_train, y_train,
        X_val, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )

    # 7. Evaluar
    results = forecaster.evaluate(X_test, y_test)

    # 8. Visualizaciones
    forecaster.plot_training_history()
    forecaster.plot_predictions(results, n_samples=200)

    # 9. Predicciones futuras
    future_forecast = forecaster.predict_future(n_days=30)

    # Guardar predicciones
    future_forecast.to_csv('future_predictions_cnn_lstm.csv', index=False)
    print("\nPredicciones guardadas en: future_predictions_cnn_lstm.csv")

    print("\n" + "="*70)
    print("PROCESO COMPLETADO EXITOSAMENTE")
    print("="*70)
    print("\nArchivos generados:")
    print("  - best_cnn_lstm_model.keras (modelo entrenado)")
    print("  - training_history_cnn_lstm.png (historial de entrenamiento)")
    print("  - predictions_cnn_lstm.png (visualización de predicciones)")
    print("  - future_forecast_cnn_lstm.png (forecast futuro)")
    print("  - future_predictions_cnn_lstm.csv (predicciones en CSV)")


if __name__ == "__main__":
    main()
