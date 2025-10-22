"""
Modelo Híbrido CNN-LSTM para Forecasting de Consumo de Energía - PyTorch
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import warnings
import json

warnings.filterwarnings('ignore')

# Configuración de estilo para gráficos
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (15, 6)

# Configurar device (GPU si está disponible, MPS para Apple Silicon, sino CPU)
if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"Usando GPU: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = torch.device('mps')
    print("Usando Apple Silicon (MPS)")
else:
    device = torch.device('cpu')
    print("Usando CPU")


class EnergyDataset(Dataset):
    """
    Dataset personalizado para PyTorch
    """
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class CNNLSTMModel(nn.Module):
    """
    Modelo híbrido CNN-LSTM implementado en PyTorch

    Arquitectura:
    1. CNN layers: Extraen características locales de la serie temporal
    2. LSTM layers: Capturan dependencias temporales de largo plazo
    3. Dense layers: Realizan la predicción final
    """

    def __init__(self, input_channels, sequence_length, forecast_horizon=1):
        super(CNNLSTMModel, self).__init__()

        # Bloque CNN 1
        self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=64,
                               kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=64,
                               kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.dropout1 = nn.Dropout(0.3)

        # Bloque CNN 2
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128,
                               kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.conv4 = nn.Conv1d(in_channels=128, out_channels=128,
                               kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.dropout2 = nn.Dropout(0.3)

        # Calcular dimensión después de pooling
        pooled_length = sequence_length // 4  # 2 pooling layers with size 2

        # Bloque LSTM. Captura el contexto temporal
        self.lstm1 = nn.LSTM(input_size=128, hidden_size=128,
                            num_layers=1, batch_first=True, dropout=0)
        self.dropout3 = nn.Dropout(0.3)

        # Refina la comprension temporal
        self.lstm2 = nn.LSTM(input_size=128, hidden_size=64,
                            num_layers=1, batch_first=True, dropout=0)
        self.dropout4 = nn.Dropout(0.3)

        # Capas densas
        self.fc1 = nn.Linear(64, 128)
        self.bn5 = nn.BatchNorm1d(128)
        self.dropout5 = nn.Dropout(0.3)

        self.fc2 = nn.Linear(128, 64)
        self.bn6 = nn.BatchNorm1d(64)
        self.dropout6 = nn.Dropout(0.2)

        self.fc3 = nn.Linear(64, forecast_horizon)

        self.relu = nn.ReLU()

    def forward(self, x):
        # Input shape: (batch, sequence_length, features)
        # Transponer para CNN: (batch, features, sequence_length)
        x = x.transpose(1, 2)

        # Bloque CNN 1
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)

        # Bloque CNN 2
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)

        # Transponer para LSTM: (batch, sequence_length, features)
        x = x.transpose(1, 2)

        # Bloque LSTM
        x, _ = self.lstm1(x)
        x = self.dropout3(x)

        x, _ = self.lstm2(x)
        x = self.dropout4(x)

        # Tomar solo el último timestep
        x = x[:, -1, :]

        # Capas densas
        x = self.relu(self.bn5(self.fc1(x)))
        x = self.dropout5(x)

        x = self.relu(self.bn6(self.fc2(x)))
        x = self.dropout6(x)

        x = self.fc3(x)

        return x


class EnergyForecastCNNLSTMPyTorch:
    """
    Clase para manejar el forecasting con CNN-LSTM en PyTorch
    """

    def __init__(self, sequence_length=30, forecast_horizon=1):
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.scaler_features = StandardScaler()
        self.scaler_target = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.train_maes = []
        self.val_maes = []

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

        # Características cíclicas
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

        # Eliminar NaN
        df = df.dropna().reset_index(drop=True)

        self.df = df
        print(f"Datos cargados: {len(df)} registros")
        print(f"Rango de fechas: {df['fecha'].min()} a {df['fecha'].max()}")
        print(f"\nColumnas creadas: {len(df.columns)}")

        return df

    def create_sequences(self, df):
        """
        Crea secuencias para el modelo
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
            X.append(features_scaled[i:i + self.sequence_length])
            if self.forecast_horizon == 1:
                y.append(target_scaled[i + self.sequence_length])
            else:
                y.append(target_scaled[i + self.sequence_length:i + self.sequence_length + self.forecast_horizon])

        X = np.array(X)
        y = np.array(y)

        print(f"Shape de X: {X.shape}")
        print(f"Shape de y: {y.shape}")

        self.feature_cols = feature_cols
        return X, y

    def build_model(self, input_shape):
        """
        Construye el modelo CNN-LSTM
        """
        print("\nConstruyendo modelo híbrido CNN-LSTM en PyTorch...")

        sequence_length, n_features = input_shape

        model = CNNLSTMModel(
            input_channels=n_features,
            sequence_length=sequence_length,
            forecast_horizon=self.forecast_horizon
        )

        model = model.to(self.device)

        # Contar parámetros
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"\nTotal de parámetros: {total_params:,}")
        print(f"Parámetros entrenables: {trainable_params:,}")
        print(f"Device: {self.device}")

        self.model = model
        return model

    def train(self, train_loader, val_loader, epochs=100, lr=0.001, patience=20):
        """
        Entrena el modelo
        """
        print("\nEntrenando modelo...")

        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )

        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0
            train_mae = 0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                train_mae += torch.mean(torch.abs(outputs - batch_y)).item()

            train_loss /= len(train_loader)
            train_mae /= len(train_loader)

            # Validation
            self.model.eval()
            val_loss = 0
            val_mae = 0

            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)

                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)

                    val_loss += loss.item()
                    val_mae += torch.mean(torch.abs(outputs - batch_y)).item()

            val_loss /= len(val_loader)
            val_mae /= len(val_loader)

            # Guardar métricas
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_maes.append(train_mae)
            self.val_maes.append(val_mae)

            # Scheduler
            scheduler.step(val_loss)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_cnn_lstm_pytorch.pth')
                print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                      f"Train MAE: {train_mae:.4f}, Val MAE: {val_mae:.4f} - Model saved!")
            else:
                patience_counter += 1
                print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                      f"Train MAE: {train_mae:.4f}, Val MAE: {val_mae:.4f}")

            if patience_counter >= patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break

        # Cargar mejor modelo
        self.model.load_state_dict(torch.load('best_cnn_lstm_pytorch.pth'))
        print("\nEntrenamiento completado. Mejor modelo cargado.")

    def evaluate(self, test_loader):
        """
        Evalúa el modelo
        """
        print("\nEvaluando modelo...")

        self.model.eval()
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)

                all_predictions.append(outputs.cpu().numpy())
                all_targets.append(batch_y.numpy())

        y_pred_scaled = np.concatenate(all_predictions)
        y_test_scaled = np.concatenate(all_targets)

        # Desnormalizar
        y_test_original = self.scaler_target.inverse_transform(
            y_test_scaled.reshape(-1, self.forecast_horizon if self.forecast_horizon > 1 else 1)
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
        print("MÉTRICAS DEL MODELO CNN-LSTM (PyTorch)")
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
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Loss
        axes[0].plot(self.train_losses, label='Train Loss', linewidth=2)
        axes[0].plot(self.val_losses, label='Validation Loss', linewidth=2)
        axes[0].set_title('Model Loss During Training (PyTorch)', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss (MSE)', fontsize=12)
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)

        # MAE
        axes[1].plot(self.train_maes, label='Train MAE', linewidth=2)
        axes[1].plot(self.val_maes, label='Validation MAE', linewidth=2)
        axes[1].set_title('Model MAE During Training (PyTorch)', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('MAE', fontsize=12)
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('training_history_pytorch.png', dpi=300, bbox_inches='tight')
        print("\nGráfico guardado: training_history_pytorch.png")
        plt.show()

    def plot_predictions(self, results, n_samples=200):
        """
        Visualiza predicciones vs valores reales
        """
        y_test = results['y_test'].flatten()
        y_pred = results['y_pred'].flatten()

        y_test_plot = y_test[-n_samples:]
        y_pred_plot = y_pred[-n_samples:]

        fig, axes = plt.subplots(2, 2, figsize=(18, 12))

        # 1. Serie temporal
        axes[0, 0].plot(y_test_plot, label='Consumo Real', linewidth=2, alpha=0.8)
        axes[0, 0].plot(y_pred_plot, label='Predicción CNN-LSTM (PyTorch)', linewidth=2, alpha=0.8)
        axes[0, 0].set_title(f'Predicciones PyTorch (últimos {n_samples} días)',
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

        # 4. Errores en el tiempo
        axes[1, 1].plot(errors[-n_samples:], linewidth=1.5, alpha=0.7)
        axes[1, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[1, 1].fill_between(range(len(errors[-n_samples:])), errors[-n_samples:], 0, alpha=0.3)
        axes[1, 1].set_title(f'Errores de Predicción (últimos {n_samples} días)',
                            fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Días', fontsize=12)
        axes[1, 1].set_ylabel('Error (GWh)', fontsize=12)
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('predictions_pytorch.png', dpi=300, bbox_inches='tight')
        print("Gráfico guardado: predictions_pytorch.png")
        plt.show()

    def predict_future(self, n_days=30):
        """
        Realiza predicciones futuras
        """
        print(f"\nGenerando predicciones para los próximos {n_days} días...")

        last_sequence = self.scaler_features.transform(
            self.df[self.feature_cols].iloc[-self.sequence_length:]
        )

        predictions = []
        current_sequence = torch.FloatTensor(last_sequence).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            for _ in range(n_days):
                pred_scaled = self.model(current_sequence)
                pred_original = self.scaler_target.inverse_transform(
                    pred_scaled.cpu().numpy().reshape(-1, 1)
                )
                predictions.append(pred_original[0, 0])

                # Actualizar secuencia
                current_sequence = torch.roll(current_sequence, -1, dims=1)

        # Crear DataFrame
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
                label='Predicción PyTorch', linewidth=2, marker='s', markersize=4, color='red')
        plt.axvline(x=last_date, color='gray', linestyle='--', linewidth=2, alpha=0.7,
                   label='Inicio predicción')
        plt.title(f'Forecast de Consumo - Próximos {n_days} días (PyTorch)',
                 fontsize=14, fontweight='bold')
        plt.xlabel('Fecha', fontsize=12)
        plt.ylabel('Consumo (GWh)', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('future_forecast_pytorch.png', dpi=300, bbox_inches='tight')
        print("\nGráfico guardado: future_forecast_pytorch.png")
        plt.show()

        return forecast_df


def main():
    """
    Función principal
    """
    print("="*70)
    print("MODELO HÍBRIDO CNN-LSTM PARA FORECASTING - PyTorch")
    print("="*70)
    #Leer los parámetros desde el archivo JSON
    with open('../params.json', 'r') as f:
        params = json.load(f)
    
    # Parámetros
    SEQUENCE_LENGTH = params.get("SEQUENCE_LENGTH", 30)
    FORECAST_HORIZON = params.get("FORECAST_HORIZON", 1)
    TEST_SIZE = params.get("TEST_SIZE", 0.15)
    VAL_SIZE = params.get("VALIDATION_SIZE", 0.15)
    EPOCHS = 100
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001

    # 1. Inicializar
    forecaster = EnergyForecastCNNLSTMPyTorch(
        sequence_length=SEQUENCE_LENGTH,
        forecast_horizon=FORECAST_HORIZON
    )

    # 2. Cargar datos
    df = forecaster.load_and_preprocess_data('data.csv')

    # 3. Crear secuencias
    X, y = forecaster.create_sequences(df)

    # 4. Dividir datos
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, shuffle=False
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE/(1-TEST_SIZE), shuffle=False
    )

    print(f"\nDivisión de datos:")
    print(f"  Train:      {len(X_train)} muestras")
    print(f"  Validation: {len(X_val)} muestras")
    print(f"  Test:       {len(X_test)} muestras")

    # 5. Crear DataLoaders
    train_dataset = EnergyDataset(X_train, y_train)
    val_dataset = EnergyDataset(X_val, y_val)
    test_dataset = EnergyDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 6. Construir modelo
    input_shape = (X_train.shape[1], X_train.shape[2])
    forecaster.build_model(input_shape)

    # 7. Entrenar
    forecaster.train(train_loader, val_loader, epochs=EPOCHS, lr=LEARNING_RATE)

    # 8. Evaluar
    results = forecaster.evaluate(test_loader)

    # 9. Visualizaciones
    forecaster.plot_training_history()
    forecaster.plot_predictions(results, n_samples=200)

    # 10. Predicciones futuras
    future_forecast = forecaster.predict_future(n_days=30)

    # Guardar
    future_forecast.to_csv('future_predictions_pytorch.csv', index=False)
    print("\nPredicciones guardadas en: future_predictions_pytorch.csv")

    print("\n" + "="*70)
    print("PROCESO COMPLETADO EXITOSAMENTE")
    print("="*70)
    print("\nArchivos generados:")
    print("  - best_cnn_lstm_pytorch.pth (modelo entrenado)")
    print("  - training_history_pytorch.png (historial de entrenamiento)")
    print("  - predictions_pytorch.png (visualización de predicciones)")
    print("  - future_forecast_pytorch.png (forecast futuro)")
    print("  - future_predictions_pytorch.csv (predicciones en CSV)")


if __name__ == "__main__":
    main()
