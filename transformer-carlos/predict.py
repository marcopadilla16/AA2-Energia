#!/usr/bin/env python3
"""
Script de predicción para el modelo Transformer de Temperatura

Uso:
    python predict.py --data-path <ruta_datos> --steps 24 --visualize
"""

import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from pathlib import Path


class PositionalEncoding(nn.Module):
    """Codificación posicional para el transformer"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                            (-np.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TemperatureTransformer(nn.Module):
    """Modelo Transformer para predicción de temperatura"""
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=3,
                 dim_feedforward=256, dropout=0.1, seq_len=48, pred_len=24):
        super(TemperatureTransformer, self).__init__()

        self.input_embedding = nn.Linear(input_dim, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len=seq_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='relu'
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Decoder para predicción
        self.decoder = nn.Sequential(
            nn.Linear(d_model * seq_len, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, dim_feedforward // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, pred_len)
        )

    def forward(self, x):
        x = self.input_embedding(x)
        x = self.positional_encoding(x)
        x = self.transformer_encoder(x)
        x = x.reshape(x.size(0), -1)
        x = self.decoder(x)
        return x


def load_model(model_path, device):
    """Carga el modelo entrenado"""
    model = TemperatureTransformer()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def create_sequences(data, seq_len=48):
    """Crea secuencias para predicción"""
    sequences = []
    for i in range(len(data) - seq_len + 1):
        sequences.append(data[i:i + seq_len])
    return np.array(sequences)


def predict_sequence(model, sequence, scaler, device):
    """Realiza una predicción"""
    with torch.no_grad():
        input_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(device)
        output = model(input_tensor)
        prediction = output.cpu().numpy()[0]
        prediction = prediction.reshape(-1, 1)
        prediction = scaler.inverse_transform(prediction)
    return prediction


def main():
    parser = argparse.ArgumentParser(
        description='Predicción de temperatura con modelo Transformer'
    )
    parser.add_argument('--model-path', type=str,
                       default='best_transformer_model.pth',
                       help='Ruta al modelo entrenado')
    parser.add_argument('--data-path', type=str,
                       default='../data/test_data.csv',
                       help='Ruta al archivo de datos')
    parser.add_argument('--temp-column', type=str,
                       default=None,
                       help='Nombre de la columna de temperatura')
    parser.add_argument('--steps', type=int, default=24,
                       help='Número de pasos a predecir')
    parser.add_argument('--visualize', action='store_true',
                       help='Mostrar gráfico de predicción')
    parser.add_argument('--output', type=str, default='predictions.csv',
                       help='Archivo de salida con predicciones')

    args = parser.parse_args()

    # Configuración
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_dir = Path(__file__).parent

    print("🔧 Cargando modelo...")
    model = load_model(str(model_dir / args.model_path), device)
    print(f"✅ Modelo cargado en {device}")

    # Cargar datos
    print("\n📊 Cargando datos...")
    data = pd.read_csv(args.data_path)

    # Identificar columna de temperatura
    if args.temp_column is None:
        for col in data.columns:
            if 'temp' in col.lower() or 'temperature' in col.lower():
                args.temp_column = col
                break

    if args.temp_column is None:
        args.temp_column = data.select_dtypes(include=[np.number]).columns[0]

    print(f"✅ Usando columna: {args.temp_column}")

    # Preparar datos
    temp_data = data[args.temp_column].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    temp_scaled = scaler.fit_transform(temp_data)

    # Obtener última secuencia
    last_sequence = temp_scaled[-48:]

    print(f"\n🔮 Realizando predicción para {args.steps} pasos...")
    prediction = predict_sequence(model, last_sequence, scaler, device)
    prediction = prediction[:args.steps]

    # Mostrar resultados
    print("\n📈 Predicciones:")
    for i, value in enumerate(prediction.flatten(), 1):
        print(f"  Paso {i}: {value:.4f}")

    # Guardar predicciones
    pred_df = pd.DataFrame({
        'paso': range(1, len(prediction) + 1),
        'temperatura_predicha': prediction.flatten()
    })
    pred_df.to_csv(str(model_dir / args.output), index=False)
    print(f"\n💾 Predicciones guardadas en: {args.output}")

    # Visualizar
    if args.visualize:
        print("\n📊 Generando visualización...")
        fig, ax = plt.subplots(figsize=(12, 6))

        # Últimos valores reales
        recent_data = scaler.inverse_transform(temp_scaled[-48:])
        ax.plot(range(-48, 0), recent_data, 'o-', label='Datos históricos',
                linewidth=2, markersize=4)

        # Predicciones
        ax.plot(range(args.steps), prediction, 's-', label='Predicciones',
                linewidth=2, markersize=5, color='red')

        ax.axvline(x=-0.5, color='gray', linestyle='--', alpha=0.5)
        ax.set_xlabel('Paso de Tiempo')
        ax.set_ylabel(f'{args.temp_column}')
        ax.set_title('Predicción de Temperatura con Transformer')
        ax.legend()
        ax.grid(True, alpha=0.3)

        output_plot = str(model_dir / 'prediction_plot.png')
        plt.savefig(output_plot, dpi=100, bbox_inches='tight')
        print(f"💾 Gráfico guardado en: prediction_plot.png")
        plt.show()

    print("\n✅ ¡Predicción completada!")


if __name__ == '__main__':
    main()
