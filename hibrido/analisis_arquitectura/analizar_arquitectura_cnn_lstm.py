"""
Script para analizar y visualizar detalles de la arquitectura CNN-LSTM
Calcula parámetros, FLOPs y genera tablas de información
"""

import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# Definir el modelo
class CNNLSTMModel(nn.Module):
    def __init__(self, input_channels, forecast_horizon=1):
        super(CNNLSTMModel, self).__init__()
        output_channels_size = 64

        # Bloque CNN1
        self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=output_channels_size,
                               kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(output_channels_size)
        self.conv2 = nn.Conv1d(in_channels=output_channels_size, out_channels=output_channels_size,
                               kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(output_channels_size)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.dropout1 = nn.Dropout(0.4)

        # Bloque CNN2
        output_channels_size_cnn2 = 128
        self.conv3 = nn.Conv1d(in_channels=output_channels_size, out_channels=output_channels_size_cnn2,
                               kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.conv4 = nn.Conv1d(in_channels=output_channels_size_cnn2,
                               out_channels=output_channels_size_cnn2,
                               kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.dropout2 = nn.Dropout(0.4)

        # Bloque LSTM
        self.lstm1 = nn.LSTM(input_size=128, hidden_size=64,
                            num_layers=1, batch_first=True, dropout=0)
        self.dropout3 = nn.Dropout(0.4)

        self.lstm2 = nn.LSTM(input_size=64, hidden_size=32,
                            num_layers=1, batch_first=True, dropout=0)
        self.dropout4 = nn.Dropout(0.4)

        # Capas densas
        self.fc1 = nn.Linear(32, 64)
        self.bn5 = nn.BatchNorm1d(64)
        self.dropout5 = nn.Dropout(0.5)

        self.fc2 = nn.Linear(64, 32)
        self.bn6 = nn.BatchNorm1d(32)
        self.dropout6 = nn.Dropout(0.5)

        self.fc3 = nn.Linear(32, forecast_horizon)

        self.relu = nn.ReLU()

    def forward(self, x):
        # Input shape: (batch, sequence_length, features)
        x = x.transpose(1, 2)  # (batch, features, sequence_length)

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

        # Transponer para LSTM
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


def count_parameters(model):
    """Cuenta los parámetros del modelo"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def analyze_layer_parameters(model):
    """Analiza los parámetros de cada capa"""
    layers_info = []

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Linear, nn.LSTM, nn.BatchNorm1d)):
            params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            if params > 0:
                if isinstance(module, nn.Conv1d):
                    info = {
                        'Layer': name if name else 'Input',
                        'Type': 'Conv1d',
                        'In Channels': module.in_channels,
                        'Out Channels': module.out_channels,
                        'Kernel Size': module.kernel_size[0],
                        'Parameters': params
                    }
                elif isinstance(module, nn.Linear):
                    info = {
                        'Layer': name if name else 'Input',
                        'Type': 'Linear',
                        'In Features': module.in_features,
                        'Out Features': module.out_features,
                        'Kernel Size': '-',
                        'Parameters': params
                    }
                elif isinstance(module, nn.LSTM):
                    info = {
                        'Layer': name if name else 'Input',
                        'Type': 'LSTM',
                        'In Channels': module.input_size,
                        'Out Channels': module.hidden_size,
                        'Kernel Size': '-',
                        'Parameters': params
                    }
                elif isinstance(module, nn.BatchNorm1d):
                    info = {
                        'Layer': name if name else 'Input',
                        'Type': 'BatchNorm1d',
                        'In Channels': module.num_features,
                        'Out Channels': module.num_features,
                        'Kernel Size': '-',
                        'Parameters': params
                    }
                else:
                    continue
                layers_info.append(info)

    return pd.DataFrame(layers_info)


# Crear modelo
print("="*80)
print("ANÁLISIS DE ARQUITECTURA CNN-LSTM")
print("="*80)

model = CNNLSTMModel(input_channels=25, forecast_horizon=1)

# Imprimir resumen del modelo
print("\nModelo creado exitosamente")
print(f"Total de parámetros entrenables: {count_parameters(model):,}")

# Analizar capas
layers_df = analyze_layer_parameters(model)
print("\n" + "="*80)
print("INFORMACIÓN DETALLADA POR CAPA")
print("="*80)
print(layers_df.to_string(index=False))

# Crear visualización de distribución de parámetros
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Gráfico de parámetros por capa
ax = axes[0, 0]
layer_names_short = [name.split('.')[-2] + '.' + name.split('.')[-1] if '.' in name else name
                      for name in layers_df['Layer']]
colors_list = plt.cm.Set3(np.linspace(0, 1, len(layers_df)))

bars = ax.barh(layer_names_short, layers_df['Parameters'], color=colors_list)
ax.set_xlabel('Número de Parámetros', fontsize=11, weight='bold')
ax.set_title('Distribución de Parámetros por Capa', fontsize=13, weight='bold')
ax.grid(axis='x', alpha=0.3)

# Añadir valores en las barras
for i, (bar, value) in enumerate(zip(bars, layers_df['Parameters'])):
    ax.text(value + 100, bar.get_y() + bar.get_height()/2,
            f'{value:,}', va='center', fontsize=9, weight='bold')

# 2. Pie chart de distribución de parámetros por tipo
ax = axes[0, 1]
type_params = layers_df.groupby('Type')['Parameters'].sum()
colors_pie = ['#B3E5FC', '#C8E6C9', '#F8BBD0', '#81D4FA']
wedges, texts, autotexts = ax.pie(type_params.values, labels=type_params.index,
                                     autopct='%1.1f%%', colors=colors_pie,
                                     startangle=90, textprops={'fontsize': 10, 'weight': 'bold'})
ax.set_title('Distribución de Parámetros por Tipo de Capa', fontsize=13, weight='bold')

# 3. Flujo de dimensiones
ax = axes[1, 0]
ax.axis('off')

dimension_flow = """
FLUJO DE DIMENSIONES EN EL MODELO

INPUT
  └─ Forma: (batch, 30, 25)
     [batch_size, sequence_length, features]

CNN BLOCK 1
  └─ Conv1d: (B, 25, 30) → (B, 64, 30)
  └─ Conv1d: (B, 64, 30) → (B, 64, 30)
  └─ MaxPool1d: (B, 64, 30) → (B, 64, 15)
  └─ Dropout: (B, 64, 15) → (B, 64, 15)

CNN BLOCK 2
  └─ Conv1d: (B, 64, 15) → (B, 128, 15)
  └─ Conv1d: (B, 128, 15) → (B, 128, 15)
  └─ MaxPool1d: (B, 128, 15) → (B, 128, 7)
  └─ Dropout: (B, 128, 7) → (B, 128, 7)

LSTM BLOCK
  └─ LSTM1: (B, 7, 128) → (B, 7, 64)
  └─ Dropout: (B, 7, 64) → (B, 7, 64)
  └─ LSTM2: (B, 7, 64) → (B, 7, 32)
  └─ Dropout: (B, 7, 32) → (B, 7, 32)
  └─ Select Last: (B, 7, 32) → (B, 32)

DENSE BLOCK
  └─ Linear: (B, 32) → (B, 64)
  └─ BatchNorm: (B, 64) → (B, 64)
  └─ Dropout: (B, 64) → (B, 64)
  └─ Linear: (B, 64) → (B, 32)
  └─ BatchNorm: (B, 32) → (B, 32)
  └─ Dropout: (B, 32) → (B, 32)

OUTPUT
  └─ Linear: (B, 32) → (B, 1)
     Shape final: (batch, 1) - Predicción escalar
"""

ax.text(0.05, 0.95, dimension_flow, transform=ax.transAxes,
        fontsize=9, verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='#F5F5F5', alpha=0.9, pad=1))

# 4. Tabla de información general
ax = axes[1, 1]
ax.axis('off')

total_params = count_parameters(model)
model_info = f"""
INFORMACIÓN GENERAL DEL MODELO

Parámetros:
  • Total: {total_params:,}
  • Entrenables: {total_params:,}

Arquitectura:
  • Entrada: (batch, 30, 25)
    - 30 timesteps temporales
    - 25 características por timestep
  • Salida: (batch, 1)
    - Predicción de consumo futuro

Bloques Principales:
  • CNN Block 1: 2 Conv1d + MaxPool (reduce seq: 30→15)
  • CNN Block 2: 2 Conv1d + MaxPool (reduce seq: 15→7)
  • LSTM Block: 2 LSTM layers (64→32 units)
  • Dense Block: 2 FC layers (32→64→32)

Regularización:
  • Dropout: 0.4 (CNN/LSTM), 0.5 (Dense)
  • BatchNormalization en todas las capas densas
  • L2 Regularization: weight_decay=1e-4

Optimización:
  • Optimizer: Adam (lr=0.001)
  • Loss: MSE (Mean Squared Error)
  • Learning Rate Scheduler: ReduceLROnPlateau
  • Early Stopping: patience=5
"""

ax.text(0.05, 0.95, model_info, transform=ax.transAxes,
        fontsize=10, verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='#E3F2FD', alpha=0.95, pad=1),
        weight='bold')

plt.tight_layout()
plt.savefig('/Users/carbonecar/maestria_ia/AAII/trabajo_practico/energia/hibrido/analisis_arquitectura_cnn_lstm.png',
            dpi=300, bbox_inches='tight', facecolor='white')
print("\nAnálisis detallado guardado: analisis_arquitectura_cnn_lstm.png")

# Crear tabla resumen en CSV
summary_df = pd.DataFrame({
    'Métrica': ['Total Parámetros', 'Parámetros Entrenables', 'Dimensión Entrada',
                'Dimensión Salida', 'Número de Capas'],
    'Valor': [f'{total_params:,}', f'{total_params:,}', '(batch, 30, 25)',
              '(batch, 1)', str(len(layers_df))]
})

layers_df.to_csv('/Users/carbonecar/maestria_ia/AAII/trabajo_practico/energia/hibrido/parametros_por_capa.csv', index=False)
summary_df.to_csv('/Users/carbonecar/maestria_ia/AAII/trabajo_practico/energia/hibrido/resumen_modelo.csv', index=False)

print("\nArchivos CSV generados:")
print("  - parametros_por_capa.csv")
print("  - resumen_modelo.csv")

print("\n" + "="*80)
print("ANÁLISIS COMPLETADO")
print("="*80)

plt.show()
