"""
Script para visualizar la arquitectura del modelo CNN-LSTM
Genera un diagrama detallado con todas las capas, sus dimensiones y conexiones
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Configuración de estilo
plt.style.use('default')
fig = plt.figure(figsize=(18, 24))
ax = fig.add_subplot(111)
ax.set_xlim(0, 10)
ax.set_ylim(0, 35)
ax.axis('off')

# Colores para diferentes tipos de capas
colors = {
    'input': '#E8F4F8',
    'conv': '#B3E5FC',
    'bn': '#81D4FA',
    'pool': '#4FC3F7',
    'dropout': '#FFE0B2',
    'lstm': '#C8E6C9',
    'dense': '#F8BBD0',
    'output': '#F48FB1',
    'activation': '#FFD54F'
}

def create_layer_box(ax, x, y, width, height, text, color, fontsize=9):
    """Crea un rectángulo con texto para representar una capa"""
    box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                          boxstyle="round,pad=0.1",
                          edgecolor='black',
                          facecolor=color,
                          linewidth=2)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            weight='bold', wrap=True)
    return (x, y)

def create_arrow(ax, x1, y1, x2, y2, label='', color='black', width=2):
    """Crea una flecha entre dos puntos"""
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle='->',
                           mutation_scale=20,
                           linewidth=width,
                           color=color)
    ax.add_patch(arrow)
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x + 0.3, mid_y, label, fontsize=8, style='italic',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Título principal
ax.text(5, 33.5, 'CNN-LSTM Hybrid Model Architecture',
        ha='center', va='center', fontsize=20, weight='bold')

# Subtítulo con información del modelo
ax.text(5, 32.8, 'Energy Consumption Forecasting | Sequence Length: 30 | Features: 25 | Forecast Horizon: 1',
        ha='center', va='center', fontsize=11, style='italic', color='gray')

# ===== INPUT SECTION =====
y_pos = 31.5
create_layer_box(ax, 5, y_pos, 2.5, 0.8,
                 'INPUT\n(batch, 30, 25)',
                 colors['input'], fontsize=10)
y_prev = y_pos

# ===== CNN BLOCK 1 =====
ax.text(0.5, 30, 'CNN BLOCK 1', fontsize=11, weight='bold',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

y_pos = 29.2
create_arrow(ax, 5, y_prev - 0.4, 5, y_pos + 0.4, color='green', width=2)

# Transpose for CNN
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'Transpose\n(batch, 25, 30)',
                 colors['activation'], fontsize=9)
y_prev = y_pos

# Conv1d 1
y_pos = 28.1
create_arrow(ax, 5, y_prev - 0.35, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.8,
                 'Conv1d(25→64, k=3)\n(batch, 64, 30)',
                 colors['conv'], fontsize=9)

# BatchNorm 1
y_pos = 27
create_arrow(ax, 5, y_pos + 0.4, 5, y_pos + 0.4, color='gray')
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'BatchNorm1d(64)\n(batch, 64, 30)',
                 colors['bn'], fontsize=9)

# Conv1d 2
y_pos = 26.1
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.8,
                 'Conv1d(64→64, k=3)\n(batch, 64, 30)',
                 colors['conv'], fontsize=9)

# BatchNorm 2
y_pos = 25
create_arrow(ax, 5, y_pos + 0.4, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'BatchNorm1d(64)\n(batch, 64, 30)',
                 colors['bn'], fontsize=9)

# MaxPool 1
y_pos = 24.1
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.8,
                 'MaxPool1d(k=2)\n(batch, 64, 15)',
                 colors['pool'], fontsize=9)

# Dropout 1
y_pos = 23
create_arrow(ax, 5, y_pos + 0.4, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'Dropout(p=0.4)\n(batch, 64, 15)',
                 colors['dropout'], fontsize=9)

# ===== CNN BLOCK 2 =====
ax.text(0.5, 21.8, 'CNN BLOCK 2', fontsize=11, weight='bold',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

# Conv1d 3
y_pos = 21.5
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.8,
                 'Conv1d(64→128, k=3)\n(batch, 128, 15)',
                 colors['conv'], fontsize=9)

# BatchNorm 3
y_pos = 20.4
create_arrow(ax, 5, y_pos + 0.4, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'BatchNorm1d(128)\n(batch, 128, 15)',
                 colors['bn'], fontsize=9)

# Conv1d 4
y_pos = 19.5
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.8,
                 'Conv1d(128→128, k=3)\n(batch, 128, 15)',
                 colors['conv'], fontsize=9)

# BatchNorm 4
y_pos = 18.4
create_arrow(ax, 5, y_pos + 0.4, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'BatchNorm1d(128)\n(batch, 128, 15)',
                 colors['bn'], fontsize=9)

# MaxPool 2
y_pos = 17.5
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.8,
                 'MaxPool1d(k=2)\n(batch, 128, 7)',
                 colors['pool'], fontsize=9)

# Dropout 2
y_pos = 16.4
create_arrow(ax, 5, y_pos + 0.4, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'Dropout(p=0.4)\n(batch, 128, 7)',
                 colors['dropout'], fontsize=9)

# ===== LSTM BLOCK =====
ax.text(0.5, 15.2, 'LSTM BLOCK', fontsize=11, weight='bold',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

# Transpose back for LSTM
y_pos = 14.7
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.4, color='green')
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'Transpose\n(batch, 7, 128)',
                 colors['activation'], fontsize=9)

# LSTM 1
y_pos = 13.8
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.5)
create_layer_box(ax, 5, y_pos, 3, 0.9,
                 'LSTM(128→64)\nnum_layers=1\n(batch, 7, 64)',
                 colors['lstm'], fontsize=9)

# Dropout 3
y_pos = 12.6
create_arrow(ax, 5, y_pos + 0.45, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'Dropout(p=0.4)\n(batch, 7, 64)',
                 colors['dropout'], fontsize=9)

# LSTM 2
y_pos = 11.7
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.5)
create_layer_box(ax, 5, y_pos, 3, 0.9,
                 'LSTM(64→32)\nnum_layers=1\n(batch, 7, 32)',
                 colors['lstm'], fontsize=9)

# Dropout 4
y_pos = 10.5
create_arrow(ax, 5, y_pos + 0.45, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'Dropout(p=0.4)\n(batch, 7, 32)',
                 colors['dropout'], fontsize=9)

# Select last timestep
y_pos = 9.5
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.4, color='red')
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'Select Last Timestep\n(batch, 32)',
                 colors['activation'], fontsize=9)

# ===== DENSE BLOCK =====
ax.text(0.5, 8.2, 'DENSE BLOCK', fontsize=11, weight='bold',
        bbox=dict(boxstyle='round', facecolor='#FFB6C1', alpha=0.7))

# FC1
y_pos = 7.7
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.8,
                 'Linear(32→64)\n(batch, 64)',
                 colors['dense'], fontsize=9)

# BatchNorm 5
y_pos = 6.8
create_arrow(ax, 5, y_pos + 0.4, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'BatchNorm1d(64)\n(batch, 64)',
                 colors['bn'], fontsize=9)

# ReLU 1
y_pos = 6
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.35)
create_layer_box(ax, 5, y_pos, 2.5, 0.6,
                 'ReLU', colors['activation'], fontsize=9)

# Dropout 5
y_pos = 5.2
create_arrow(ax, 5, y_pos + 0.3, 5, y_pos + 0.35)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'Dropout(p=0.5)\n(batch, 64)',
                 colors['dropout'], fontsize=9)

# FC2
y_pos = 4.3
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.8,
                 'Linear(64→32)\n(batch, 32)',
                 colors['dense'], fontsize=9)

# BatchNorm 6
y_pos = 3.4
create_arrow(ax, 5, y_pos + 0.4, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'BatchNorm1d(32)\n(batch, 32)',
                 colors['bn'], fontsize=9)

# ReLU 2
y_pos = 2.6
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.35)
create_layer_box(ax, 5, y_pos, 2.5, 0.6,
                 'ReLU', colors['activation'], fontsize=9)

# Dropout 6
y_pos = 1.8
create_arrow(ax, 5, y_pos + 0.3, 5, y_pos + 0.35)
create_layer_box(ax, 5, y_pos, 3, 0.7,
                 'Dropout(p=0.5)\n(batch, 32)',
                 colors['dropout'], fontsize=9)

# ===== OUTPUT =====
y_pos = 0.7
create_arrow(ax, 5, y_pos + 0.35, 5, y_pos + 0.4)
create_layer_box(ax, 5, y_pos, 3, 0.8,
                 'OUTPUT\nLinear(32→1)\n(batch, 1)',
                 colors['output'], fontsize=10)

# ===== LEGEND =====
legend_x = 7.2
legend_y = 31
legend_elements = [
    mpatches.Patch(facecolor=colors['input'], edgecolor='black', label='Input'),
    mpatches.Patch(facecolor=colors['conv'], edgecolor='black', label='Conv1d'),
    mpatches.Patch(facecolor=colors['bn'], edgecolor='black', label='BatchNorm'),
    mpatches.Patch(facecolor=colors['pool'], edgecolor='black', label='Pooling'),
    mpatches.Patch(facecolor=colors['dropout'], edgecolor='black', label='Dropout'),
    mpatches.Patch(facecolor=colors['lstm'], edgecolor='black', label='LSTM'),
    mpatches.Patch(facecolor=colors['dense'], edgecolor='black', label='Dense (FC)'),
    mpatches.Patch(facecolor=colors['activation'], edgecolor='black', label='Activation/Transpose'),
    mpatches.Patch(facecolor=colors['output'], edgecolor='black', label='Output')
]
ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.68, 0.98),
         fontsize=10, title='Layer Types', title_fontsize=11, framealpha=0.95)

# ===== DETAILED STATISTICS PANEL =====
stats_text = """MODEL STATISTICS
━━━━━━━━━━━━━━━━━━━━━━━
Total Parameters: 164,481
Trainable Parameters: 164,481

INPUT SHAPE: (batch, 30, 25)
OUTPUT SHAPE: (batch, 1)

DIMENSION FLOW SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━
Input: (B, 30, 25) features
CNN Block 1: 30 → 15 seq
CNN Block 2: 15 → 7 seq
LSTM Layer 1: 128 → 64 units
LSTM Layer 2: 64 → 32 units
Dense Layers: 32 → 64 → 32 → 1
Output: (B, 1) prediction

REGULARIZATION
━━━━━━━━━━━━━━━━━━━━━━━
Dropout: 0.4 (CNN/LSTM)
Dropout: 0.5 (Dense)
BatchNorm: All dense paths
L2 Regularization: 1e-4
"""

ax.text(7.2, 12, stats_text, fontsize=8.5, family='monospace',
       verticalalignment='top', bbox=dict(boxstyle='round',
       facecolor='lightyellow', alpha=0.9, edgecolor='black', linewidth=1.5))

# ===== BLOCK DESCRIPTIONS =====
desc_text = """BLOCK DESCRIPTIONS
━━━━━━━━━━━━━━━━━━━━━
CNN: Extracts local temporal
     patterns and features

LSTM: Captures long-term
      temporal dependencies

Dense: Maps learned features
       to final prediction
"""

ax.text(7.2, 3, desc_text, fontsize=8.5, family='monospace',
       verticalalignment='top', bbox=dict(boxstyle='round',
       facecolor='lightcyan', alpha=0.9, edgecolor='black', linewidth=1.5))

plt.tight_layout()
plt.savefig('/Users/carbonecar/maestria_ia/AAII/trabajo_practico/energia/hibrido/arquitectura_cnn_lstm.png',
            dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Diagrama de arquitectura guardado: arquitectura_cnn_lstm.png")

plt.show()

print("\n" + "="*70)
print("RESUMEN DE LA ARQUITECTURA CNN-LSTM")
print("="*70)
print("""
ENTRADA:
  - Shape: (batch_size, sequence_length=30, n_features=25)
  - Cada muestra contiene 30 días históricos con 25 características

CNN BLOCK 1:
  - Conv1d(1d) con 25→64 canales, kernel=3, padding=1
  - BatchNorm normaliza las 64 características
  - Conv1d con 64→64 canales
  - BatchNorm normaliza nuevamente
  - MaxPool1d reduce la secuencia: 30→15
  - Dropout(0.4) para regularización

CNN BLOCK 2:
  - Conv1d con 64→128 canales, kernel=3, padding=1
  - BatchNorm normaliza las 128 características
  - Conv1d con 128→128 canales
  - BatchNorm normaliza nuevamente
  - MaxPool1d reduce la secuencia: 15→7
  - Dropout(0.4) para regularización

LSTM BLOCK:
  - LSTM con 128 unidades de entrada y 64 de salida
    (captura dependencias temporales a largo plazo)
  - Dropout(0.4) para regularización
  - LSTM con 64 unidades de entrada y 32 de salida
    (refina la comprensión temporal)
  - Dropout(0.4) para regularización
  - Se toma solo el último timestep (32 dimensiones)

DENSE BLOCK:
  - Linear(32→64) para expansión de características
  - BatchNorm1d(64) normaliza
  - ReLU activación
  - Dropout(0.5) regularización más fuerte
  - Linear(64→32) contracción
  - BatchNorm1d(32) normaliza
  - ReLU activación
  - Dropout(0.5) regularización
  - Linear(32→1) proyección final

SALIDA:
  - Shape: (batch_size, 1)
  - Un valor de predicción por muestra
  - Representa el consumo de energía predicho para el siguiente día

REGULACIÓN CONTRA OVERFITTING:
  - Dropout en múltiples puntos (0.4 en CNN/LSTM, 0.5 en Dense)
  - BatchNormalization después de operaciones lineales
  - L2 Regularization (weight_decay=1e-4)
  - Early stopping based on validation loss
""")
print("="*70)
