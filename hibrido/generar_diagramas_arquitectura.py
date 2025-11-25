#!/usr/bin/env python3
"""
Script Maestro: Genera todos los diagramas y análisis de la arquitectura CNN-LSTM
Ejecuta:
  1. Diagrama visual detallado con matplotlib
  2. Diagrama de flujo con Graphviz
  3. Análisis detallado de parámetros
  4. Genera CSVs con información de capas
"""

import subprocess
import sys
import os
from pathlib import Path

def run_script(script_name, description):
    """Ejecuta un script Python y muestra el estado"""
    print(f"\n{'='*80}")
    print(f"EJECUTANDO: {description}")
    print(f"Script: {script_name}")
    print(f"{'='*80}")

    script_path = Path(__file__).parent / script_name

    try:
        result = subprocess.run([sys.executable, str(script_path)], check=True)
        print(f"\nSUCESO: {description} completado")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: {description} falló con código {e.returncode}")
        return False
    except Exception as e:
        print(f"\nERROR: {description} falló: {e}")
        return False


def main():
    print("\n" + "="*80)
    print("GENERADOR DE DIAGRAMAS - ARQUITECTURA CNN-LSTM")
    print("="*80)
    print("\nEste script genera visualizaciones y análisis de la arquitectura del modelo")
    print("CNN-LSTM para forecasting de consumo de energía.\n")

    scripts = [
        ("visualizar_arquitectura_cnn_lstm.py",
         "Diagrama Visual Detallado (Matplotlib)"),
        ("analizar_arquitectura_cnn_lstm.py",
         "Análisis Detallado de Parámetros"),
        ("visualizar_arquitectura_graphviz.py",
         "Diagrama de Flujo (Graphviz)")
    ]

    results = []
    for script, description in scripts:
        success = run_script(script, description)
        results.append((description, success))

    # Resumen final
    print(f"\n\n{'='*80}")
    print("RESUMEN DE EJECUCIÓN")
    print(f"{'='*80}\n")

    for description, success in results:
        status = "✓ COMPLETADO" if success else "✗ FALLÓ"
        print(f"{status}: {description}")

    # Listar archivos generados
    print(f"\n{'='*80}")
    print("ARCHIVOS GENERADOS")
    print(f"{'='*80}\n")

    output_dir = Path(__file__).parent
    generated_files = {
        'Diagramas PNG': [
            'arquitectura_cnn_lstm.png - Diagrama completo con matplotlib',
            'analisis_arquitectura_cnn_lstm.png - Análisis de parámetros',
            'arquitectura_cnn_lstm_graphviz.png - Flujo de datos Graphviz'
        ],
        'Archivos CSV': [
            'parametros_por_capa.csv - Detalles de cada capa',
            'resumen_modelo.csv - Resumen del modelo'
        ],
        'Código DOT': [
            'arquitectura_cnn_lstm.dot - Código Graphviz (editable)'
        ]
    }

    for category, files in generated_files.items():
        print(f"\n{category}:")
        for file in files:
            print(f"  • {file}")

    print(f"\n{'='*80}")
    print("INSTRUCCIONES")
    print(f"{'='*80}\n")

    print("""
1. VER LOS DIAGRAMAS:
   - arquitectura_cnn_lstm.png: Diagrama detallado con todas las capas y dimensiones
   - analisis_arquitectura_cnn_lstm.png: Gráficos de parámetros y distribución
   - arquitectura_cnn_lstm_graphviz.png: Flujo de datos compacto

2. INTERPRETAR LOS DIAGRAMAS:
   - Siga las flechas verdes para ver el flujo de datos
   - Los colores indican el tipo de capa (Conv, LSTM, Dense, etc.)
   - Las dimensiones (batch, channels, timesteps) están en cada caja

3. ENTENDER LA ARQUITECTURA:
   - Input: (batch, 30 timesteps, 25 features)
   - CNN Block 1: Extrae patrones locales (reduce secuencia 30→15)
   - CNN Block 2: Refina patrones (reduce secuencia 15→7)
   - LSTM Block: Captura dependencias temporales (7 timesteps → último)
   - Dense Block: Proyecta a predicción final (32→64→32→1)
   - Output: (batch, 1) predicción de consumo

4. INFORMACIÓN DE PARÁMETROS:
   - Total: 158,593 parámetros entrenables
   - Distribuidos entre Conv, BatchNorm, LSTM, Linear
   - Ver CSV para detalles de cada capa

5. REGULARIZACIÓN:
   - Dropout 0.4 en CNN/LSTM, 0.5 en Dense
   - BatchNormalization en todas las operaciones lineales
   - L2 Regularization (weight_decay=1e-4)
   - Early stopping basado en validation loss
""")

    print(f"{'='*80}")
    print("GENERACIÓN COMPLETADA")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
