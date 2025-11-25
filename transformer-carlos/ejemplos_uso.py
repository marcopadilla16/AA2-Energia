#!/usr/bin/env python3
"""
Ejemplos de Uso Avanzado del Modelo Transformer

Este archivo muestra varios ejemplos de cómo usar el modelo
para diferentes tipos de predicciones y análisis.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt


# ============================================================================
# EJEMPLO 1: Cargar el Modelo Entrenado
# ============================================================================

def ejemplo_1_cargar_modelo():
    """Carga el modelo entrenado desde los pesos guardados"""
    print("\n" + "="*60)
    print("EJEMPLO 1: Cargar Modelo Entrenado")
    print("="*60)

    # Definir arquitectura (debe coincidir con la usada para entrenar)
    class TemperatureTransformer(nn.Module):
        def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=3,
                     dim_feedforward=256, dropout=0.1, seq_len=48, pred_len=24):
            super(TemperatureTransformer, self).__init__()
            # ... arquitectura ...
            pass

    # Crear instancia
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TemperatureTransformer()

    # Cargar pesos
    try:
        model.load_state_dict(torch.load('best_transformer_model.pth',
                                         map_location=device))
        model.to(device)
        model.eval()
        print(f"✅ Modelo cargado exitosamente en {device}")
        print(f"✅ Número de parámetros: {sum(p.numel() for p in model.parameters()):,}")
    except FileNotFoundError:
        print("❌ Archivo de modelo no encontrado")

    return model, device


# ============================================================================
# EJEMPLO 2: Predicción en Batch
# ============================================================================

def ejemplo_2_prediccion_batch(model, device):
    """Realiza predicciones en lotes"""
    print("\n" + "="*60)
    print("EJEMPLO 2: Predicción en Batch")
    print("="*60)

    # Crear datos de ejemplo
    batch_size = 32
    seq_len = 48
    example_input = torch.randn(batch_size, seq_len, 1).to(device)

    print(f"Input shape: {example_input.shape}")

    # Realizar predicción
    with torch.no_grad():
        predictions = model(example_input)

    print(f"Output shape: {predictions.shape}")
    print(f"Primeras 5 predicciones del primer ejemplo:")
    print(predictions[0, :5].cpu().numpy())


# ============================================================================
# EJEMPLO 3: Predicción Iterativa (Multi-step)
# ============================================================================

def ejemplo_3_prediccion_iterativa(model, initial_sequence, scaler,
                                   steps=72, device='cpu'):
    """Predicción iterativa para múltiples pasos adelante"""
    print("\n" + "="*60)
    print("EJEMPLO 3: Predicción Iterativa (Multi-step)")
    print("="*60)

    predictions = []
    current_seq = initial_sequence.copy()

    seq_len = 48
    pred_len = 24

    model.eval()
    with torch.no_grad():
        for step in range(0, steps, pred_len):
            # Convertir a tensor
            input_tensor = torch.FloatTensor(current_seq).unsqueeze(0).to(device)

            # Predicción
            output = model(input_tensor).cpu().numpy()[0]
            predictions.extend(output)

            # Actualizar secuencia: quitar primeros pred_len valores y añadir predicción
            current_seq = np.vstack([
                current_seq[pred_len:],
                output.reshape(-1, 1)
            ])

    # Tomar solo los pasos requeridos
    predictions = np.array(predictions[:steps]).reshape(-1, 1)

    # Desnormalizar
    predictions = scaler.inverse_transform(predictions)

    print(f"Predicciones generadas: {len(predictions)} pasos")
    print(f"Primeras 5 predicciones:")
    print(predictions[:5].flatten())

    return predictions


# ============================================================================
# EJEMPLO 4: Análisis de Atención
# ============================================================================

def ejemplo_4_analisis_atencion():
    """Analiza los pesos de atención del modelo"""
    print("\n" + "="*60)
    print("EJEMPLO 4: Análisis de Atención")
    print("="*60)

    print("""
    Para analizar la atención del transformer:

    1. Modificar el modelo para guardar pesos de atención
    2. Usar hooks de PyTorch:

    ```python
    attention_weights = {}

    def get_attention(module, input, output):
        attention_weights['attn'] = output.attention_weights

    # Registrar hook
    for layer in model.transformer_encoder.layers:
        layer.self_attn.register_forward_hook(get_attention)

    # Hacer predicción
    with torch.no_grad():
        output = model(input)

    # Visualizar atención
    plt.imshow(attention_weights['attn'][0, 0].cpu().numpy())
    plt.colorbar()
    plt.show()
    ```

    Esto muestra qué partes de la secuencia el modelo considera importantes.
    """)


# ============================================================================
# EJEMPLO 5: Comparación de Predicciones
# ============================================================================

def ejemplo_5_comparar_predicciones():
    """Compara predicciones del transformer con baseline"""
    print("\n" + "="*60)
    print("EJEMPLO 5: Comparación de Predicciones")
    print("="*60)

    # Datos de ejemplo
    np.random.seed(42)
    real_values = np.sin(np.linspace(0, 4*np.pi, 100))
    real_values = real_values.reshape(-1, 1)

    # Predicción transformer (simulada)
    transformer_pred = real_values + np.random.normal(0, 0.05, real_values.shape)

    # Baseline naive
    naive_pred = np.tile(real_values[-1], real_values.shape)

    # Métricas
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    mse_transformer = mean_squared_error(real_values, transformer_pred)
    mae_transformer = mean_absolute_error(real_values, transformer_pred)

    mse_naive = mean_squared_error(real_values, naive_pred)
    mae_naive = mean_absolute_error(real_values, naive_pred)

    print(f"\nTransformer vs Baseline:")
    print(f"  Métrica           | Transformer | Naive    | Mejora")
    print(f"  {'─'*40}")
    print(f"  MSE               | {mse_transformer:.6f}    | {mse_naive:.6f}    | {(1-mse_transformer/mse_naive)*100:.1f}%")
    print(f"  MAE               | {mae_transformer:.6f}    | {mae_naive:.6f}    | {(1-mae_transformer/mae_naive)*100:.1f}%")


# ============================================================================
# EJEMPLO 6: Predicción con Datos Nuevos
# ============================================================================

def ejemplo_6_prediccion_datos_nuevos():
    """Predicción con nuevos datos no vistos"""
    print("\n" + "="*60)
    print("EJEMPLO 6: Predicción con Datos Nuevos")
    print("="*60)

    print("""
    Pasos para usar el modelo con datos nuevos:

    1. Cargar los nuevos datos:
    ```python
    new_data = pd.read_csv('nuevos_datos.csv')
    temp_values = new_data['temperatura'].values.reshape(-1, 1)
    ```

    2. Normalizar con el mismo scaler entrenado:
    ```python
    # IMPORTANTE: Usar el mismo scaler de entrenamiento
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(datos_entrenamiento)  # Fit en datos de entrenamiento

    temp_scaled = scaler.transform(temp_values)  # Transform nuevos datos
    ```

    3. Crear secuencias:
    ```python
    from create_sequences import create_sequences
    X_new, _ = create_sequences(temp_scaled, seq_len=48, pred_len=24)
    ```

    4. Hacer predicciones:
    ```python
    model.eval()
    with torch.no_grad():
        predictions = model(torch.FloatTensor(X_new).to(device))

    # Desnormalizar
    predictions = scaler.inverse_transform(predictions.cpu().numpy())
    ```

    5. Guardar resultados:
    ```python
    results_df = pd.DataFrame({
        'paso': range(len(predictions)),
        'temperatura_predicha': predictions.flatten()
    })
    results_df.to_csv('predicciones.csv', index=False)
    ```
    """)


# ============================================================================
# EJEMPLO 7: Ajuste Fino (Fine-tuning)
# ============================================================================

def ejemplo_7_fine_tuning():
    """Ejemplos de ajuste fino del modelo"""
    print("\n" + "="*60)
    print("EJEMPLO 7: Ajuste Fino (Fine-tuning)")
    print("="*60)

    print("""
    Estrategias de fine-tuning:

    1. Fine-tuning completo:
    ```python
    model.load_state_dict(torch.load('best_transformer_model.pth'))

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.MSELoss()

    for epoch in range(10):  # Pocas épocas
        for batch in new_data_loader:
            output = model(batch)
            loss = criterion(output, targets)
            loss.backward()
            optimizer.step()
    ```

    2. Congelar capas del encoder:
    ```python
    # Congelar transformer encoder
    for param in model.transformer_encoder.parameters():
        param.requires_grad = False

    # Solo entrenar decoder
    optimizer = torch.optim.Adam(model.decoder.parameters(), lr=0.001)
    ```

    3. Feature extraction:
    ```python
    # Usar encoder como feature extractor
    x = model.input_embedding(x)
    x = model.positional_encoding(x)
    features = model.transformer_encoder(x)
    # Usar 'features' en otro modelo
    ```
    """)


# ============================================================================
# EJEMPLO 8: Ensemble de Modelos
# ============================================================================

def ejemplo_8_ensemble():
    """Crear ensemble de predicciones"""
    print("\n" + "="*60)
    print("EJEMPLO 8: Ensemble de Modelos")
    print("="*60)

    # Predicciones ejemplo
    np.random.seed(42)
    model1_pred = np.random.randn(100, 24) + 1
    model2_pred = np.random.randn(100, 24) + 0.9
    baseline_pred = np.random.randn(100, 24) + 0.8

    # Promedio simple
    ensemble_simple = (model1_pred + model2_pred + baseline_pred) / 3

    # Promedio ponderado
    weights = np.array([0.5, 0.3, 0.2])
    ensemble_weighted = (model1_pred * weights[0] +
                        model2_pred * weights[1] +
                        baseline_pred * weights[2])

    # Mediana
    predictions_stack = np.stack([model1_pred, model2_pred, baseline_pred])
    ensemble_median = np.median(predictions_stack, axis=0)

    print("✅ Ensemble creado con 3 estrategias:")
    print("  1. Promedio simple")
    print("  2. Promedio ponderado (0.5, 0.3, 0.2)")
    print("  3. Mediana")
    print(f"\nShape del ensemble: {ensemble_simple.shape}")


# ============================================================================
# EJEMPLO 9: Diagnóstico del Modelo
# ============================================================================

def ejemplo_9_diagnostico():
    """Herramientas de diagnóstico"""
    print("\n" + "="*60)
    print("EJEMPLO 9: Diagnóstico del Modelo")
    print("="*60)

    print("""
    Herramientas de diagnóstico:

    1. Calcular gradientes:
    ```python
    output = model(input)
    loss = criterion(output, target)
    loss.backward()

    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            print(f"{name}: {grad_norm:.6f}")
    ```

    2. Monitorear overfitting:
    ```python
    if val_loss > best_val_loss:
        consecutive_bad += 1
    else:
        consecutive_bad = 0

    if consecutive_bad > patience:
        print("Early stopping!")
        break
    ```

    3. Análisis de residuos:
    ```python
    residuals = y_true - y_pred

    print(f"Media: {residuals.mean():.6f}")
    print(f"Desv. Std: {residuals.std():.6f}")
    print(f"Skewness: {residuals.skew():.6f}")
    print(f"Kurtosis: {residuals.kurtosis():.6f}")
    ```
    """)


# ============================================================================
# EJEMPLO 10: Guardar y Cargar Chekpoints
# ============================================================================

def ejemplo_10_checkpoints():
    """Gestionar checkpoints del modelo"""
    print("\n" + "="*60)
    print("EJEMPLO 10: Guardar y Cargar Checkpoints")
    print("="*60)

    print("""
    Guardar checkpoint completo:
    ```python
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'val_loss': val_loss,
        'train_losses': train_losses,
        'val_losses': val_losses
    }
    torch.save(checkpoint, f'checkpoint_epoch_{epoch}.pth')
    ```

    Cargar checkpoint:
    ```python
    checkpoint = torch.load('checkpoint_epoch_50.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']

    print(f"Reanudando desde epoch {epoch}")
    ```

    Comparar checkpoints:
    ```python
    # Encontrar el mejor checkpoint
    best_checkpoint = min(
        glob.glob('checkpoint_*.pth'),
        key=lambda x: torch.load(x)['val_loss']
    )

    model.load_state_dict(torch.load(best_checkpoint)['model_state_dict'])
    ```
    """)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║   EJEMPLOS DE USO AVANZADO - TRANSFORMER PARA TEMPERATURA ║
    ╚════════════════════════════════════════════════════════════╝
    """)

    # Ejecutar ejemplos
    try:
        # ejemplo_1_cargar_modelo()
        print("\n💡 Ejemplo 1 requiere el archivo del modelo")
    except Exception as e:
        print(f"Nota: {e}")

    # ejemplo_2_prediccion_batch()
    print("\n💡 Ejemplo 2 requiere modelo cargado")

    ejemplo_3_prediccion_iterativa
    print("\n📌 Ejemplo 3: Ver implementación")

    ejemplo_4_analisis_atencion()

    ejemplo_5_comparar_predicciones()

    ejemplo_6_prediccion_datos_nuevos()

    ejemplo_7_fine_tuning()

    ejemplo_8_ensemble()

    ejemplo_9_diagnostico()

    ejemplo_10_checkpoints()

    print("\n" + "="*60)
    print("✅ Ejemplos completados")
    print("="*60)
    print("\n💡 Para ver código ejecutable, abre este archivo en tu editor")
