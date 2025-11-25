"""
Script de Evaluación Empírica del Efecto de Shuffle en Series de Tiempo
Implementa el protocolo completo de evaluación del overfitting por memorización temporal

Basado en:
- Bergmeir, Hyndman & Koo (2018)
- Hyndman & Athanasopoulos (2018)
- Brockwell & Davis (2016)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# SECCIÓN 1: ANÁLISIS DE AUTOCORRELACIÓN (ACF)
# ============================================================================

def calculate_acf(series, nlags=60):
    """
    Calcula la función de autocorrelación de una serie temporal

    Referencia teórica:
    - Brockwell & Davis (2016), Capítulo 2
    - Box & Jenkins (1970), Capítulo 2

    Args:
        series: array de la serie temporal
        nlags: número de lags a calcular

    Returns:
        array con valores de ACF
    """
    series = series - np.mean(series)
    c0 = np.sum(series ** 2) / len(series)
    acf_values = [1.0]  # ACF(0) = 1

    for lag in range(1, nlags):
        c_lag = np.sum(series[:-lag] * series[lag:]) / len(series)
        acf_values.append(c_lag / c0)

    return np.array(acf_values)


def plot_acf_analysis(series, title="ACF Analysis", figsize=(12, 5)):
    """
    Visualiza la ACF y detecta patrones temporales

    Interpretación según Box & Jenkins (2015):
    - ACF(1) > 0.9: Muy alta autocorrelación de corto plazo
    - ACF(7) > 0.7: Patrón semanal fuerte
    - ACF(365) > 0.5: Patrón anual detectado
    """
    acf_values = calculate_acf(series, nlags=60)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Plot 1: ACF
    axes[0].bar(range(len(acf_values)), acf_values, color='steelblue', alpha=0.7)
    axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[0].axhline(y=0.2, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Significance threshold')
    axes[0].set_xlabel('Lag (days)', fontsize=11)
    axes[0].set_ylabel('ACF', fontsize=11)
    axes[0].set_title(f'{title}\n(ACF vs Lag)', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Primeros 15 lags
    axes[1].plot(range(15), acf_values[:15], marker='o', linewidth=2, markersize=8)
    axes[1].fill_between(range(15), acf_values[:15], alpha=0.3)
    axes[1].set_xlabel('Lag (days)', fontsize=11)
    axes[1].set_ylabel('ACF', fontsize=11)
    axes[1].set_title('ACF - Primeros 15 Lags (Detalle)', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return acf_values


def print_acf_interpretation(series):
    """
    Imprime interpretación de ACF según literatura

    Guía de interpretación (Hyndman & Athanasopoulos, 2018):
    - ACF(1) indica memorización potencial por lag-1
    - Patrón semanal se ve en lags 7, 14, 21...
    - Patrón anual se ve en lag 365
    """
    acf_values = calculate_acf(series, nlags=60)

    print("\n" + "="*70)
    print("ANÁLISIS DE AUTOCORRELACIÓN (ACF)")
    print("="*70)
    print(f"\nACF(1)  = {acf_values[1]:.4f}")
    if acf_values[1] > 0.95:
        print(f"  → 🔴 CRÍTICO: Muy alta correlación de corto plazo")
        print(f"    Riesgo extremo de memorización por lag-1")
    elif acf_values[1] > 0.90:
        print(f"  → 🟠 ALTO: Alta autocorrelación de corto plazo")
        print(f"    Riesgo significativo de memorización")
    elif acf_values[1] > 0.80:
        print(f"  → 🟡 MODERADO: Autocorrelación notable")
        print(f"    Requiere atención en validación")
    else:
        print(f"  → 🟢 BAJO: Autocorrelación moderada")

    # Lag 7 (semanal)
    print(f"\nACF(7)  = {acf_values[7]:.4f}")
    if acf_values[7] > 0.70:
        print(f"  → Patrón semanal FUERTE detectado")
    else:
        print(f"  → Patrón semanal débil")


# ============================================================================
# SECCIÓN 2: CORRELACIÓN DE FEATURES VS TARGET
# ============================================================================

def analyze_feature_correlation(df, target_col='consumo'):
    """
    Analiza qué features tienen más correlation con target

    Esto es crucial para identificar features problemáticos
    (especialmente lags cortos que podrían causar memorización)

    Referencia: Hyndman & Athanasopoulos (2018), Sección 2.5
    """
    correlations = df.corr()[target_col].sort_values(ascending=False)

    print("\n" + "="*70)
    print("CORRELACIÓN DE FEATURES CON TARGET")
    print("="*70)

    for feature, corr in correlations.items():
        if feature == target_col:
            continue

        if abs(corr) > 0.95:
            risk = "🔴 CRÍTICO - Almacena información del target (data leakage)"
        elif abs(corr) > 0.80:
            risk = "🟠 ALTO - Muy fuerte, riesgo de memorización"
        elif abs(corr) > 0.50:
            risk = "🟡 MODERADO - Información útil pero manejable"
        else:
            risk = "🟢 OK - Información útil sin sobreajuste"

        print(f"{feature:25s}: r = {corr:7.4f}  {risk}")


# ============================================================================
# SECCIÓN 3: FRAMEWORK DE EVALUACIÓN EXPERIMENTAL
# ============================================================================

class ShuffleEffectEvaluator:
    """
    Framework completo para evaluar el efecto del shuffle

    Protocolo:
    1. Entrenar modelo sin shuffle
    2. Entrenar modelo con shuffle (arquitectura idéntica)
    3. Comparar métricas en test set
    4. Análisis estadístico y diagnóstico
    """

    def __init__(self, model_class, device='cpu'):
        """
        Args:
            model_class: clase del modelo PyTorch
            device: 'cpu' o 'cuda'
        """
        self.model_class = model_class
        self.device = device
        self.results = {}

    def train_model(self, train_loader, val_loader, epochs=20, lr=0.001,
                   shuffle_name='Unknown'):
        """
        Entrena un modelo

        Args:
            train_loader: DataLoader de entrenamiento
            val_loader: DataLoader de validación
            epochs: número de épocas
            lr: learning rate
            shuffle_name: nombre para logging

        Returns:
            tuple: (modelo entrenado, train_losses, val_losses)
        """
        print(f"\n{'='*70}")
        print(f"ENTRENANDO MODELO - Shuffle: {shuffle_name}")
        print(f"{'='*70}")

        n_features = train_loader.dataset.X.shape[2]
        model = self.model_class(n_features).to(self.device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3)

        train_losses, val_losses = [], []
        best_val_loss = float('inf')

        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_loss /= len(train_loader)

            # Validation
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
            val_loss /= len(val_loader)

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            scheduler.step(val_loss)

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1:2d}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        return model, train_losses, val_losses

    def evaluate_model(self, model, test_loader, scaler_target):
        """
        Evalúa el modelo en test set

        Returns:
            dict con MAE, RMSE, R², MAPE, predicciones
        """
        model.eval()
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(self.device)
                outputs = model(batch_X)
                all_predictions.append(outputs.cpu().numpy())
                all_targets.append(batch_y.numpy())

        y_pred_scaled = np.concatenate(all_predictions)
        y_test_scaled = np.concatenate(all_targets)

        y_test = scaler_target.inverse_transform(y_test_scaled.reshape(-1, 1))
        y_pred = scaler_target.inverse_transform(y_pred_scaled.reshape(-1, 1))

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'mape': mape,
            'y_test': y_test,
            'y_pred': y_pred
        }

    def compare_shuffle_effect(self, train_loader_no_shuffle, train_loader_with_shuffle,
                              val_loader, test_loader, scaler_target, epochs=20, lr=0.001):
        """
        Ejecuta el experimento completo: compara shuffle vs no-shuffle

        Protocolo según Bergmeir, Hyndman & Koo (2018):
        1. Entrenar modelo A con shuffle=False
        2. Entrenar modelo B con shuffle=True
        3. Evaluar ambos en test set (sin shuffle)
        4. Comparar métricas
        5. Análisis estadístico
        """
        # Experimento A: Sin Shuffle
        model_no_shuffle, losses_a_train, losses_a_val = self.train_model(
            train_loader_no_shuffle, val_loader, epochs=epochs, lr=lr,
            shuffle_name="False")
        results_no_shuffle = self.evaluate_model(model_no_shuffle, test_loader, scaler_target)

        # Experimento B: Con Shuffle
        model_with_shuffle, losses_b_train, losses_b_val = self.train_model(
            train_loader_with_shuffle, val_loader, epochs=epochs, lr=lr,
            shuffle_name="True")
        results_with_shuffle = self.evaluate_model(model_with_shuffle, test_loader, scaler_target)

        # Análisis comparativo
        results = self._analyze_results(results_no_shuffle, results_with_shuffle,
                                       losses_a_train, losses_a_val,
                                       losses_b_train, losses_b_val)

        self.results = results
        return results

    def _analyze_results(self, results_no_shuffle, results_with_shuffle,
                        losses_a_train, losses_a_val, losses_b_train, losses_b_val):
        """
        Análisis estadístico de los resultados

        Implementa:
        - Cálculo de degradación (%)
        - Paired t-test (significancia estadística)
        - Correlación de predicciones
        - Diagnóstico automático
        """
        mae_no_shuffle = results_no_shuffle['mae']
        mae_with_shuffle = results_with_shuffle['mae']

        rmse_no_shuffle = results_no_shuffle['rmse']
        rmse_with_shuffle = results_with_shuffle['rmse']

        r2_no_shuffle = results_no_shuffle['r2']
        r2_with_shuffle = results_with_shuffle['r2']

        # Degradación de MAE
        mae_degradation = ((mae_no_shuffle - mae_with_shuffle) / mae_with_shuffle) * 100
        rmse_degradation = ((rmse_no_shuffle - rmse_with_shuffle) / rmse_with_shuffle) * 100
        r2_improvement = ((r2_with_shuffle - r2_no_shuffle) / abs(r2_with_shuffle)) * 100 if r2_with_shuffle != 0 else 0

        # Test estadístico: Paired t-test
        errors_no_shuffle = np.abs(results_no_shuffle['y_test'] - results_no_shuffle['y_pred'])
        errors_with_shuffle = np.abs(results_with_shuffle['y_test'] - results_with_shuffle['y_pred'])

        t_stat, p_value = stats.ttest_rel(errors_no_shuffle.flatten(),
                                         errors_with_shuffle.flatten())

        # Correlación de predicciones
        pred_correlation = np.corrcoef(
            results_no_shuffle['y_pred'].flatten(),
            results_with_shuffle['y_pred'].flatten()
        )[0, 1]

        # Diagnóstico automático
        if mae_degradation > 50:
            diagnosis = "🔴 CRÍTICO: Memorización severa de secuencias"
            recommendation = "URGENTE: Rediseñar features, eliminar lags cortos"
        elif mae_degradation > 20:
            diagnosis = "🟠 SEVERO: Memorización significativa detectada"
            recommendation = "Eliminar lags <= 7, aumentar complejidad del modelo"
        elif mae_degradation > 10:
            diagnosis = "🟡 MODERADO: Algo de memorización"
            recommendation = "Revisar features, considerar eliminar lags cortos"
        else:
            diagnosis = "🟢 SALUDABLE: Aprendizaje de patrones reales"
            recommendation = "Mantener configuración, proceder con optimización"

        return {
            'results_no_shuffle': results_no_shuffle,
            'results_with_shuffle': results_with_shuffle,
            'losses_no_shuffle': {'train': losses_a_train, 'val': losses_a_val},
            'losses_with_shuffle': {'train': losses_b_train, 'val': losses_b_val},
            'mae_degradation': mae_degradation,
            'rmse_degradation': rmse_degradation,
            'r2_improvement': r2_improvement,
            'pred_correlation': pred_correlation,
            't_stat': t_stat,
            'p_value': p_value,
            'diagnosis': diagnosis,
            'recommendation': recommendation
        }

    def print_report(self):
        """
        Imprime reporte completo de resultados

        Referencia: Formato reportes Bergmeir et al. (2018)
        """
        if not self.results:
            print("⚠️  No hay resultados. Ejecuta compare_shuffle_effect() primero.")
            return

        r = self.results

        print("\n" + "="*70)
        print("REPORTE: EVALUACIÓN DEL EFECTO DE SHUFFLE")
        print("="*70)

        print("\n1. MÉTRICAS DE ENTRENAMIENTO SIN SHUFFLE")
        print("-" * 70)
        print(f"   MAE:  {r['results_no_shuffle']['mae']:.4f} GWh")
        print(f"   RMSE: {r['results_no_shuffle']['rmse']:.4f} GWh")
        print(f"   R²:   {r['results_no_shuffle']['r2']:.4f}")
        print(f"   MAPE: {r['results_no_shuffle']['mape']:.2f}%")

        print("\n2. MÉTRICAS DE ENTRENAMIENTO CON SHUFFLE")
        print("-" * 70)
        print(f"   MAE:  {r['results_with_shuffle']['mae']:.4f} GWh")
        print(f"   RMSE: {r['results_with_shuffle']['rmse']:.4f} GWh")
        print(f"   R²:   {r['results_with_shuffle']['r2']:.4f}")
        print(f"   MAPE: {r['results_with_shuffle']['mape']:.2f}%")

        print("\n3. DIFERENCIAS Y DEGRADACIÓN")
        print("-" * 70)
        print(f"   MAE Degradation:  {r['mae_degradation']:+.1f}%")
        print(f"   RMSE Degradation: {r['rmse_degradation']:+.1f}%")
        print(f"   R² Improvement:   {r['r2_improvement']:+.1f}%")

        print("\n4. ANÁLISIS ESTADÍSTICO")
        print("-" * 70)
        print(f"   Correlación Predicciones: {r['pred_correlation']:.4f}")
        print(f"   Paired t-test p-value:    {r['p_value']:.6f}")
        if r['p_value'] < 0.05:
            print(f"   → ✓ Diferencia SIGNIFICATIVA (p < 0.05)")
        else:
            print(f"   → ✗ Diferencia NO significativa (p >= 0.05)")

        print("\n5. DIAGNÓSTICO")
        print("-" * 70)
        print(f"   {r['diagnosis']}")
        print(f"\n   Recomendación: {r['recommendation']}")

        print("\n" + "="*70)

    def plot_comparison(self):
        """
        Visualiza resultados comparativos
        """
        if not self.results:
            print("⚠️  No hay resultados. Ejecuta compare_shuffle_effect() primero.")
            return

        r = self.results

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Comparación de MAE
        methods = ['shuffle=False', 'shuffle=True']
        mae_values = [r['results_no_shuffle']['mae'], r['results_with_shuffle']['mae']]
        colors = ['#ff6b6b', '#51cf66']
        axes[0, 0].bar(methods, mae_values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        axes[0, 0].set_title('MAE Comparison', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('MAE (GWh)', fontsize=11)
        for i, v in enumerate(mae_values):
            axes[0, 0].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3, axis='y')

        # 2. Comparación de RMSE
        rmse_values = [r['results_no_shuffle']['rmse'], r['results_with_shuffle']['rmse']]
        axes[0, 1].bar(methods, rmse_values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
        axes[0, 1].set_title('RMSE Comparison', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('RMSE (GWh)', fontsize=11)
        for i, v in enumerate(rmse_values):
            axes[0, 1].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='y')

        # 3. Curvas de entrenamiento
        axes[1, 0].plot(r['losses_no_shuffle']['train'], label='Train (no-shuffle)', linewidth=2)
        axes[1, 0].plot(r['losses_no_shuffle']['val'], label='Val (no-shuffle)', linewidth=2)
        axes[1, 0].plot(r['losses_with_shuffle']['train'], label='Train (shuffle)',
                       linewidth=2, linestyle='--')
        axes[1, 0].plot(r['losses_with_shuffle']['val'], label='Val (shuffle)',
                       linewidth=2, linestyle='--')
        axes[1, 0].set_title('Training Curves Comparison', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch', fontsize=11)
        axes[1, 0].set_ylabel('Loss', fontsize=11)
        axes[1, 0].legend(fontsize=9)
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Degradación
        degradations = [r['mae_degradation'], r['rmse_degradation'], r['r2_improvement']]
        metrics = ['MAE', 'RMSE', 'R²']
        colors_deg = ['#ff6b6b' if x > 0 else '#51cf66' for x in degradations]
        axes[1, 1].bar(metrics, degradations, color=colors_deg, alpha=0.7, edgecolor='black', linewidth=2)
        axes[1, 1].set_title('Degradation/Improvement (%)', fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel('Change (%)', fontsize=11)
        axes[1, 1].axhline(y=0, color='black', linestyle='-', linewidth=1)
        for i, v in enumerate(degradations):
            axes[1, 1].text(i, v + (2 if v > 0 else -5), f'{v:+.1f}%', ha='center', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig('shuffle_effect_evaluation.png', dpi=300, bbox_inches='tight')
        print("\n✓ Gráfico guardado: shuffle_effect_evaluation.png")
        plt.show()


# ============================================================================
# SECCIÓN 4: EJEMPLO DE USO
# ============================================================================

if __name__ == "__main__":

    print("""
    ╔════════════════════════════════════════════════════════════════════════╗
    ║  SCRIPT DE EVALUACIÓN: EFECTO DE SHUFFLE EN SERIES DE TIEMPO          ║
    ║                                                                        ║
    ║  Basado en literatura académica:                                      ║
    ║  - Bergmeir, Hyndman & Koo (2018)                                    ║
    ║  - Hyndman & Athanasopoulos (2018)                                   ║
    ║  - Box, Jenkins, Reinsel & Ljung (2015)                              ║
    ╚════════════════════════════════════════════════════════════════════════╝
    """)

    print("""
    MODO DE USO:

    1. Carga tus datos y preprocesa features
    2. Define tu modelo PyTorch (ej: CNN_LSTM, LSTM, GRU)
    3. Crea instancia de ShuffleEffectEvaluator
    4. Llama a compare_shuffle_effect()
    5. Lee el reporte con print_report()
    6. Visualiza con plot_comparison()

    EJEMPLO CÓDIGO:
    ─────────────────────────────────────────────────────

    # 1. Preparar datos
    train_loader_no_shuffle = DataLoader(..., shuffle=False)
    train_loader_with_shuffle = DataLoader(..., shuffle=True)
    val_loader = DataLoader(..., shuffle=False)
    test_loader = DataLoader(..., shuffle=False)

    # 2. Crear evaluador
    evaluator = ShuffleEffectEvaluator(model_class=YourModel, device='cuda')

    # 3. Ejecutar experimento
    results = evaluator.compare_shuffle_effect(
        train_loader_no_shuffle,
        train_loader_with_shuffle,
        val_loader,
        test_loader,
        scaler_target,
        epochs=20,
        lr=0.001
    )

    # 4. Ver resultados
    evaluator.print_report()
    evaluator.plot_comparison()

    ─────────────────────────────────────────────────────
    """)
