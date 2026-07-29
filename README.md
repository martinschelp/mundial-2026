# Predicción del Mundial 2026 con LightGBM + Poisson

Modelo de *machine learning* para predecir resultados de partidos de fútbol y simular el Mundial 2026, combinando **regresión Poisson con LightGBM** y una capa de probabilidades sobre la matriz de marcadores.

## Idea general

Los goles de un partido son **conteos** (0, 1, 2, …), así que se modelan con **dos regresores LightGBM con `objective="poisson"`** —uno para los goles del local y otro para los del visitante—. Cada modelo predice directamente la media esperada de goles (λ), que alimenta la fórmula de Poisson:

```
P(k goles) = e^(-λ) · λ^k / k!
```

Con las dos distribuciones se arma la **matriz de marcadores** y de ahí se derivan las probabilidades de local / empate / visitante y el marcador más probable de cada partido.

## Decisiones metodológicas

- **Sin *data leakage*.** La forma reciente de cada equipo se calcula con `shift(1)` y el ranking FIFA se une con `merge_asof` (ranking vigente a la fecha del partido, nunca uno futuro).
- **Validación temporal.** Búsqueda de hiperparámetros con `TimeSeriesSplit` (la CV no ve el futuro) y **holdout temporal** para la evaluación final.
- **Optimización con Optuna** minimizando el MAE de la CV.
- **Features:** diferencia de ranking, forma reciente (goles a favor/en contra), historial head-to-head, ratings ofensivo/defensivo/medio (FC26), condición de local/neutral, si es amistoso, etc.

## Resultados (holdout)

| Métrica | Valor |
|---|---|
| MAE (CV) | 0.935 |
| MAE holdout — local | 1.012 |
| MAE holdout — visitante | 0.829 |
| Acierto 1X2 (holdout) | **56.2 %** |
| Partidos de test | 8 427 |

Las features más importantes resultaron la **forma del rival según ranking**, la **diferencia de ranking** y el **head-to-head**.

## Estructura

```
lgbm_poisson_fifa.py            # modelo principal (Poisson + Optuna + capa de probabilidades)
random_forest_fifa.py           # baseline alternativo con Random Forest
lightgbm_fifa.py                # variante LightGBM (regresión L1)
best_params_poisson.json        # hiperparámetros óptimos hallados por Optuna
metricas_poisson.json           # métricas de evaluación
importancia_features_poisson.csv
predicciones_mundial2026_v2.csv # predicciones partido a partido (xG, probabilidades, marcador top)
```

## Datos

Los datasets crudos son **públicos** y no se incluyen en el repo por tamaño:

- **Resultados históricos de partidos** (`results.csv`) — [International football results, Kaggle](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017).
- **Ranking FIFA histórico** (`fifa_ranking.csv`) — dataset público de ranking FIFA.
- `fc26_ratings.csv` — ratings de equipos (incluido en el repo).

## Cómo correr

```bash
pip install pandas numpy scikit-learn lightgbm optuna scipy joblib
python lgbm_poisson_fifa.py
```

## Stack

`Python` · `LightGBM` · `Optuna` · `scikit-learn` · `pandas` · `scipy.stats.poisson`
