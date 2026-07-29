# Predicción del Mundial 2026 con LightGBM + Poisson

Modelo de *machine learning* para predecir resultados de partidos de fútbol y **simular el Mundial 2026** ronda por ronda, combinando **regresión Poisson con LightGBM**, un **ensemble multi-semilla** y una capa de probabilidades sobre la matriz de marcadores.

## Idea general

Los goles de un partido son **conteos** (0, 1, 2, …), así que se modelan con **dos regresores LightGBM con `objective="poisson"`** —uno para los goles del local y otro para los del visitante—. Cada modelo predice directamente la media esperada de goles (λ), que alimenta la fórmula de Poisson:

```
P(k goles) = e^(-λ) · λ^k / k!
```

Con las dos distribuciones se arma la **matriz de marcadores** y de ahí salen las probabilidades de local / empate / visitante y el marcador más probable de cada partido. Encadenando esas probabilidades ronda a ronda se simula el torneo completo.

## Decisiones metodológicas

- **Sin *data leakage*.** La forma reciente se calcula con `shift(1)` (ventana de 10 partidos) y los ratings se toman *vigentes a la fecha del partido*.
- **Elo reconstruido partido a partido** a partir del historial de resultados → rating pre-partido de cada selección.
- **Ratings FC (EA Sports)** por año (OVR/ATT/MID/DEF), scrapeados de fifaindex.com para la serie FIFA 05 → FC 26.
- **Validación temporal.** Búsqueda de hiperparámetros con `TimeSeriesSplit` (la CV nunca ve el futuro) y **holdout temporal** para la evaluación final.
- **Optimización con Optuna** (500 trials) minimizando el MAE de la CV.
- **Ensemble multi-semilla:** cada modelo se promedia sobre **200 `random_state`** para reducir la varianza de la predicción.

## Resultados (holdout temporal, 7.425 partidos)

| Métrica | Valor |
|---|---|
| MAE (CV) | 0.930 |
| MAE holdout — local | 1.013 |
| MAE holdout — visitante | 0.820 |
| **Acierto 1X2 (holdout)** | **60.9 %** |
| Acierto marcador exacto | 13.9 % |
| Ensemble | 200 semillas |

Las features más determinantes resultaron la **diferencia de Elo** (`rating_diff`), la **forma defensiva/ofensiva reciente** y el **historial head-to-head**.

## Simulación del Mundial 2026

Encadenando las probabilidades ronda por ronda (`predicciones_mundial2026_round32 → round16 → cuartos → semis → final`), el modelo proyecta:

- **Final:** 🇫🇷 Francia vs. 🏴 Inglaterra — Francia favorita (46 % vs. 27 %, empate 26 %).
- **Semifinales:** Francia–España y Inglaterra–Argentina.

## Estructura

```
lgbm_poisson_fifa.py             # modelo final: features, Elo, Optuna, ensemble y capa de probabilidades
scrape_fifaindex_history.py      # recolección de ratings FC (fifaindex.com) vía cloudscraper
fifaindex_history_panel.csv      # panel de ratings por selección y año (input del modelo)
best_params_poisson.json         # hiperparámetros óptimos (Optuna)
metricas_poisson.json            # métricas de evaluación
importancia_features_poisson.csv
predicciones_mundial2026_*.csv   # bracket simulado: round32, round16, cuartos, semis, final
```

## Datos

- **Resultados históricos de partidos** (`results.csv`, no incluido por tamaño) — [International football results, Kaggle](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017).
- **Ratings FC** — `fifaindex_history_panel.csv` (incluido); se regenera con `scrape_fifaindex_history.py`.
- El **Elo** se reconstruye dentro del script a partir de `results.csv`.

## Cómo correr

```bash
pip install pandas numpy scikit-learn lightgbm optuna scipy joblib cloudscraper
# colocar results.csv en la carpeta (ver enlace de Kaggle)
python lgbm_poisson_fifa.py
```

## Stack

`Python` · `LightGBM` · `Optuna` · `scikit-learn` · `pandas` · `scipy.stats.poisson` · `cloudscraper`

---

> Proyecto personal de exploración. El código prioriza la iteración rápida sobre la ingeniería de producción.
