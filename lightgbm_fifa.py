"""
LightGBM para predecir home_score y away_score, con optimizacion de
hiperparametros via Optuna.

Claves metodologicas:
- Forma reciente con shift(1) -> sin data leakage.
- Ranking FIFA "vigente a la fecha del partido" via merge_asof.
- Split temporal para la evaluacion final (holdout).
- Optimizacion de hiperparametros con TimeSeriesSplit (CV temporal) ->
  la busqueda NO ve el futuro, evita metricas infladas.
- LightGBM no es multi-output: entrenamos 2 modelos (home_score y away_score)
  con el MISMO set de hiperparametros, optimizado sobre el MAE promedio.
"""

import difflib
import json
from datetime import datetime

import numpy as np
import pandas as pd
import optuna
from lightgbm import LGBMRegressor, early_stopping
from scipy.stats import poisson
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
optuna.logging.set_verbosity(optuna.logging.WARNING)

ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(f"\n[{ts}]  Iniciando script...")

# ---------------------------------------------------------------------------
# 1) Cargar datos
# ---------------------------------------------------------------------------
df = pd.read_csv("results.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.dropna(subset=["home_score", "away_score"])
df = df.sort_values("date").reset_index(drop=True)
df["match_id"] = df.index

fifa = pd.read_csv("fifa_ranking.csv")
fifa["rank_date"] = pd.to_datetime(fifa["rank_date"])

# Mapear nombres de results.csv -> nombres del ranking FIFA
NAME_MAP = {
    "United States": "USA",
    "South Korea": "Korea Republic",
    "North Korea": "Korea DPR",
    "Iran": "IR Iran",
    "China": "China PR",
    "Ivory Coast": "Côte d'Ivoire",
    "DR Congo": "Congo DR",
    "Eswatini": "Swaziland",
    "Cape Verde": "Cabo Verde",
    "Kyrgyzstan": "Kyrgyz Republic",
    "Taiwan": "Chinese Taipei",
    "Brunei": "Brunei Darussalam",
    "Saint Kitts and Nevis": "St. Kitts and Nevis",
    "Saint Lucia": "St. Lucia",
    "Saint Vincent and the Grenadines": "St. Vincent / Grenadines",
    "United States Virgin Islands": "US Virgin Islands",
}
# Pasamos el ranking al "idioma" de results.csv (invertimos el map)
inv = {v: k for k, v in NAME_MAP.items()}
fifa["team"] = fifa["country_full"].replace(inv)
fifa = fifa.sort_values("rank_date")[["team", "rank_date", "rank", "total_points"]]


def add_fifa_rank(df, side):
    """Agrega rank y puntos FIFA del equipo 'side' (home/away) vigentes a la fecha."""
    col = f"{side}_team"
    left = df[["match_id", "date", col]].rename(columns={col: "team"}).sort_values("date")
    merged = pd.merge_asof(
        left, fifa, left_on="date", right_on="rank_date",
        by="team", direction="backward",
    )
    merged = merged.rename(columns={"rank": f"{side}_rank", "total_points": f"{side}_points"})
    return merged[["match_id", f"{side}_rank", f"{side}_points"]]


df = df.merge(add_fifa_rank(df, "home"), on="match_id")
df = df.merge(add_fifa_rank(df, "away"), on="match_id")

# ---------------------------------------------------------------------------
# 2) Forma reciente (sin leakage)
# ---------------------------------------------------------------------------
home = df[["match_id", "date", "home_team", "home_score", "away_score"]].copy()
home.columns = ["match_id", "date", "team", "gf", "ga"]
home["side"] = "home"
away = df[["match_id", "date", "away_team", "away_score", "home_score"]].copy()
away.columns = ["match_id", "date", "team", "gf", "ga"]
away["side"] = "away"
long = pd.concat([home, away]).sort_values(["team", "date"])

WINDOW = 10
g = long.groupby("team", group_keys=False)
long["gf_form"] = g["gf"].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())
long["ga_form"] = g["ga"].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())

hf = long[long.side == "home"][["match_id", "gf_form", "ga_form"]]
hf.columns = ["match_id", "home_gf_form", "home_ga_form"]
af = long[long.side == "away"][["match_id", "gf_form", "ga_form"]]
af.columns = ["match_id", "away_gf_form", "away_ga_form"]
df = df.merge(hf, on="match_id").merge(af, on="match_id")

# ---------------------------------------------------------------------------
# 3) Features finales
# ---------------------------------------------------------------------------
df["neutral"] = df["neutral"].astype(int)
df["is_friendly"] = (df["tournament"] == "Friendly").astype(int)
df["rank_diff"] = df["away_rank"] - df["home_rank"]      # +: rival peor rankeado

features = [
    "home_rank", "away_rank", "rank_diff",
    "home_points", "away_points",
    "home_gf_form", "home_ga_form",
    "away_gf_form", "away_ga_form",
    "neutral", "is_friendly",
]
TARGETS = ["home_score", "away_score"]
data = df.dropna(subset=features).reset_index(drop=True)

X = data[features]
y = data[TARGETS]

# ---------------------------------------------------------------------------
# 4) Split temporal (holdout para la evaluacion final)
# ---------------------------------------------------------------------------
split = int(len(data) * 0.7)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
print(f"Partidos usables (con ranking FIFA): {len(data)}  |  train {len(X_train)}  test {len(X_test)}")

# Parametros fijos (no se optimizan). Adaptados de tu template de LightGBM:
# objective/metric pasan a regresion (MAE) porque predecimos goles, no 0/1.
EARLY_STOPPING = 400
FIXED = {
    "objective": "regression_l1",   # equivalente a tu "binary" pero para goles
    "metric": "l1",                 # MAE (tu "auc" no aplica a regresion)
    "first_metric_only": True,
    "boost_from_average": True,
    "feature_pre_filter": False,
    "force_row_wise": True,         # evita el warning
    "max_bin": 31,
    "n_estimators": 9999,           # num_iterations grande; lo corta el early stopping
    "random_state": 250007,             # tu seed
    "n_jobs": -1,
    "verbose": -1,                  # tu verbosity = -100
}

# ---------------------------------------------------------------------------
# 5) Optimizacion de hiperparametros con Optuna + CV temporal
# ---------------------------------------------------------------------------
N_TRIALS = 60                              # total acumulado entre ejecuciones
N_SPLITS = 5
STUDY_NAME = "lgbm_fifa"
STORAGE = "sqlite:///optuna_lgbm.db"       # checkpoint automatico por trial
CHECKPOINT = "best_params.json"            # snapshot legible del mejor resultado


def objective(trial):
    # Tu espacio de busqueda (makeParamSet): 4 hiperparametros.
    params = {
        **FIXED,
        "num_leaves": trial.suggest_int("num_leaves", 2, 256),
        "min_child_samples": trial.suggest_int("min_child_samples", 2, 8192),  # min_data_in_leaf
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.1, 0.9),  # feature_fraction
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.5),
    }
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    maes, iters = [], []
    for tr_idx, va_idx in tscv.split(X_train):
        Xtr, Xva = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        for target in TARGETS:
            ytr, yva = y_train[target].iloc[tr_idx], y_train[target].iloc[va_idx]
            m = LGBMRegressor(**params)
            m.fit(
                Xtr, ytr,
                eval_set=[(Xva, yva)],
                callbacks=[early_stopping(EARLY_STOPPING, first_metric_only=True, verbose=False)],
            )
            maes.append(mean_absolute_error(yva, m.predict(Xva)))
            iters.append(m.best_iteration_ or params["n_estimators"])
    # guardamos cuantas iteraciones eligio el early stopping (promedio) para el modelo final
    trial.set_user_attr("best_iter", int(np.mean(iters)))
    return float(np.mean(maes))


def log_trial(study, trial):
    """Imprime cada trial y, cada 10 trials, guarda el mejor resultado en JSON."""
    mejor = "  <-- mejor" if trial.number == study.best_trial.number else ""
    params = "  ".join(
        f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
        for k, v in trial.params.items()
    )
    it = trial.user_attrs.get("best_iter", "?")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}]  trial {trial.number:3d}  MAE={trial.value:.4f}  iters~{it}{mejor}")
    print(f"                       {params}")

    n_done = len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
    if n_done % 10 == 0:
        with open(CHECKPOINT, "w") as fh:
            json.dump(
                {"n_trials": n_done,
                 "best_value": study.best_value,
                 "best_params": study.best_params},
                fh, indent=2,
            )
        print(f"         [checkpoint: {n_done} trials -> {CHECKPOINT}]")


# Storage persistente: cada trial se guarda en SQLite. Si se corta la ejecucion,
# al re-correr el script retoma el estudio y sigue desde donde quedo.
print(f"\nOptimizando hiperparametros (objetivo {N_TRIALS} trials, CV temporal {N_SPLITS} folds)...")
study = optuna.create_study(
    study_name=STUDY_NAME, storage=STORAGE,
    direction="minimize", load_if_exists=True,
)
ya_hechos = len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
restantes = max(0, N_TRIALS - ya_hechos)
if ya_hechos:
    print(f"Estudio existente: {ya_hechos} trials ya completados, faltan {restantes}.")
if restantes:
    study.optimize(objective, n_trials=restantes, callbacks=[log_trial])
else:
    print("Ya se alcanzo el objetivo de trials; uso los resultados guardados.")

# Para el modelo final fijamos n_estimators = iteraciones que eligio el early
# stopping en el mejor trial (asi no necesitamos eval_set al reentrenar).
final_iters = study.best_trial.user_attrs.get("best_iter", FIXED["n_estimators"])
best_params = {**FIXED, **study.best_params, "n_estimators": final_iters}
print(f"Iteraciones finales (early stopping): {final_iters}")
print(f"Mejor MAE (CV): {study.best_value:.3f}")
print("Mejores hiperparametros:")
for k, v in study.best_params.items():
    print(f"  {k:18s} {v}")

# ---------------------------------------------------------------------------
# 6) Evaluar en el holdout (modelos entrenados solo con train)
# ---------------------------------------------------------------------------
eval_models = {t: LGBMRegressor(**best_params).fit(X_train, y_train[t]) for t in TARGETS}
pred = {t: eval_models[t].predict(X_test) for t in TARGETS}

print(f"\nMAE goles local:     {mean_absolute_error(y_test['home_score'], pred['home_score']):.3f}")
print(f"MAE goles visitante: {mean_absolute_error(y_test['away_score'], pred['away_score']):.3f}")

outcome = lambda h, a: np.sign(np.asarray(h) - np.asarray(a))
real = outcome(y_test["home_score"], y_test["away_score"])
guess = outcome(np.round(pred["home_score"]), np.round(pred["away_score"]))
print(f"Acierto del resultado (1X2): {(real == guess).mean():.1%}")

print("\nImportancia de cada feature (modelo home_score):")
for f, imp in sorted(zip(features, eval_models["home_score"].feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:16s} {imp}")

# ---------------------------------------------------------------------------
# 6b) Modelos FINALES: reentrenados con el 100% de los datos para predecir
# ---------------------------------------------------------------------------
final_models = {t: LGBMRegressor(**best_params).fit(X, y[t]) for t in TARGETS}

# ---------------------------------------------------------------------------
# 7) Predecir un partido nuevo
# ---------------------------------------------------------------------------
EQUIPOS = sorted(set(long["team"]))          # todos los nombres validos (en ingles)

# Alias frecuentes en espanol -> nombre real del dataset
ALIAS = {
    "sudafrica": "South Africa",
    "corea del sur": "South Korea",
    "corea del norte": "North Korea",
    "estados unidos": "United States",
    "eeuu": "United States",
    "inglaterra": "England",
    "alemania": "Germany",
    "brasil": "Brazil",
    "espana": "Spain",
    "italia": "Italy",
    "francia": "France",
    "paises bajos": "Netherlands",
    "holanda": "Netherlands",
    "belgica": "Belgium",
    "croacia": "Croatia",
    "japon": "Japan",
    "marruecos": "Morocco",
    "arabia saudita": "Saudi Arabia",
    "costa de marfil": "Ivory Coast",
}


def resolver_nombre(nombre):
    """Devuelve el nombre valido del equipo, tolerando espanol y typos."""
    n = nombre.strip()
    if n in EQUIPOS:                          # ya es correcto
        return n
    if n.lower() in ALIAS:                    # alias en espanol conocido
        return ALIAS[n.lower()]
    # busca el mas parecido (typos, mayusculas, acentos)
    cerca = difflib.get_close_matches(n.title(), EQUIPOS, n=1, cutoff=0.6)
    if cerca:
        print(f"  (interpreto '{nombre}' como '{cerca[0]}')")
        return cerca[0]
    sugerencias = difflib.get_close_matches(n.title(), EQUIPOS, n=3, cutoff=0.4)
    extra = f" Quisiste decir: {', '.join(sugerencias)}?" if sugerencias else ""
    print(f"  No encontre el equipo '{nombre}'.{extra}")
    return None


def _fila_features(home_team, away_team, neutral, is_friendly):
    """Resuelve nombres y arma la fila de features. Devuelve (home, away, x) o None."""
    home_team = resolver_nombre(home_team)
    away_team = resolver_nombre(away_team)
    if home_team is None or away_team is None:
        return None

    def ultima_forma(team):
        h = long[(long["team"] == team)].sort_values("date").tail(1)
        if h.empty or h[["gf_form", "ga_form"]].isna().any(axis=None):
            return None
        return float(h["gf_form"].iloc[0]), float(h["ga_form"].iloc[0])

    def ultimo_rank(team):
        r = fifa[fifa["team"] == team].sort_values("rank_date").tail(1)
        if r.empty:
            return None
        return float(r["rank"].iloc[0]), float(r["total_points"].iloc[0])

    hf = ultima_forma(home_team)
    af = ultima_forma(away_team)
    if hf is None or af is None:
        print(f"Sin datos suficientes para {home_team} o {away_team}")
        return None
    hr = ultimo_rank(home_team)
    ar = ultimo_rank(away_team)
    if hr is None or ar is None:
        print(f"Sin ranking FIFA para {home_team} o {away_team}")
        return None
    x = pd.DataFrame([{
        "home_rank": hr[0], "away_rank": ar[0], "rank_diff": ar[0] - hr[0],
        "home_points": hr[1], "away_points": ar[1],
        "home_gf_form": hf[0], "home_ga_form": hf[1],
        "away_gf_form": af[0], "away_ga_form": af[1],
        "neutral": neutral, "is_friendly": is_friendly,
    }])[features]
    return home_team, away_team, x


def predecir(home_team, away_team, neutral=0, is_friendly=0):
    """Predice el marcador (goles esperados) usando forma reciente + ranking FIFA."""
    fila = _fila_features(home_team, away_team, neutral, is_friendly)
    if fila is None:
        return
    home_team, away_team, x = fila
    ph = final_models["home_score"].predict(x)[0]
    pa = final_models["away_score"].predict(x)[0]
    print(f"{home_team} {ph:.1f} - {pa:.1f} {away_team}")


def predecir_prob(home_team, away_team, neutral=0, is_friendly=0, max_goles=6):
    """Probabilidad de cada cantidad de goles via Poisson(lambda=goles esperados).

    Asume independencia entre los goles de cada equipo: P(i-j) = P_home(i)*P_away(j).
    """
    fila = _fila_features(home_team, away_team, neutral, is_friendly)
    if fila is None:
        return
    home_team, away_team, x = fila
    lam_h = max(1e-6, float(final_models["home_score"].predict(x)[0]))
    lam_a = max(1e-6, float(final_models["away_score"].predict(x)[0]))

    ks = np.arange(max_goles + 1)
    p_home = poisson.pmf(ks, lam_h)
    p_away = poisson.pmf(ks, lam_a)
    # matriz de marcadores, normalizada para compensar la cola cortada en max_goles
    M = np.outer(p_home, p_away)
    M /= M.sum()

    print(f"\n{home_team} vs {away_team}  (goles esperados: {lam_h:.2f} - {lam_a:.2f})")
    print(f"  P(goles {home_team:<14}): " + "  ".join(f"{k}={p_home[k]:.0%}" for k in ks))
    print(f"  P(goles {away_team:<14}): " + "  ".join(f"{k}={p_away[k]:.0%}" for k in ks))

    # 5 marcadores exactos mas probables
    top = np.argsort(M, axis=None)[::-1][:5]
    print("  Marcadores mas probables:")
    for flat in top:
        i, j = np.unravel_index(flat, M.shape)
        print(f"    {home_team} {i} - {j} {away_team}   {M[i, j]:.1%}")

    # Resultado 1X2 (sumando la matriz)
    p_local = np.tril(M, -1).sum()    # i > j
    p_empate = np.trace(M)            # i == j
    p_visita = np.triu(M, 1).sum()    # j > i
    print(f"  1X2 -> {home_team}: {p_local:.0%}  |  empate: {p_empate:.0%}  |  {away_team}: {p_visita:.0%}")


# ---------------------------------------------------------------------------
# 8) 1ra fecha del Mundial 2026 (todos con neutral=1)
# ---------------------------------------------------------------------------
print("\n=== Prediccion 1ra fecha del Mundial 2026 ===")
predecir("Mexico", "South Africa", neutral=1)
predecir("South Korea", "Czech Republic", neutral=1)
predecir("Canada", "Bosnia and Herzegovina", neutral=1)
predecir("United States", "Paraguay", neutral=1)
predecir("Qatar", "Switzerland", neutral=1)
predecir("Brazil", "Morocco", neutral=1)
predecir("Haiti", "Scotland", neutral=1)
predecir("Australia", "Turkey", neutral=1)
predecir("Germany", "Curaçao", neutral=1)
predecir("Netherlands", "Japan", neutral=1)
predecir("Ivory Coast", "Ecuador", neutral=1)
predecir("Sweden", "Tunisia", neutral=1)
predecir("Spain", "Cape Verde", neutral=1)
predecir("Belgium", "Egypt", neutral=1)
predecir("Saudi Arabia", "Uruguay", neutral=1)
predecir("Iran", "New Zealand", neutral=1)
predecir("France", "Senegal", neutral=1)
predecir("Iraq", "Norway", neutral=1)
predecir("Argentina", "Algeria", neutral=1)
predecir("Austria", "Jordan", neutral=1)
predecir("Portugal", "Congo", neutral=1)
predecir("England", "Croatia", neutral=1)
predecir("Ghana", "Panama", neutral=1)
predecir("Uzbekistan", "Colombia", neutral=1)

# ---------------------------------------------------------------------------
# 9) Probabilidades por marcador (Poisson) - ejemplos
# ---------------------------------------------------------------------------
print("\n=== Probabilidades por cantidad de goles (Poisson) ===")
predecir_prob("Mexico", "South Africa", neutral=1)
predecir_prob("Brazil", "Morocco", neutral=1)
predecir_prob("Argentina", "Algeria", neutral=1)
