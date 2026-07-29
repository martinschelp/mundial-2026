"""
Random Forest para predecir home_score y away_score, con optimizacion de
hiperparametros via Optuna.

Features:
- Ranking FIFA "vigente a la fecha del partido" via merge_asof.
- Forma reciente (goles a favor / en contra) de los ultimos 10 partidos.
- "Contra quien": ranking FIFA promedio de los rivales recientes.
- Head-to-head: historial de gol entre los dos equipos.

Claves metodologicas:
- Todo con shift(1)/expanding -> sin data leakage.
- Split temporal para la evaluacion final (holdout).
- Optimizacion con TimeSeriesSplit (CV temporal) -> la busqueda no ve el futuro.
- RandomForest es MULTI-OUTPUT: un solo modelo predice los 2 goles a la vez.
"""

import difflib
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import optuna
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
optuna.logging.set_verbosity(optuna.logging.WARNING)

ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(f"\n[{ts}]  Iniciando script (Random Forest)...")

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
# 2) Forma reciente + "contra quien" (sin leakage)
#    opp_rank = ranking FIFA del rival enfrentado en cada partido de la ventana.
# ---------------------------------------------------------------------------
home = df[["match_id", "date", "home_team", "home_score", "away_score", "away_rank"]].copy()
home.columns = ["match_id", "date", "team", "gf", "ga", "opp_rank"]
home["side"] = "home"
away = df[["match_id", "date", "away_team", "away_score", "home_score", "home_rank"]].copy()
away.columns = ["match_id", "date", "team", "gf", "ga", "opp_rank"]
away["side"] = "away"
long = pd.concat([home, away]).sort_values(["team", "date"])

WINDOW = 10
g = long.groupby("team", group_keys=False)
long["gf_form"] = g["gf"].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())
long["ga_form"] = g["ga"].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())
# fuerza de los rivales recientes: ranking FIFA promedio de los ultimos rivales
long["opp_rank_form"] = g["opp_rank"].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())

cols_form = ["gf_form", "ga_form", "opp_rank_form"]
hf = long[long.side == "home"][["match_id"] + cols_form]
hf.columns = ["match_id", "home_gf_form", "home_ga_form", "home_opp_rank_form"]
af = long[long.side == "away"][["match_id"] + cols_form]
af.columns = ["match_id", "away_gf_form", "away_ga_form", "away_opp_rank_form"]
df = df.merge(hf, on="match_id").merge(af, on="match_id")

# ---------------------------------------------------------------------------
# 2b) Head-to-head: historial entre los dos equipos (sin leakage)
#     Normalizamos a la perspectiva del equipo alfabeticamente primero (ref)
#     y luego la pasamos a la perspectiva del LOCAL de cada partido.
# ---------------------------------------------------------------------------
h2h = df[["match_id", "date", "home_team", "away_team", "home_score", "away_score"]].copy()
par = np.sort(h2h[["home_team", "away_team"]].values, axis=1)
h2h["pair"] = par[:, 0] + " | " + par[:, 1]
h2h["ref"] = par[:, 0]                          # equipo de referencia del par
h2h["ref_diff"] = np.where(                     # diferencia de gol desde la vista de ref
    h2h["home_team"] == h2h["ref"],
    h2h["home_score"] - h2h["away_score"],
    h2h["away_score"] - h2h["home_score"],
)
h2h = h2h.sort_values(["pair", "date"])
gp = h2h.groupby("pair", group_keys=False)
h2h["h2h_ref_diff"] = gp["ref_diff"].apply(lambda s: s.shift(1).expanding().mean())
h2h["h2h_n"] = gp.cumcount()                     # enfrentamientos previos (0 = primero)
h2h["h2h_diff"] = np.where(                       # pasar a la vista del LOCAL actual
    h2h["home_team"] == h2h["ref"], h2h["h2h_ref_diff"], -h2h["h2h_ref_diff"],
).astype(float)
h2h["h2h_diff"] = h2h["h2h_diff"].fillna(0.0)     # sin historial -> neutro
df = df.merge(h2h[["match_id", "h2h_diff", "h2h_n"]], on="match_id")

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
    "home_opp_rank_form", "away_opp_rank_form",   # contra quien (fuerza rivales)
    "h2h_diff", "h2h_n",                          # head-to-head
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

# Parametros fijos (no se optimizan)
FIXED = {
    "n_jobs": -1,
    "random_state": 42,
}

# ---------------------------------------------------------------------------
# 5) Optimizacion de hiperparametros con Optuna + CV temporal
# ---------------------------------------------------------------------------
N_TRIALS = 200                              # total acumulado entre ejecuciones
N_SPLITS = 5
STUDY_NAME = "rf_fifa"
STORAGE = "sqlite:///optuna_rf.db"         # checkpoint automatico por trial
CHECKPOINT = "best_params_rf.json"         # snapshot legible del mejor resultado


def objective(trial):
    params = {
        **FIXED,
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "max_depth": trial.suggest_int("max_depth", 4, 24),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
    }
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    maes = []
    for tr_idx, va_idx in tscv.split(X_train):
        m = RandomForestRegressor(**params)
        m.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])     # multi-output: 2 goles a la vez
        p = m.predict(X_train.iloc[va_idx])
        maes.append(mean_absolute_error(y_train.iloc[va_idx], p))  # promedio de los 2 targets
    return float(np.mean(maes))


def log_trial(study, trial):
    """Imprime cada trial y, cada 10 trials, guarda el mejor resultado en JSON."""
    mejor = "  <-- mejor" if trial.number == study.best_trial.number else ""
    params = "  ".join(
        f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
        for k, v in trial.params.items()
    )
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}]  trial {trial.number:3d}  MAE={trial.value:.4f}{mejor}")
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

best_params = {**FIXED, **study.best_params}
print(f"Mejor MAE (CV): {study.best_value:.3f}")
print("Mejores hiperparametros:")
for k, v in study.best_params.items():
    print(f"  {k:18s} {v}")

# ---------------------------------------------------------------------------
# 6) Evaluar en el holdout (modelo entrenado solo con train)
# ---------------------------------------------------------------------------
eval_model = RandomForestRegressor(**best_params).fit(X_train, y_train)
pred = eval_model.predict(X_test)

mae_home = mean_absolute_error(y_test["home_score"], pred[:, 0])
mae_away = mean_absolute_error(y_test["away_score"], pred[:, 1])
print(f"\nMAE goles local:     {mae_home:.3f}")
print(f"MAE goles visitante: {mae_away:.3f}")

outcome = lambda h, a: np.sign(np.asarray(h) - np.asarray(a))
real = outcome(y_test["home_score"], y_test["away_score"])
guess = outcome(np.round(pred[:, 0]), np.round(pred[:, 1]))
acierto_1x2 = (real == guess).mean()
print(f"Acierto del resultado (1X2): {acierto_1x2:.1%}")

print("\nImportancia de cada feature:")
for f, imp in sorted(zip(features, eval_model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:18s} {imp:.3f}")

# Guardar metricas e importancias
with open("metricas_rf.json", "w") as fh:
    json.dump({
        "mae_cv": round(float(study.best_value), 4),
        "mae_holdout_home": round(float(mae_home), 4),
        "mae_holdout_away": round(float(mae_away), 4),
        "acierto_1x2_holdout": round(float(acierto_1x2), 4),
        "n_test": int(len(y_test)),
        "best_params": best_params,
    }, fh, indent=2)
pd.DataFrame({
    "feature": features,
    "importancia": eval_model.feature_importances_,
}).sort_values("importancia", ascending=False).to_csv("importancia_features_rf.csv", index=False)
print("Metricas en metricas_rf.json | importancias en importancia_features_rf.csv")

# ---------------------------------------------------------------------------
# 6b) Modelo FINAL: reentrenado con el 100% de los datos para predecir
# ---------------------------------------------------------------------------
final_model = RandomForestRegressor(**best_params).fit(X, y)
joblib.dump(final_model, "modelo_rf.pkl")
print("Modelo final guardado en modelo_rf.pkl")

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
        if h.empty or h[["gf_form", "ga_form", "opp_rank_form"]].isna().any(axis=None):
            return None
        return (float(h["gf_form"].iloc[0]), float(h["ga_form"].iloc[0]),
                float(h["opp_rank_form"].iloc[0]))

    def ultimo_rank(team):
        r = fifa[fifa["team"] == team].sort_values("rank_date").tail(1)
        if r.empty:
            return None
        return float(r["rank"].iloc[0]), float(r["total_points"].iloc[0])

    def h2h_actual(home, away):
        """Historial entre ambos (todo el pasado), desde la vista del local."""
        m = df[((df.home_team == home) & (df.away_team == away)) |
               ((df.home_team == away) & (df.away_team == home))]
        if m.empty:
            return 0.0, 0
        diff = np.where(m.home_team == home,
                        m.home_score - m.away_score,
                        m.away_score - m.home_score)
        return float(np.mean(diff)), int(len(m))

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
    h2h_diff, h2h_n = h2h_actual(home_team, away_team)
    x = pd.DataFrame([{
        "home_rank": hr[0], "away_rank": ar[0], "rank_diff": ar[0] - hr[0],
        "home_points": hr[1], "away_points": ar[1],
        "home_gf_form": hf[0], "home_ga_form": hf[1],
        "away_gf_form": af[0], "away_ga_form": af[1],
        "home_opp_rank_form": hf[2], "away_opp_rank_form": af[2],
        "h2h_diff": h2h_diff, "h2h_n": h2h_n,
        "neutral": neutral, "is_friendly": is_friendly,
    }])[features]
    return home_team, away_team, x


def predecir(home_team, away_team, neutral=0, is_friendly=0):
    """Predice el marcador (goles esperados). Devuelve una fila para el CSV o None."""
    fila = _fila_features(home_team, away_team, neutral, is_friendly)
    if fila is None:
        return None
    home_team, away_team, x = fila
    p = final_model.predict(x)[0]
    print(f"{home_team} {p[0]:.1f} - {p[1]:.1f} {away_team}")
    return {
        "home_team": home_team, "away_team": away_team, "neutral": neutral,
        "goles_home": round(float(p[0]), 2), "goles_away": round(float(p[1]), 2),
    }


# ---------------------------------------------------------------------------
# 8) 1ra fecha del Mundial 2026
#    neutral=0 para las sedes (Mexico, Canada, USA): juegan de local.
# ---------------------------------------------------------------------------
PARTIDOS = [
    ("Mexico", "South Africa", 0),            # sede -> local
    ("South Korea", "Czech Republic", 1),
    ("Canada", "Bosnia and Herzegovina", 0),  # sede -> local
    ("United States", "Paraguay", 0),         # sede -> local
    ("Qatar", "Switzerland", 1),
    ("Brazil", "Morocco", 1),
    ("Haiti", "Scotland", 1),
    ("Australia", "Turkey", 1),
    ("Germany", "Curaçao", 1),
    ("Netherlands", "Japan", 1),
    ("Ivory Coast", "Ecuador", 1),
    ("Sweden", "Tunisia", 1),
    ("Spain", "Cape Verde", 1),
    ("Belgium", "Egypt", 1),
    ("Saudi Arabia", "Uruguay", 1),
    ("Iran", "New Zealand", 1),
    ("France", "Senegal", 1),
    ("Iraq", "Norway", 1),
    ("Argentina", "Algeria", 1),
    ("Austria", "Jordan", 1),
    ("Portugal", "Congo", 1),
    ("England", "Croatia", 1),
    ("Ghana", "Panama", 1),
    ("Uzbekistan", "Colombia", 1),
]

print("\n=== Prediccion 1ra fecha del Mundial 2026 ===")
filas = []
for home, away, n in PARTIDOS:
    fila = predecir(home, away, neutral=n)
    if fila is not None:
        filas.append(fila)

CSV_OUT = "predicciones_mundial2026_RF.csv"
pd.DataFrame(filas).to_csv(CSV_OUT, index=False)
print(f"\nGuardadas {len(filas)} predicciones en {CSV_OUT}")
