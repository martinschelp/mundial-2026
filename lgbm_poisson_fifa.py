"""
LightGBM con objective="poisson" para predecir home_score y away_score,
con optimizacion de hiperparametros via Optuna.

Por que Poisson:
- Los goles son CONTEOS (0, 1, 2, ...). Poisson esta hecho para eso.
- Predice directamente la MEDIA (lambda) y garantiza predicciones >= 0.
- Esa lambda es exactamente lo que necesita la formula de probabilidades
  P(k goles) = e^(-lambda) * lambda^k / k!  -> el modelo y la capa de
  probabilidades hablan el mismo idioma (a diferencia de regression_l1,
  que predice la mediana).

Claves metodologicas (iguales al script de regresion):
- Forma reciente con shift(1) -> sin data leakage.
- Ranking FIFA "vigente a la fecha del partido" via merge_asof.
- Split temporal para la evaluacion final (holdout).
- Optimizacion con TimeSeriesSplit (CV temporal) -> la busqueda no ve el futuro.
- 2 modelos (home_score y away_score) con el mismo set de hiperparametros.
"""

import difflib
import json
from datetime import datetime

import joblib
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
print(f"\n[{ts}]  Iniciando script (Poisson)...")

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

# Ratings de EA Sports FC 2026 (ataque/medio/defensa por seleccion).
# Son valores ACTUALES (no hay historico por fecha): se aplica el mismo rating
# a todos los partidos de cada equipo. Los equipos sin rating quedan en NaN
# (LightGBM maneja NaN de forma nativa, no hace falta imputar).
ratings = pd.read_csv("fc26_ratings.csv")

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


def add_fc_ratings(df, side):
    """Agrega los ratings FC26 (att/mid/def/ovr) del equipo 'side' (home/away)."""
    col = f"{side}_team"
    r = ratings.rename(columns={
        "team": col,
        "att": f"{side}_att", "mid": f"{side}_mid",
        "def": f"{side}_def", "ovr": f"{side}_ovr",
    })
    return df.merge(r, on=col, how="left")


df = add_fc_ratings(df, "home")
df = add_fc_ratings(df, "away")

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

# Ratings FC26: ataque/medio/defensa/overall + diferencias de matchup
# (ataque propio vs defensa rival). Se permiten NaN -> LightGBM los maneja.
df["att_vs_def_home"] = df["home_att"] - df["away_def"]   # ataque local vs def visitante
df["att_vs_def_away"] = df["away_att"] - df["home_def"]   # ataque visitante vs def local

RATING_FEATS = [
    "home_att", "home_mid", "home_def", "home_ovr",
    "away_att", "away_mid", "away_def", "away_ovr",
    "att_vs_def_home", "att_vs_def_away",
]

features = [
    "home_rank", "away_rank", "rank_diff",
    "home_points", "away_points",
    "home_gf_form", "home_ga_form",
    "away_gf_form", "away_ga_form",
    "home_opp_rank_form", "away_opp_rank_form",   # contra quien (fuerza rivales)
    "h2h_diff", "h2h_n",                          # head-to-head
    "neutral", "is_friendly",
] + RATING_FEATS
TARGETS = ["home_score", "away_score"]
# Solo exigimos que esten las features "siempre disponibles"; los ratings FC26
# pueden faltar (equipos no incluidos) y se dejan en NaN para no perder partidos.
required = [f for f in features if f not in RATING_FEATS]
data = df.dropna(subset=required).reset_index(drop=True)

X = data[features]
y = data[TARGETS]

# ---------------------------------------------------------------------------
# 4) Split temporal (holdout para la evaluacion final)
# ---------------------------------------------------------------------------
split = int(len(data) * 0.7)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
print(f"Partidos usables (con ranking FIFA): {len(data)}  |  train {len(X_train)}  test {len(X_test)}")

# Parametros fijos (no se optimizan). Igual que el script de regresion pero
# con objective/metric = poisson (predice la media de un conteo >= 0).
EARLY_STOPPING = 400
FIXED = {
    "objective": "poisson",         # goles = conteo; predice la media (lambda)
    "metric": "poisson",            # deviance de Poisson para el early stopping
    "first_metric_only": True,
    "boost_from_average": True,
    "feature_pre_filter": False,
    "force_row_wise": True,         # evita el warning
    "max_bin": 31,
    "n_estimators": 9999,           # num_iterations grande; lo corta el early stopping
    "random_state": 250007,         # tu seed
    "n_jobs": -1,
    "verbose": -1,                  # tu verbosity = -100
}

# ---------------------------------------------------------------------------
# 5) Optimizacion de hiperparametros con Optuna + CV temporal
# ---------------------------------------------------------------------------
N_TRIALS = 307                              # total acumulado entre ejecuciones
N_SPLITS = 5
# v2: estudio nuevo tras agregar las features de ratings FC26 (att/mid/def/ovr).
# Se re-optimiza desde cero sobre el set completo. El estudio viejo
# (optuna_lgbm_poisson.db) queda intacto como backup.
STUDY_NAME = "lgbm_poisson_fifa_v2"
STORAGE = "sqlite:///optuna_lgbm_poisson_v2.db"   # base nueva (no pisa la v1)
CHECKPOINT = "best_params_poisson.json"        # snapshot legible del mejor resultado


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
            # seguimos midiendo MAE en goles para que sea comparable con el otro script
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

mae_home = mean_absolute_error(y_test["home_score"], pred["home_score"])
mae_away = mean_absolute_error(y_test["away_score"], pred["away_score"])
print(f"\nMAE goles local:     {mae_home:.3f}")
print(f"MAE goles visitante: {mae_away:.3f}")

outcome = lambda h, a: np.sign(np.asarray(h) - np.asarray(a))
real = outcome(y_test["home_score"], y_test["away_score"])
guess = outcome(np.round(pred["home_score"]), np.round(pred["away_score"]))
acierto_1x2 = (real == guess).mean()
print(f"Acierto del resultado (1X2): {acierto_1x2:.1%}")

print("\nImportancia de cada feature (modelo home_score):")
for f, imp in sorted(zip(features, eval_models["home_score"].feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:16s} {imp}")

# Guardar metricas de evaluacion del LightGBM
with open("metricas_poisson.json", "w") as fh:
    json.dump({
        "mae_cv": round(float(study.best_value), 4),
        "mae_holdout_home": round(float(mae_home), 4),
        "mae_holdout_away": round(float(mae_away), 4),
        "acierto_1x2_holdout": round(float(acierto_1x2), 4),
        "n_test": int(len(y_test)),
        "n_estimators": final_iters,
        "best_params": best_params,
    }, fh, indent=2)

# Guardar importancia de features de ambos modelos en CSV
imp_df = pd.DataFrame({
    "feature": features,
    "importancia_home": eval_models["home_score"].feature_importances_,
    "importancia_away": eval_models["away_score"].feature_importances_,
}).sort_values("importancia_home", ascending=False)
imp_df.to_csv("importancia_features_poisson.csv", index=False)
print("Metricas en metricas_poisson.json | importancias en importancia_features_poisson.csv")

# ---------------------------------------------------------------------------
# 6b) Modelos FINALES: reentrenados con el 100% de los datos para predecir
# ---------------------------------------------------------------------------
final_models = {t: LGBMRegressor(**best_params).fit(X, y[t]) for t in TARGETS}

# Persistir modelos + hiperparametros para predecir sin re-optimizar
joblib.dump(final_models, "modelos_poisson.pkl")
with open("best_params_poisson.json", "w") as fh:
    json.dump({"best_value_mae_cv": round(study.best_value, 4),
               "n_estimators": final_iters,
               "best_params": best_params}, fh, indent=2)
print("Modelos guardados en modelos_poisson.pkl | hiperparametros en best_params_poisson.json")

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

    def fc_rating(team):
        """Ratings FC26 (att, mid, def, ovr) del equipo, o NaN si no esta."""
        r = ratings[ratings["team"] == team]
        if r.empty:
            return (np.nan, np.nan, np.nan, np.nan)
        r = r.iloc[0]
        return (float(r["att"]), float(r["mid"]), float(r["def"]), float(r["ovr"]))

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
    h_att, h_mid, h_def, h_ovr = fc_rating(home_team)
    a_att, a_mid, a_def, a_ovr = fc_rating(away_team)
    x = pd.DataFrame([{
        "home_rank": hr[0], "away_rank": ar[0], "rank_diff": ar[0] - hr[0],
        "home_points": hr[1], "away_points": ar[1],
        "home_gf_form": hf[0], "home_ga_form": hf[1],
        "away_gf_form": af[0], "away_ga_form": af[1],
        "home_opp_rank_form": hf[2], "away_opp_rank_form": af[2],
        "h2h_diff": h2h_diff, "h2h_n": h2h_n,
        "neutral": neutral, "is_friendly": is_friendly,
        "home_att": h_att, "home_mid": h_mid, "home_def": h_def, "home_ovr": h_ovr,
        "away_att": a_att, "away_mid": a_mid, "away_def": a_def, "away_ovr": a_ovr,
        "att_vs_def_home": h_att - a_def, "att_vs_def_away": a_att - h_def,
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

    Aca lambda ES la media que predice el modelo Poisson -> estadisticamente coherente.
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

    # Fila para exportar a CSV
    ti, tj = np.unravel_index(top[0], M.shape)
    fila = {
        "home_team": home_team, "away_team": away_team, "neutral": neutral,
        "xg_home": round(lam_h, 3), "xg_away": round(lam_a, 3),
        "p_local": round(float(p_local), 4),
        "p_empate": round(float(p_empate), 4),
        "p_visita": round(float(p_visita), 4),
        "marcador_top": f"{ti}-{tj}", "p_marcador_top": round(float(M[ti, tj]), 4),
    }
    for k in ks:
        fila[f"ph{k}"] = round(float(p_home[k]), 4)   # P(local meta k goles)
        fila[f"pa{k}"] = round(float(p_away[k]), 4)   # P(visita meta k goles)
    return fila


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
for home, away, n in PARTIDOS:
    predecir(home, away, neutral=n)

# ---------------------------------------------------------------------------
# 9) Probabilidades por marcador (Poisson) + exportar a CSV
# ---------------------------------------------------------------------------
print("\n=== Probabilidades por cantidad de goles (Poisson) ===")
filas = []
for home, away, n in PARTIDOS:
    fila = predecir_prob(home, away, neutral=n)
    if fila is not None:
        filas.append(fila)

CSV_OUT = "predicciones_mundial2026_v2.csv"
pd.DataFrame(filas).to_csv(CSV_OUT, index=False)
print(f"\nGuardadas {len(filas)} predicciones en {CSV_OUT}")
