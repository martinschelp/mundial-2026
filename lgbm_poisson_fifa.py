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

Claves metodologicas:
- Forma reciente con shift(1) -> sin data leakage.
- Elo (eloratings.net) reconstruido partido a partido -> rating pre-partido.
- Split temporal para la evaluacion final (holdout).
- Optimizacion con TimeSeriesSplit (CV temporal) -> la busqueda no ve el futuro.
- 2 modelos (home_score y away_score) con el mismo set de hiperparametros.
- Ensemble multi-semilla: cada modelo se promedia sobre N_SEEDS random_state
  para reducir la varianza de la prediccion.
"""

import difflib
import hashlib
import json
import os
import sys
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

# Modo "solo predecir": `python lgbm_poisson_fifa.py --predict` carga los modelos
# guardados (modelos_poisson.pkl) en vez de tunear/reentrenar el semillerio.
# Igual recalcula features (Elo/forma al dia) -> predice rapido (~segundos).
PREDICT_ONLY = "--predict" in sys.argv

# ---------------------------------------------------------------------------
# 1) Cargar datos
# ---------------------------------------------------------------------------
df = pd.read_csv("results.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.dropna(subset=["home_score", "away_score"])
df = df.sort_values("date").reset_index(drop=True)

# ---------------------------------------------------------------------------
# 1b) Elo (World Football Elo Ratings, metodologia de eloratings.net)
#     No existe un historico descargable: eloratings.net solo publica el rating
#     ACTUAL. Lo reconstruimos nosotros recorriendo los partidos en orden
#     cronologico -> cada partido recibe el rating PREVIO de cada equipo (sin
#     leakage) y la "antiguedad" del rating (dias desde su ultimo partido).
#     Se calcula sobre TODO el historial (desde 1872) para que los ratings
#     lleguen "calientes" al filtro de 2000.
#
#     Formula:  R_new = R_old + K * (W - We)
#       We_home = 1 / (10^(-dr/400) + 1),  dr = R_home + ventaja_local - R_away
#       W = 1 (gana) / 0.5 (empata) / 0 (pierde)
#       K = K0(torneo) * G(diferencia de goles)
# ---------------------------------------------------------------------------
ELO_INIT = 1500.0      # rating inicial de todo equipo nuevo
ELO_HOME_ADV = 100.0   # ventaja de jugar de local (no se aplica en cancha neutral)


def _elo_k0(tournament):
    """Peso del partido segun importancia del torneo (escala de eloratings.net)."""
    t = str(tournament).lower()
    if t == "friendly":
        return 20.0
    if "world cup" in t and "qualif" not in t:        # fase final del Mundial
        return 60.0
    if "qualif" in t:                                 # eliminatorias (mundial/continental)
        return 40.0
    majors = ("uefa euro", "copa américa", "copa america", "african cup",
              "afc asian cup", "gold cup", "confederations", "nations league",
              "concacaf championship", "oceania nations")
    if any(m in t for m in majors):                   # campeonatos continentales / Confed
        return 50.0
    return 30.0                                       # resto de torneos


def _elo_g(goal_diff):
    """Multiplicador por diferencia de goles (mas goleada -> mayor ajuste)."""
    n = abs(goal_diff)
    if n <= 1:
        return 1.0
    if n == 2:
        return 1.5
    return (11.0 + n) / 8.0


elo_now = {}          # ultimo rating conocido de cada equipo
elo_last_date = {}    # fecha del ultimo partido de cada equipo (para la antiguedad)
_hp, _ap, _ah, _aa = [], [], [], []   # pre-ratings y antiguedades (home/away)
for row in df.itertuples(index=False):
    h, a = row.home_team, row.away_team
    rh = elo_now.get(h, ELO_INIT)
    ra = elo_now.get(a, ELO_INIT)
    # antiguedad del rating = dias desde la ultima actualizacion (NaN si debuta)
    age_h = (row.date - elo_last_date[h]).days if h in elo_last_date else np.nan
    age_a = (row.date - elo_last_date[a]).days if a in elo_last_date else np.nan
    _hp.append(rh); _ap.append(ra); _ah.append(age_h); _aa.append(age_a)
    # actualizacion post-partido (suma cero: lo que gana uno lo pierde el otro)
    neutral = str(row.neutral).strip().upper() == "TRUE"
    dr = rh + (0.0 if neutral else ELO_HOME_ADV) - ra
    we_home = 1.0 / (10.0 ** (-dr / 400.0) + 1.0)
    gd = row.home_score - row.away_score
    w_home = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0)
    k = _elo_k0(row.tournament) * _elo_g(gd)
    delta = k * (w_home - we_home)
    elo_now[h] = rh + delta
    elo_now[a] = ra - delta
    elo_last_date[h] = row.date
    elo_last_date[a] = row.date

df["home_rating_pre_match"] = _hp     # Elo del local antes del pitido inicial
df["away_rating_pre_match"] = _ap     # Elo del visitante antes del pitido inicial
df["rating_diff"] = df["home_rating_pre_match"] - df["away_rating_pre_match"]
df["rating_age_days_home"] = _ah      # que tan viejo es el rating del local
df["rating_age_days_away"] = _aa      # que tan viejo es el rating del visitante

df = df.query("date >= '2000-01-01'")  # partidos desde 2000
df["match_id"] = df.index

# Ratings EA FIFA/FC por AÑO (panel historico scrapeado de fifaindex, 2010-2026).
# A cada partido se le aplica el rating del equipo VIGENTE EN EL AÑO del partido
# (no el de fc26 para todo). Los años fuera de 2010-2026 se clampean al borde
# (un partido de 2007 usa el rating 2010; uno futuro, el de 2026). Equipos sin
# panel -> NaN (LightGBM lo maneja). Cobertura: ~20 equipos con historia real,
# el resto interpolado/backfilleado (ver fifaindex_history_panel.csv col 'real').
ratings = pd.read_csv("fifaindex_history_panel.csv")   # team, year, att, mid, def, ovr, real
PANEL_YMIN, PANEL_YMAX = int(ratings["year"].min()), int(ratings["year"].max())

# Nota: ya NO usamos el ranking FIFA. El Elo reconstruido (seccion 1b) mide la
# fuerza del equipo y duplicaba al rank FIFA; la "fuerza de rivales recientes"
# tambien se mide ahora con el Elo del rival (seccion 2), no con el rank FIFA.


def add_fc_ratings(df, side):
    """Agrega los ratings (att/mid/def/ovr) del equipo 'side' segun el AÑO del partido."""
    col = f"{side}_team"
    d = df[["match_id", col, "date"]].copy()
    d["ryear"] = d["date"].dt.year.clip(PANEL_YMIN, PANEL_YMAX)
    r = ratings.rename(columns={
        "team": col, "year": "ryear",
        "att": f"{side}_att", "mid": f"{side}_mid",
        "def": f"{side}_def", "ovr": f"{side}_ovr",
    })[[col, "ryear", f"{side}_att", f"{side}_mid", f"{side}_def", f"{side}_ovr"]]
    d = d.merge(r, on=[col, "ryear"], how="left")
    return df.merge(d[["match_id", f"{side}_att", f"{side}_mid", f"{side}_def", f"{side}_ovr"]], on="match_id")


df = add_fc_ratings(df, "home")
df = add_fc_ratings(df, "away")

# ---------------------------------------------------------------------------
# 2) Forma reciente + "contra quien" (sin leakage)
#    opp_elo = Elo pre-partido del rival enfrentado en cada partido de la ventana
#    (reemplaza al ranking FIFA: misma idea de "fuerza de calendario", ahora con Elo).
# ---------------------------------------------------------------------------
home = df[["match_id", "date", "home_team", "home_score", "away_score", "away_rating_pre_match"]].copy()
home.columns = ["match_id", "date", "team", "gf", "ga", "opp_elo"]
home["side"] = "home"
away = df[["match_id", "date", "away_team", "away_score", "home_score", "home_rating_pre_match"]].copy()
away.columns = ["match_id", "date", "team", "gf", "ga", "opp_elo"]
away["side"] = "away"
long = pd.concat([home, away]).sort_values(["team", "date"])

WINDOW = 10
g = long.groupby("team", group_keys=False)
long["gf_form"] = g["gf"].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())
long["ga_form"] = g["ga"].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())
# fuerza de los rivales recientes: Elo promedio de los ultimos rivales
long["opp_elo_form"] = g["opp_elo"].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())

cols_form = ["gf_form", "ga_form", "opp_elo_form"]
hf = long[long.side == "home"][["match_id"] + cols_form]
hf.columns = ["match_id", "home_gf_form", "home_ga_form", "home_opp_elo_form"]
af = long[long.side == "away"][["match_id"] + cols_form]
af.columns = ["match_id", "away_gf_form", "away_ga_form", "away_opp_elo_form"]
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

# Ratings FC26: ataque/medio/defensa/overall + diferencias de matchup
# (ataque propio vs defensa rival). Se permiten NaN -> LightGBM los maneja.
df["att_vs_def_home"] = df["home_att"] - df["away_def"]   # ataque local vs def visitante
df["att_vs_def_away"] = df["away_att"] - df["home_def"]   # ataque visitante vs def local

RATING_FEATS = [
    "home_att", "home_mid", "home_def", "home_ovr",
    "away_att", "away_mid", "away_def", "away_ovr",
    "att_vs_def_home", "att_vs_def_away",
]

# Features de Elo (eloratings.net) reconstruido en la seccion 1b.
ELO_FEATS = [
    "home_rating_pre_match", "away_rating_pre_match", "rating_diff",
    "rating_age_days_home", "rating_age_days_away",
]

features = [
    "home_gf_form", "home_ga_form",
    "away_gf_form", "away_ga_form",
    "home_opp_elo_form", "away_opp_elo_form",     # contra quien (fuerza rivales, via Elo)
    "h2h_diff", "h2h_n",                          # head-to-head
    "neutral", "is_friendly",
] + ELO_FEATS + RATING_FEATS
TARGETS = ["home_score", "away_score"]
# Solo exigimos que esten las features "siempre disponibles". Se permiten NaN en:
#  - ratings FC26 (equipos no incluidos),
#  - antiguedad de Elo (NaN solo en el debut de un equipo; LightGBM maneja NaN).
NULLABLE = RATING_FEATS + ["rating_age_days_home", "rating_age_days_away"]
required = [f for f in features if f not in NULLABLE]
data = df.dropna(subset=required).reset_index(drop=True)

X = data[features]
y = data[TARGETS]

# ---------------------------------------------------------------------------
# 4) Split temporal (holdout para la evaluacion final)
# ---------------------------------------------------------------------------
split = int(len(data) * 0.7)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
print(f"Partidos usables (con forma reciente): {len(data)}  |  train {len(X_train)}  test {len(X_test)}")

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
N_TRIALS = 500                              # total acumulado entre ejecuciones
N_SPLITS = 5
# Persistencia del estudio: estudio EN MEMORIA (lecturas rapidas para el sampler)
# que se vuelca a disco con joblib cada PERSIST_EVERY trials. Asi no escribimos a
# disco trial por trial (lo que con SQLite, ademas, relee todo y enlentece el tuning).
# Contra: si se corta, se pierden hasta PERSIST_EVERY trials (no todos).
STUDY_PKL = "optuna_lgbm_poisson_v4.pkl"       # snapshot del estudio (resumible)
STORAGE_SQLITE_VIEJO = "sqlite:///optuna_lgbm_poisson_v4.db"  # solo para migrar 1 vez
STUDY_NAME = "lgbm_poisson_fifa_v4"
PERSIST_EVERY = 10                             # guardar el estudio cada N trials
CHECKPOINT = "best_params_poisson.json"        # JSON del MEJOR trial (al final)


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
    """Imprime cada trial; cada PERSIST_EVERY guarda el estudio a disco (joblib).
    El estudio vive en memoria (rapido); el dump periodico permite retomar."""
    mejor = "  <-- mejor" if trial.number == study.best_trial.number else ""
    params = "  ".join(
        f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
        for k, v in trial.params.items()
    )
    it = trial.user_attrs.get("best_iter", "?")
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}]  trial {trial.number:3d}  MAE={trial.value:.4f}  iters~{it}{mejor}")
    print(f"                       {params}")

    n_done = len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)))
    if n_done % PERSIST_EVERY == 0:
        joblib.dump(study, STUDY_PKL)
        print(f"         [guardado estudio: {n_done} trials -> {STUDY_PKL} | mejor MAE {study.best_value:.4f}]")


# Estudio EN MEMORIA + dump a disco cada PERSIST_EVERY trials (callback). Para
# retomar: si existe el .pkl lo cargo; si no, migro UNA vez los trials del .db viejo.
print(f"\nOptimizando hiperparametros (objetivo {N_TRIALS} trials, CV temporal {N_SPLITS} folds)...")
if os.path.exists(STUDY_PKL):
    study = joblib.load(STUDY_PKL)
    print(f"Estudio cargado de {STUDY_PKL}")
else:
    study = optuna.create_study(direction="minimize")
    if os.path.exists("optuna_lgbm_poisson_v4.db"):   # migracion unica desde SQLite
        viejo = optuna.load_study(study_name=STUDY_NAME, storage=STORAGE_SQLITE_VIEJO)
        study.add_trials(viejo.get_trials(deepcopy=False))
        print(f"Migrados {len(study.trials)} trials del SQLite viejo a memoria.")
    joblib.dump(study, STUDY_PKL)   # persisto ya el .pkl (no re-migrar la proxima)

ya_hechos = len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)))
restantes = max(0, N_TRIALS - ya_hechos)
if ya_hechos:
    print(f"Estudio existente: {ya_hechos} trials ya completados, faltan {restantes}.")
if restantes:
    study.optimize(objective, n_trials=restantes, callbacks=[log_trial])
    joblib.dump(study, STUDY_PKL)   # dump final (por si el ultimo bloque no cae en multiplo)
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

# JSON del MEJOR trial: se escribe UNA sola vez, recien terminados todos los
# trials (no cada 10). El dump periodico del estudio (.pkl) es lo que permite
# retomar; este JSON es solo el snapshot legible del mejor resultado.
if not PREDICT_ONLY:
    with open(CHECKPOINT, "w") as fh:
        json.dump({"n_trials": ya_hechos + restantes,
                   "best_value_mae_cv": round(float(study.best_value), 4),
                   "n_estimators": final_iters,
                   "best_params": best_params}, fh, indent=2)
    print(f"Mejor trial -> {CHECKPOINT}")

# ---------------------------------------------------------------------------
# 5b) Semillerio (seed ensemble), estilo dmeyf
#     En vez de un solo modelo, entrenamos N_SEEDS modelos con los MISMOS
#     hiperparametros pero distinta semilla y promediamos las predicciones
#     (la lambda de Poisson). Reduce la varianza del random_state -> resultado
#     mas estable y menos dependiente de la suerte de una sola corrida.
#
#     Las semillas se eligen como primos al azar entre 100k y 1M, muestreados
#     de forma reproducible a partir de una "semilla primigenia" fija
#     (mismo criterio que el workflow de referencia: 60 semillas).
# ---------------------------------------------------------------------------
SEMILLA_PRIMIGENIA = 250007
N_SEEDS = 200


def _primos(lo, hi):
    """Criba de Eratostenes -> array de primos en [lo, hi]."""
    sieve = np.ones(hi + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(hi ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    pr = np.nonzero(sieve)[0]
    return pr[(pr >= lo) & (pr <= hi)]


_rng = np.random.default_rng(SEMILLA_PRIMIGENIA)
SEEDS = [int(s) for s in _rng.choice(_primos(100_000, 1_000_000), size=N_SEEDS, replace=False)]


MODELS_DIR = "modelos"   # checkpoints por semilla (semillerio resumible)


def _fingerprint(Xtr, ytr):
    """Hash corto de (hiperparametros + datos + target). Si algo cambia, cambia
    el fingerprint -> el cache de modelos no se reusa por error entre configs."""
    h = hashlib.md5()
    h.update(json.dumps(best_params, sort_keys=True, default=str).encode())
    h.update(pd.util.hash_pandas_object(Xtr, index=True).values.tobytes())
    h.update(pd.util.hash_pandas_object(ytr, index=True).values.tobytes())
    return h.hexdigest()[:12]


def fit_ensemble(Xtr, ytr, label=""):
    """Entrena un LGBMRegressor por semilla (mismos hiperparametros).

    Resumible (estilo dmeyf): cada modelo se guarda apenas se entrena y se
    saltea si ya existe en disco. El fingerprint en el nombre garantiza que solo
    se reusan modelos de EXACTAMENTE la misma config (params + datos + target).
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    tag = _fingerprint(Xtr, ytr)
    models, n_cache = [], 0
    for s in SEEDS:
        path = os.path.join(MODELS_DIR, f"{label}_{tag}_s{s}.pkl")
        if os.path.exists(path):
            models.append(joblib.load(path))
            n_cache += 1
        else:
            m = LGBMRegressor(**{**best_params, "random_state": s}).fit(Xtr, ytr)
            joblib.dump(m, path)
            models.append(m)
    print(f"  [{label}: {n_cache}/{N_SEEDS} de cache, {N_SEEDS - n_cache} entrenadas]")
    return models


def predict_ens(models, Xq):
    """Promedia las predicciones de un ensemble de modelos (lambda Poisson media)."""
    return np.mean([m.predict(Xq) for m in models], axis=0)


def signo_1x2_matriz(lam_h, lam_a, max_goles=10):
    """Resultado mas probable via matriz de Poisson (igual criterio que predecir_prob):
    +1 local, 0 empate, -1 visita. Vectoriza sobre arrays de lambdas."""
    ks = np.arange(max_goles + 1)
    lam_h, lam_a = np.asarray(lam_h, float), np.asarray(lam_a, float)
    res = np.empty(len(lam_h))
    for i in range(len(lam_h)):
        M = np.outer(poisson.pmf(ks, lam_h[i]), poisson.pmf(ks, lam_a[i]))
        pl, pe, pv = np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()
        res[i] = (1.0, 0.0, -1.0)[int(np.argmax([pl, pe, pv]))]
    return res


# ---------------------------------------------------------------------------
# 6) Modelos finales + evaluacion
#    Modo normal: entrena el semillerio (holdout + final) y guarda el .pkl.
#    Modo --predict: carga modelos_poisson.pkl (NO tunea ni reentrena) -> corre
#    en segundos; solo recalcula features con el Elo al dia y predice.
# ---------------------------------------------------------------------------
if PREDICT_ONLY:
    print("\n[--predict] Cargo modelos_poisson.pkl (sin tunear ni reentrenar el semillerio)...")
    final_models = joblib.load("modelos_poisson.pkl")
else:
    # --- 6a) Evaluar en el holdout (ensemble entrenado solo con train) ---
    print(f"\nEntrenando ensemble de {N_SEEDS} semillas para el holdout...")
    eval_models = {t: fit_ensemble(X_train, y_train[t], label=f"eval_{t}") for t in TARGETS}
    pred = {t: predict_ens(eval_models[t], X_test) for t in TARGETS}

    mae_home = mean_absolute_error(y_test["home_score"], pred["home_score"])
    mae_away = mean_absolute_error(y_test["away_score"], pred["away_score"])
    print(f"\nMAE goles local:     {mae_home:.3f}")
    print(f"MAE goles visitante: {mae_away:.3f}")

    # 1X2 por MATRIZ de probabilidades (argmax L/E/V), igual que predecir_prob.
    # Es la forma correcta y consistente con como se predice de verdad; el viejo
    # proxy round(lambda) subestimaba el acierto.
    real = np.sign(y_test["home_score"].values - y_test["away_score"].values)
    guess = signo_1x2_matriz(pred["home_score"], pred["away_score"])
    acierto_1x2 = (real == guess).mean()
    acierto_1x2_round = (real == np.sign(np.round(pred["home_score"]) - np.round(pred["away_score"]))).mean()
    print(f"Acierto 1X2 (matriz): {acierto_1x2:.1%}   |   (round, viejo proxy): {acierto_1x2_round:.1%}")

    # Acierto del MARCADOR EXACTO. Dos lecturas:
    #  - moda: marcador mas probable del modelo = floor(lambda) por lado (== marcador_top).
    #  - round: prediccion redondeada (mismo criterio que el 1X2 de arriba).
    yh, ya = y_test["home_score"].values, y_test["away_score"].values
    moda_h, moda_a = np.floor(pred["home_score"]).astype(int), np.floor(pred["away_score"]).astype(int)
    round_h, round_a = np.round(pred["home_score"]).astype(int), np.round(pred["away_score"]).astype(int)
    exacto_moda = ((moda_h == yh) & (moda_a == ya)).mean()
    exacto_round = ((round_h == yh) & (round_a == ya)).mean()
    print(f"Acierto marcador exacto (moda):  {exacto_moda:.1%}")
    print(f"Acierto marcador exacto (round): {exacto_round:.1%}")

    # Importancia promediada sobre las semillas del ensemble
    imp_home = np.mean([m.feature_importances_ for m in eval_models["home_score"]], axis=0)
    imp_away = np.mean([m.feature_importances_ for m in eval_models["away_score"]], axis=0)
    print(f"\nImportancia de cada feature (modelo home_score, promedio {N_SEEDS} semillas):")
    for f, imp in sorted(zip(features, imp_home), key=lambda x: -x[1]):
        print(f"  {f:16s} {imp:.0f}")

    # Guardar metricas de evaluacion del LightGBM
    with open("metricas_poisson.json", "w") as fh:
        json.dump({
            "mae_cv": round(float(study.best_value), 4),
            "mae_holdout_home": round(float(mae_home), 4),
            "mae_holdout_away": round(float(mae_away), 4),
            "acierto_1x2_holdout": round(float(acierto_1x2), 4),          # por matriz
            "acierto_1x2_round_holdout": round(float(acierto_1x2_round), 4),
            "acierto_exacto_moda_holdout": round(float(exacto_moda), 4),
            "acierto_exacto_round_holdout": round(float(exacto_round), 4),
            "n_test": int(len(y_test)),
            "n_estimators": final_iters,
            "n_seeds": N_SEEDS,
            "best_params": best_params,
        }, fh, indent=2)

    # Guardar importancia de features de ambos modelos en CSV
    imp_df = pd.DataFrame({
        "feature": features,
        "importancia_home": imp_home,
        "importancia_away": imp_away,
    }).sort_values("importancia_home", ascending=False)
    imp_df.to_csv("importancia_features_poisson.csv", index=False)
    print("Metricas en metricas_poisson.json | importancias en importancia_features_poisson.csv")

    # --- 6b) Modelos FINALES: ensemble reentrenado con el 100% de los datos ---
    print(f"Entrenando ensemble final de {N_SEEDS} semillas con el 100% de los datos...")
    final_models = {t: fit_ensemble(X, y[t], label=f"final_{t}") for t in TARGETS}

    # Persistir modelos para predecir sin re-optimizar (el best_params.json ya se
    # escribio al terminar el tuning, no hace falta de nuevo aca).
    joblib.dump(final_models, "modelos_poisson.pkl")
    print("Modelos guardados en modelos_poisson.pkl")

# ---------------------------------------------------------------------------
# 7) Predecir un partido nuevo
# ---------------------------------------------------------------------------
EQUIPOS = sorted(set(long["team"]))          # todos los nombres validos (en ingles)
# Fecha de referencia para la antiguedad del Elo al predecir (dias desde el
# ultimo partido de cada equipo hasta hoy).
AS_OF = pd.Timestamp(datetime.now().date())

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
        if h.empty or h[["gf_form", "ga_form", "opp_elo_form"]].isna().any(axis=None):
            return None
        return (float(h["gf_form"].iloc[0]), float(h["ga_form"].iloc[0]),
                float(h["opp_elo_form"].iloc[0]))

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
        """Ratings (att, mid, def, ovr) del equipo en el ultimo año del panel (2026)."""
        r = ratings[(ratings["team"] == team) & (ratings["year"] == PANEL_YMAX)]
        if r.empty:
            return (np.nan, np.nan, np.nan, np.nan)
        r = r.iloc[0]
        return (float(r["att"]), float(r["mid"]), float(r["def"]), float(r["ovr"]))

    def elo_actual(team):
        """Ultimo Elo conocido y antiguedad (dias desde su ultimo partido)."""
        r = elo_now.get(team, np.nan)
        age = (AS_OF - elo_last_date[team]).days if team in elo_last_date else np.nan
        return r, age

    hf = ultima_forma(home_team)
    af = ultima_forma(away_team)
    if hf is None or af is None:
        print(f"Sin datos suficientes para {home_team} o {away_team}")
        return None
    h2h_diff, h2h_n = h2h_actual(home_team, away_team)
    h_att, h_mid, h_def, h_ovr = fc_rating(home_team)
    a_att, a_mid, a_def, a_ovr = fc_rating(away_team)
    h_elo, h_age = elo_actual(home_team)
    a_elo, a_age = elo_actual(away_team)
    x = pd.DataFrame([{
        "home_rating_pre_match": h_elo, "away_rating_pre_match": a_elo,
        "rating_diff": h_elo - a_elo,
        "rating_age_days_home": h_age, "rating_age_days_away": a_age,
        "home_gf_form": hf[0], "home_ga_form": hf[1],
        "away_gf_form": af[0], "away_ga_form": af[1],
        "home_opp_elo_form": hf[2], "away_opp_elo_form": af[2],
        "h2h_diff": h2h_diff, "h2h_n": h2h_n,
        "neutral": neutral, "is_friendly": is_friendly,
        "home_att": h_att, "home_mid": h_mid, "home_def": h_def, "home_ovr": h_ovr,
        "away_att": a_att, "away_mid": a_mid, "away_def": a_def, "away_ovr": a_ovr,
        "att_vs_def_home": h_att - a_def, "att_vs_def_away": a_att - h_def,
    }])[features]
    return home_team, away_team, x


def predecir(home_team, away_team, neutral=0, is_friendly=0):
    """Predice el marcador (goles esperados) usando forma reciente + Elo."""
    fila = _fila_features(home_team, away_team, neutral, is_friendly)
    if fila is None:
        return
    home_team, away_team, x = fila
    ph = predict_ens(final_models["home_score"], x)[0]
    pa = predict_ens(final_models["away_score"], x)[0]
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
    lam_h = max(1e-6, float(predict_ens(final_models["home_score"], x)[0]))
    lam_a = max(1e-6, float(predict_ens(final_models["away_score"], x)[0]))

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
# 8) Final y 3er puesto del Mundial 2026 (18 jul - 19 jul)
#    Resultados de semis (ya cargados en results.csv):
#      France 0 - 2 Spain      (Arlington)  -> Spain a la final
#      England 1 - 2 Argentina (Atlanta)    -> Argentina a la final
#    Sedes neutrales -> todos neutral=1.
# ---------------------------------------------------------------------------
PARTIDOS = [
    ("France", "England", 1),      # 3er puesto - Hard Rock Stadium, Miami Gardens (18 jul)
    ("Spain", "Argentina", 1),     # Final      - MetLife Stadium, East Rutherford (19 jul)
]

print("\n=== Prediccion Final y 3er puesto del Mundial 2026 ===")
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

CSV_OUT = "predicciones_mundial2026_final.csv"
pd.DataFrame(filas).to_csv(CSV_OUT, index=False)
print(f"\nGuardadas {len(filas)} predicciones en {CSV_OUT}")
