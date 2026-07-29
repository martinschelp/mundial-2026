"""
Random Forest para predecir home_score y away_score de partidos de futbol.

Idea clave: NO se puede predecir el marcador usando el marcador. Hay que usar
features que se conocen ANTES del partido -> la "forma" reciente de cada equipo
(promedio de goles a favor/en contra en sus ultimos N partidos), calculada solo
con partidos anteriores para evitar data leakage.
"""

import difflib

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

# ---------------------------------------------------------------------------
# 1) Cargar y limpiar
# ---------------------------------------------------------------------------
df = pd.read_csv("results.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.dropna(subset=["home_score", "away_score"])      # partidos sin marcador
df = df.sort_values("date").reset_index(drop=True)
df = df[df["date"] >= "2020-01-01"].copy()              # partidos muy viejos no aportan
df["match_id"] = df.index                                 # id unico por partido


# ---------------------------------------------------------------------------
# 2) Features de "forma reciente" (sin leakage)
#    Convertimos cada partido en 2 filas (una por equipo) para poder calcular
#    el historial de cada equipo cronologicamente.
# ---------------------------------------------------------------------------
home = df[["match_id", "date", "home_team", "home_score", "away_score"]].copy()
home.columns = ["match_id", "date", "team", "gf", "ga"]   # gf=goles a favor, ga=en contra
home["side"] = "home"

away = df[["match_id", "date", "away_team", "away_score", "home_score"]].copy()
away.columns = ["match_id", "date", "team", "gf", "ga"]
away["side"] = "away"

long = pd.concat([home, away]).sort_values(["team", "date"])

# Promedio movil de los ultimos 10 partidos del equipo, SHIFTEADO 1 partido
# (shift(1) => el partido actual NO entra en su propio promedio = sin leakage)
WINDOW = 10
g = long.groupby("team", group_keys=False)
long["gf_form"] = g["gf"].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())
long["ga_form"] = g["ga"].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=3).mean())

# Volvemos a juntar la forma del local y del visitante en cada partido
home_form = long[long["side"] == "home"][["match_id", "gf_form", "ga_form"]]
home_form.columns = ["match_id", "home_gf_form", "home_ga_form"]
away_form = long[long["side"] == "away"][["match_id", "gf_form", "ga_form"]]
away_form.columns = ["match_id", "away_gf_form", "away_ga_form"]

df = df.merge(home_form, on="match_id").merge(away_form, on="match_id")

# ---------------------------------------------------------------------------
# 3) Mas features simples
# ---------------------------------------------------------------------------
df["neutral"] = df["neutral"].astype(int)
df["is_friendly"] = (df["tournament"] == "Friendly").astype(int)

# Nos quedamos con partidos que ya tienen historial suficiente
features = [
    "home_gf_form", "home_ga_form",
    "away_gf_form", "away_ga_form",
    "neutral", "is_friendly",
]
data = df.dropna(subset=features).reset_index(drop=True)

X = data[features]
y = data[["home_score", "away_score"]]   # multi-salida: 2 columnas a la vez

# ---------------------------------------------------------------------------
# 4) Split temporal (entrenar con el pasado, testear con lo mas reciente)
# ---------------------------------------------------------------------------
#quiero entrenar 50%/50% aleatorio, no temporal
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(f"Partidos usables: {len(data)}  |  train: {len(X_train)}  test: {len(X_test)}")

# ---------------------------------------------------------------------------
# 5) Entrenar Random Forest (multi-salida nativa)
# ---------------------------------------------------------------------------
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=5,
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# 6) Evaluar
# ---------------------------------------------------------------------------
pred = model.predict(X_test)

mae_home = mean_absolute_error(y_test["home_score"], pred[:, 0])
mae_away = mean_absolute_error(y_test["away_score"], pred[:, 1])
print(f"\nMAE goles local:     {mae_home:.3f}")
print(f"MAE goles visitante: {mae_away:.3f}")

# Metrica mas util: acerto el resultado (Gano local / Empate / Gano visitante)?
def outcome(h, a):
    return np.sign(np.asarray(h) - np.asarray(a))   # 1 local, 0 empate, -1 visitante

real = outcome(y_test["home_score"], y_test["away_score"])
guess = outcome(np.round(pred[:, 0]), np.round(pred[:, 1]))
print(f"Acierto del resultado (1X2): {(real == guess).mean():.1%}")

print("\nImportancia de cada feature:")
for f, imp in sorted(zip(features, model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {f:16s} {imp:.3f}")


# ---------------------------------------------------------------------------
# 7) Predecir un partido nuevo (ejemplo)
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


def predecir(home_team, away_team, neutral=0, is_friendly=0):
    """Predice el marcador usando la forma mas reciente de cada equipo."""
    home_team = resolver_nombre(home_team)
    away_team = resolver_nombre(away_team)
    if home_team is None or away_team is None:
        return

    def ultima_forma(team, col_gf, col_ga):
        h = long[(long["team"] == team)].sort_values("date").tail(1)
        if h.empty or h[["gf_form", "ga_form"]].isna().any(axis=None):
            return None
        return float(h["gf_form"].iloc[0]), float(h["ga_form"].iloc[0])

    hf = ultima_forma(home_team, "home_gf_form", "home_ga_form")
    af = ultima_forma(away_team, "away_gf_form", "away_ga_form")
    if hf is None or af is None:
        print(f"Sin datos suficientes para {home_team} o {away_team}")
        return
    x = pd.DataFrame([{
        "home_gf_form": hf[0], "home_ga_form": hf[1],
        "away_gf_form": af[0], "away_ga_form": af[1],
        "neutral": neutral, "is_friendly": is_friendly,
    }])[features]
    p = model.predict(x)[0]
    print(f"{home_team} {p[0]:.1f} - {p[1]:.1f} {away_team}")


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

