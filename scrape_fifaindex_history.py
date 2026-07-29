"""
Scrapea fifaindex.com los ratings (OVR/ATT/MID/DEF) de cada seleccion (men)
para CADA version de EA FIFA/FC disponible (FIFA 05 -> FC 26).

- Pasa Cloudflare con cloudscraper.
- Version -> año: fifaYY=20YY, fc24/25/26=2024/25/26  (serie contigua 2005-2026).
- RESUMIBLE: escribe incremental en CSV y saltea (equipo,version) ya hechos.
- "Faltante" = HTTP!=200 o <4 badges -> no se escribe fila (lo suaviza el post-proceso).
"""
import csv
import os
import re
import time
from random import uniform

import cloudscraper

OUT = "fifaindex_history_raw.csv"
BADGE = re.compile(r'font-heading text-2xl font-extrabold[^"]*"[^>]*>(\d{2,3})</span>')

# version slug -> año.  Solo 2010+ (no usamos partidos mas viejos que eso).
VERSIONS = {f"fifa{y:02d}": 2000 + y for y in range(10, 24)}
VERSIONS.update({"fc24": 2024, "fc25": 2025, "fc26": 2026})

s = cloudscraper.create_scraper(browser={"browser": "chrome", "platform": "darwin", "mobile": False})


def get_team_paths():
    """Junta (nombre, path 'id-slug') de las selecciones men desde el listado."""
    teams = {}
    for pg in (1, 2):
        h = s.get(f"https://fifaindex.com/teams?category=men&page={pg}", timeout=45).text
        for path, name in re.findall(
            r'href="/teams/(\d+-[^"]+)"[^>]*>(?:<picture>.*?</picture>)?'
            r'<span class="truncate text-sm font-medium">([^<]+)</span>', h, re.S):
            teams[path] = name.strip()
        time.sleep(uniform(0.5, 1.0))
    return teams


def load_done():
    """(equipo, version) ya escritos, para resumir."""
    done = set()
    if os.path.exists(OUT):
        with open(OUT, newline="") as fh:
            for row in csv.DictReader(fh):
                done.add((row["team"], row["version"]))
    return done


def main():
    teams = get_team_paths()
    print(f"equipos: {len(teams)} | versiones: {len(VERSIONS)} | total requests ~{len(teams)*len(VERSIONS)}")
    done = load_done()
    new_file = not os.path.exists(OUT)
    fh = open(OUT, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=["team", "version", "year", "att", "mid", "def", "ovr"])
    if new_file:
        w.writeheader()

    for ti, (path, name) in enumerate(sorted(teams.items(), key=lambda kv: kv[1]), 1):
        hit = 0
        for v, year in VERSIONS.items():
            if (name, v) in done:
                hit += 1
                continue
            try:
                r = s.get(f"https://fifaindex.com/teams/{path}/{v}", timeout=30)
                if r.status_code == 200:
                    b = BADGE.findall(r.text)[:4]
                    if len(b) == 4:
                        ovr, att, mid, df = map(int, b)
                        w.writerow({"team": name, "version": v, "year": year,
                                    "att": att, "mid": mid, "def": df, "ovr": ovr})
                        hit += 1
            except Exception as e:
                print(f"  ERR {name}/{v}: {e}")
            time.sleep(uniform(0.35, 0.7))
        fh.flush()
        print(f"[{ti}/{len(teams)}] {name:24s} versiones con datos: {hit}/{len(VERSIONS)}")

    fh.close()
    print("FIN ->", OUT)


if __name__ == "__main__":
    main()
