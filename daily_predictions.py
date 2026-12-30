#!/usr/bin/env python3
"""
Daily adapter for the existing NBA Machine Learning Sports Betting repo.
Uses the notebook's verified pipeline:
  main.get_json_data -> main.to_data_frame
  main.load_schedule
  main.create_todays_games_data
  XGBoost_Runner._predict_probs
Odds source: OddsPapi / FanDuel. No SBR scraper.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Compatibility required by the notebook's pickled calibrators.
class BoosterWrapper:
    _estimator_type = "classifier"

    def __init__(self, booster, num_class):
        self.booster = booster
        self.classes_ = np.arange(num_class)

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return self.booster.predict(xgb.DMatrix(X))


sys.modules["__main__"].BoosterWrapper = BoosterWrapper

import main
from src.Predict import XGBoost_Runner as runner


ODDS_BASE = "https://api.oddspapi.io/v4"
TOURNAMENT_ID = 132
SPORT_ID = 11
BOOKMAKER = "fanduel"


def api_get(path: str, params: dict):
    key = os.environ.get("ODDSPAPI_API_KEY")
    if not key:
        raise RuntimeError("Falta el secreto ODDSPAPI_API_KEY.")
    params = dict(params)
    params["apiKey"] = key
    response = requests.get(f"{ODDS_BASE}/{path}", params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def american_price(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def load_odds():
    odds_data = api_get("odds-by-tournaments", {
        "tournamentIds": TOURNAMENT_ID,
        "bookmaker": BOOKMAKER,
        "verbosity": 3,
    })
    catalog = api_get("markets", {"sportId": SPORT_ID})

    if isinstance(catalog, dict):
        catalog = catalog.get("data", [])

    catalog_map = {
        str(m["marketId"]): m
        for m in catalog if m.get("marketId") is not None
    }

    records = []

    for game in odds_data:
        name = f'{game["participant1Name"]} vs {game["participant2Name"]}'
        markets = game.get("bookmakerOdds", {}).get(BOOKMAKER, {}).get("markets", {})

        for mid, market in markets.items():
            info = catalog_map.get(str(mid), {})
            tipo = info.get("marketType")

            if tipo == "totals" and info.get("period") != "result":
                continue
            if tipo not in ("moneyline", "totals"):
                continue

            labels = {
                str(o["outcomeId"]): o["outcomeName"]
                for o in info.get("outcomes", [])
            }

            for oid, outcome in market.get("outcomes", {}).items():
                label = labels.get(str(oid))
                if label not in ("1", "2", "Over", "Under"):
                    continue

                for p in outcome.get("players", {}).values():
                    if not p.get("active") or not p.get("mainLine"):
                        continue

                    records.append({
                        "partido": name,
                        "mercado": tipo,
                        "linea": info.get("handicap") if tipo == "totals" else None,
                        "seleccion": label,
                        "momio": american_price(p.get("priceAmerican")),
                    })

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No se encontraron cuotas principales de FanDuel.")

    return odds_data, df


def make_odds_dict(fixtures, df):
    games, odds_dict = [], {}

    for f in fixtures:
        home = f["participant1Name"]
        away = f["participant2Name"]
        name = f"{home} vs {away}"
        rows = df[df["partido"] == name]

        ml = rows[rows["mercado"] == "moneyline"]
        totals = rows[rows["mercado"] == "totals"]

        h = ml[ml["seleccion"] == "1"]
        a = ml[ml["seleccion"] == "2"]
        lines = pd.to_numeric(totals["linea"], errors="coerce").dropna().unique()

        if len(h) != 1 or len(a) != 1 or len(lines) != 1:
            continue

        games.append((home, away))
        odds_dict[f"{home}:{away}"] = {
            home: {"money_line_odds": float(h.iloc[0]["momio"])},
            away: {"money_line_odds": float(a.iloc[0]["momio"])},
            "under_over_odds": float(lines[0]),
        }

    if not games:
        raise RuntimeError("No hay partidos con cuotas ML y Totales completas.")

    return games, odds_dict

def normalize_team_pair(game_name: str):
    parts = [p.strip() for p in game_name.split(" vs ")]
    if len(parts) != 2:
        raise ValueError(f"No puedo separar local/visitante en: {game_name!r}")
    return parts[0], parts[1]


def make_odds_dict(fixtures, df):
    fixture_names = [f.get("name") for f in fixtures if f.get("name")]
    games = [normalize_team_pair(name) for name in fixture_names]
    odds_dict = {}
    for home, away in games:
        name = f"{home} vs {away}"
        rows = df[df["partido"] == name]
        ml = rows[rows["mercado"] == "moneyline"].copy()
        totals = rows[rows["mercado"] == "totals"].copy()

        # The model pipeline expects outcome labels "1" (home) and "2" (away).
        home_row = ml[ml["seleccion"].str.strip() == "1"]
        away_row = ml[ml["seleccion"].str.strip() == "2"]
        total_lines = pd.to_numeric(totals["linea"], errors="coerce").dropna().unique()

        if len(home_row) != 1 or len(away_row) != 1 or len(total_lines) != 1:
            raise ValueError(
                f"Cuotas incompletas/ambiguas para {name}: "
                f"ML local={len(home_row)}, ML visitante={len(away_row)}, "
                f"líneas totales={len(total_lines)}"
            )
        odds_dict[f"{home}:{away}"] = {
            home: {"money_line_odds": float(home_row.iloc[0]["momio"])},
            away: {"money_line_odds": float(away_row.iloc[0]["momio"])},
            "under_over_odds": float(total_lines[0]),
        }
    return games, odds_dict


def load_models():
    # Patch only the loader's calibrator deserialization compatibility.
    def load_calibrator(model_path):
        path = model_path.with_name(f"{model_path.stem}_calibration.pkl")
        if not path.exists():
            raise FileNotFoundError(f"No existe calibrador: {path}")
        return joblib.load(path)

    runner._load_calibrator = load_calibrator
    runner.xgb_ml = None
    runner.xgb_uo = None
    runner.xgb_ml_calibrator = None
    runner.xgb_uo_calibrator = None
    runner._load_models()

    required = {
        "ML model": runner.xgb_ml,
        "ML calibrator": runner.xgb_ml_calibrator,
        "UO model": runner.xgb_uo,
        "UO calibrator": runner.xgb_uo_calibrator,
    }
    missing = [name for name, obj in required.items() if obj is None]
    if missing:
        raise RuntimeError("No cargaron estos componentes: " + ", ".join(missing))

def send_telegram(results):
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    chat_id = os.environ["TELEGRAM_CHAT_ID"]

    lines = ["🏀 NBA DAILY LAB — PREDICCIONES"]

    for r in results:
        lines.append(
            f'\n{r["Partido"]}\n'
            f'ML local: {r["ML local %"]}%\n'
            f'ML visitante: {r["ML visitante %"]}%\n'
            f'Total {r["Línea total"]}: '
            f'Under {r["Under %"]}% | Over {r["Over %"]}%'
        )

    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": "\n".join(lines)},
        timeout=30,
    )
    response.raise_for_status()

def run():
    fixtures, df_odds = load_odds()
    games, odds_dict = make_odds_dict(fixtures, df_odds)

    # Use the repository's own historical stats and schedule builders.
    stats_json = main.get_json_data(main.DATA_URL)
    df_stats = main.to_data_frame(stats_json)
    schedule_df = main.load_schedule()
    today = pd.Timestamp.now(tz="America/Mexico_City").tz_localize(None).normalize()

    data, totals_lines, frame_ml, home_odds, away_odds = (
        main.create_todays_games_data(games, df_stats, odds_dict, schedule_df, today)
    )
    if len(games) == 0 or len(data) == 0:
        raise RuntimeError("El constructor histórico no produjo partidos/datos.")
    if len(data) != len(games):
        raise RuntimeError(f"Desajuste: {len(games)} partidos y {len(data)} filas ML.")

    load_models()
    frame_uo = frame_ml.copy()
    frame_uo["OU"] = totals_lines

    ml_probs = runner._predict_probs(
        runner.xgb_ml, frame_ml.astype(float).values, runner.xgb_ml_calibrator
    )
    uo_probs = runner._predict_probs(
        runner.xgb_uo, frame_uo.astype(float).values, runner.xgb_uo_calibrator
    )

    if ml_probs.shape != (len(games), 2) or uo_probs.shape != (len(games), 3):
        raise RuntimeError(f"Dimensiones inesperadas: ML={ml_probs.shape}, UO={uo_probs.shape}")
    if not np.allclose(ml_probs.sum(axis=1), 1, atol=1e-5):
        raise RuntimeError("Las probabilidades ML no suman 1.")
    if not np.allclose(uo_probs.sum(axis=1), 1, atol=1e-5):
        raise RuntimeError("Las probabilidades O/U no suman 1.")

    results = []
    for i, (home, away) in enumerate(games):
        game_name = f"{home} vs {away}"
        rows = df_odds[df_odds["partido"] == game_name]
        ml = rows[rows["mercado"] == "moneyline"]
        ou = rows[rows["mercado"] == "totals"]
        results.append({
            "fecha_generacion": today.strftime("%Y-%m-%d"),
            "Partido": game_name,
            "ML local %": round(float(ml_probs[i, 1] * 100), 1),
            "ML visitante %": round(float(ml_probs[i, 0] * 100), 1),
            "Cuota local": float(ml.loc[ml["seleccion"].astype(str) == "1", "momio"].iloc[0]),
            "Cuota visitante": float(ml.loc[ml["seleccion"].astype(str) == "2", "momio"].iloc[0]),
            "Línea total": float(totals_lines[i]),
            "Under %": round(float(uo_probs[i, 0] * 100), 1),
            "Over %": round(float(uo_probs[i, 1] * 100), 1),
            "Push %": round(float(uo_probs[i, 2] * 100), 1),
            "Cuota Under": float(ou.loc[ou["seleccion"] == "Under", "momio"].iloc[0]),
            "Cuota Over": float(ou.loc[ou["seleccion"] == "Over", "momio"].iloc[0]),
        })

    out_dir = ROOT / "Data" / "Daily_System"
    out_dir.mkdir(parents=True, exist_ok=True)
    date_tag = today.strftime("%Y-%m-%d")
    out_csv = out_dir / f"predicciones_{date_tag}.csv"
    out_json = out_dir / f"predicciones_{date_tag}.json"
    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    out_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    send_telegram(results)
    print(df.to_string(index=False))
    print(f"\nGuardado: {out_csv}")
    print(f"Guardado: {out_json}")


if __name__ == "__main__":
    run()
