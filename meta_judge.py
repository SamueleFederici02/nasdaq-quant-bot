"""
Modulo Meta-Judge: Giudice Finale LightGBM per Meta-Labeling & Dynamic Confidence Sizing.
Carica il modello addestrato su 24 mesi di dati storici (data/meta_model_lgbm.pkl) e stima
in tempo reale la probabilità P(win) di ciascun segnale candidato, modulando la size.
"""
import logging
import pickle
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("MetaJudge")

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "data" / "meta_model_lgbm.pkl"


class MetaJudge:
    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.model = None
        self.features = []
        self.categorical = []
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            logger.warning(f"[META-JUDGE] Modello non trovato in {self.model_path}. Fallback pass-through (1.0x).")
            return
        try:
            with open(self.model_path, "rb") as f:
                payload = pickle.load(f)
            self.model = payload["model"]
            self.features = payload["features"]
            self.categorical = payload.get("categorical", ["side", "cluster"])
            logger.info(f"[+] [META-JUDGE] Modello LightGBM caricato con successo da {self.model_path} ({len(self.features)} feature).")
        except Exception as e:
            logger.error(f"[-] [META-JUDGE] Errore caricamento modello LightGBM: {e}. Fallback pass-through.")
            self.model = None

    def evaluate(
        self,
        side: str,
        cluster: str,
        hour_ny: int,
        day_of_week: int,
        intraday_pct: float,
        dist_sma20_pct: float,
        dist_ema20_h_pct: float,
        atr_pct: float,
        extension_in_atr: float,
        dist_day_high_pct: float,
        dist_day_low_pct: float,
        rs_5d: float,
        quality_rs: float,
        qqq_intraday_pct: float,
        qqq_dist_ema20_pct: float,
        qqq_bounce_pct: float,
        tim_exp_ret_pct: float,
        tim_skew_ratio: float,
        tim_early_drop_pct: float,
        tim_early_spike_pct: float,
        tim_path_long: int,
        tim_path_short: int,
        stop_dist_pct: float,
        min_prob: float = 0.54,
        high_prob: float = 0.60,
    ) -> Dict[str, Any]:
        """Valuta il candidato trade e restituisce approved, prob e size_multiplier."""
        if self.model is None:
            return {"approved": True, "prob": 0.57, "size_multiplier": 1.0, "tier": "FALLBACK"}

        try:
            side_clean = side.lower()
            side_num = 1.0 if side_clean == "long" else -1.0

            row = {
                "hour_ny": int(hour_ny),
                "day_of_week": int(day_of_week),
                "intraday_pct": float(intraday_pct),
                "dist_sma20_pct": float(dist_sma20_pct),
                "dist_ema20_h_pct": float(dist_ema20_h_pct),
                "atr_pct": float(atr_pct),
                "extension_in_atr": float(extension_in_atr),
                "dist_day_high_pct": float(dist_day_high_pct),
                "dist_day_low_pct": float(dist_day_low_pct),
                "rs_5d": float(rs_5d),
                "quality_rs": float(quality_rs),
                "qqq_intraday_pct": float(qqq_intraday_pct),
                "qqq_dist_ema20_pct": float(qqq_dist_ema20_pct),
                "qqq_bounce_pct": float(qqq_bounce_pct),
                "tim_exp_ret_pct": float(tim_exp_ret_pct),
                "tim_skew_ratio": float(tim_skew_ratio),
                "tim_early_drop_pct": float(tim_early_drop_pct),
                "tim_early_spike_pct": float(tim_early_spike_pct),
                "tim_path_long": int(tim_path_long),
                "tim_path_short": int(tim_path_short),
                "stop_dist_pct": float(stop_dist_pct),
                "dir_intraday_align": float(intraday_pct) * side_num,
                "dir_qqq_align": float(qqq_intraday_pct) * side_num,
                "dir_sma20_align": float(dist_sma20_pct) * side_num,
                "dir_ema20_align": float(dist_ema20_h_pct) * side_num,
                "dir_rs_align": float(rs_5d) * side_num,
                "dir_tim_align": float(tim_exp_ret_pct) * side_num,
                "side": side_clean,
                "cluster": str(cluster),
            }

            df_in = pd.DataFrame([row])[self.features]
            for col in self.categorical:
                if col in df_in.columns:
                    df_in[col] = df_in[col].astype("category")

            prob = float(self.model.predict_proba(df_in)[0, 1])

            if prob < min_prob:
                return {"approved": False, "prob": round(prob, 4), "size_multiplier": 0.0, "tier": "REJECTED"}
            elif prob >= high_prob:
                return {"approved": True, "prob": round(prob, 4), "size_multiplier": 1.20, "tier": "HIGH_CONVICTION"}
            elif prob >= 0.57:
                return {"approved": True, "prob": round(prob, 4), "size_multiplier": 1.00, "tier": "STANDARD"}
            else:
                return {"approved": True, "prob": round(prob, 4), "size_multiplier": 0.75, "tier": "CAUTIOUS"}

        except Exception as e:
            logger.warning(f"[META-JUDGE] Errore inferenza: {e}. Fallback 1.0x.")
            return {"approved": True, "prob": 0.57, "size_multiplier": 1.0, "tier": "FALLBACK_ERR"}
