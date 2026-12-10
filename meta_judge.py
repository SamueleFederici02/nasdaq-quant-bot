"""
Modulo Meta-Judge: Giudice Finale LightGBM per Meta-Labeling & Dynamic Confidence Sizing.
Carica il modello addestrato su 24 mesi di dati storici (data/meta_model_lgbm.pkl) e stima
in tempo reale la probabilità P(win) di ciascun segnale candidato, modulando la size.
"""
import logging
import pickle
from pathlib import Path
from typing import Dict, Any, Optional

import pandas as pd

from features import add_directional_features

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

    def evaluate_features(
        self,
        base_features: Dict[str, Any],
        side: str,
        cluster: str,
        stop_dist_pct: float,
        min_prob: float = 0.54,
        high_prob: float = 0.60,
    ) -> Dict[str, Any]:
        """
        Valuta il candidato a partire dalla riga di feature costruita da features.build_base_features
        (la stessa funzione usata per generare il dataset di training).
        """
        if self.model is None:
            return {"approved": True, "prob": 0.57, "size_multiplier": 1.0, "tier": "FALLBACK"}

        try:
            row = dict(base_features)
            row["stop_dist_pct"] = float(stop_dist_pct)
            row["side"] = side.lower()
            row["cluster"] = str(cluster)
            df_in = add_directional_features(pd.DataFrame([row]))[self.features]
            for col in self.categorical:
                if col in df_in.columns:
                    df_in[col] = df_in[col].astype("category")

            prob = float(self.model.predict_proba(df_in)[0, 1])
            return self._tier(prob, min_prob, high_prob)

        except Exception as e:
            logger.warning(f"[META-JUDGE] Errore inferenza: {e}. Fallback 1.0x.")
            return {"approved": True, "prob": 0.57, "size_multiplier": 1.0, "tier": "FALLBACK_ERR"}

    @staticmethod
    def _tier(prob: float, min_prob: float, high_prob: float) -> Dict[str, Any]:
        if prob < min_prob:
            return {"approved": False, "prob": round(prob, 4), "size_multiplier": 0.0, "tier": "REJECTED"}
        elif prob >= high_prob:
            return {"approved": True, "prob": round(prob, 4), "size_multiplier": 1.20, "tier": "HIGH_CONVICTION"}
        elif prob >= 0.57:
            return {"approved": True, "prob": round(prob, 4), "size_multiplier": 1.00, "tier": "STANDARD"}
        else:
            return {"approved": True, "prob": round(prob, 4), "size_multiplier": 0.75, "tier": "CAUTIOUS"}
