"""
Persistenza dello stato operativo del bot (stop dinamici, prezzi di carico, picchi, cooldown).

Senza persistenza, a ogni riavvio del container lo stop di una posizione aperta veniva
ricalcolato dal prezzo corrente, allargandolo se la posizione era in perdita.
Il file viene scritto in modo atomico (file temporaneo + os.replace) per non corrompersi
se il processo viene interrotto a metà scrittura.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable

logger = logging.getLogger("StateStore")

DEFAULT_STATE_PATH = Path(__file__).resolve().parent / "data" / "strategy_state.json"

# Chiavi per-simbolo legate a una posizione aperta (vanno ripulite se la posizione non esiste più)
POSITION_KEYS = (
    "active_stops",
    "entry_prices",
    "peak_profits",
    "max_adverse_excursions",
    "notified_tiers",
    "notified_tenaglia",
    "position_sides",
)
# Chiavi non legate a posizioni aperte
OTHER_KEYS = ("ticker_cooldowns", "stopped_trade_info")


def _encode(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return {"__dt__": obj.isoformat()}
    if isinstance(obj, date):
        return {"__date__": obj.isoformat()}
    if isinstance(obj, dict):
        return {str(k): _encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode(v) for v in obj]
    if hasattr(obj, "item"):  # numpy scalars
        return obj.item()
    return obj


def _decode(obj: Any) -> Any:
    if isinstance(obj, dict):
        if set(obj.keys()) == {"__dt__"}:
            return datetime.fromisoformat(obj["__dt__"])
        if set(obj.keys()) == {"__date__"}:
            return date.fromisoformat(obj["__date__"])
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    return obj


class StateStore:
    def __init__(self, path: Path = DEFAULT_STATE_PATH):
        self.path = Path(path)
        self._last_written: str = ""

    def load(self) -> Dict[str, Dict[str, Any]]:
        state = {k: {} for k in POSITION_KEYS + OTHER_KEYS}
        if not self.path.exists():
            return state
        try:
            data = _decode(json.loads(self.path.read_text(encoding="utf-8")))
            for k in state:
                if isinstance(data.get(k), dict):
                    state[k] = data[k]
            logger.info(f"[STATE] Stato operativo ripristinato da {self.path} (stop attivi: {len(state['active_stops'])}).")
        except Exception as e:
            logger.error(f"[STATE] Impossibile leggere {self.path}: {e}. Parto da stato vuoto.")
        return state

    def save(self, state: Dict[str, Dict[str, Any]]) -> bool:
        """Salva solo se il contenuto è cambiato. Restituisce True se ha scritto."""
        payload = json.dumps(_encode({k: state.get(k, {}) for k in POSITION_KEYS + OTHER_KEYS}),
                             indent=2, sort_keys=True)
        if payload == self._last_written:
            return False
        tmp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".state_", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
            self._last_written = payload
            return True
        except Exception as e:
            logger.error(f"[STATE] Errore salvataggio stato operativo: {e}")
            if tmp:
                try:
                    os.unlink(tmp)
                except Exception:
                    pass
            return False


def prune_closed_positions(state: Dict[str, Dict[str, Any]], open_symbols: Iterable[str]) -> list:
    """Rimuove lo stato per-posizione dei simboli che non sono più in portafoglio."""
    open_set = set(open_symbols)
    removed = set()
    for k in POSITION_KEYS:
        for sym in list(state.get(k, {}).keys()):
            if sym not in open_set:
                state[k].pop(sym, None)
                removed.add(sym)
    return sorted(removed)
