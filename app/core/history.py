"""Historique des inspections (journal d'une ligne de contrôle).

Chaque appel à /predict ajoute une ligne : quand, quelle pièce, sous quelle lumière, avec quelle méthode, quel
score, quelle limite et D'OÙ venait cette limite (limite d'origine, B3 recalculé pour cet éclairage, ou
recalibration faite par l'opérateur, avec son heure). Quand la vérité est connue (pièces d'exemple MVTec AD),
on peut compter les fausses alertes et les défauts manqués de chaque méthode, avant et après une recalibration.

Le journal est un CSV dans le dossier d'état de l'application (app_state/history.csv), relu au démarrage.
"""

from __future__ import annotations

import csv
import io
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

FIELDS = ["time", "inspection_id", "category", "method", "lighting", "severity", "score", "threshold",
          "threshold_source", "calibrated_at", "decision", "truth", "image_name", "model_version"]


class InspectionLog:
    def __init__(self, state_dir: Path, maxlen: int = 3000):
        self._path = Path(state_dir) / "history.csv"
        self._lock = threading.Lock()
        self._rows: deque[dict] = deque(maxlen=maxlen)
        if self._path.exists():
            try:
                with self._path.open(newline="", encoding="utf-8") as f:
                    self._rows.extend(csv.DictReader(f))
            except (OSError, csv.Error):
                pass

    def add(self, **row) -> dict:
        row = {k: ("" if row.get(k) is None else str(row.get(k))) for k in FIELDS}
        row["time"] = row["time"] or datetime.now().astimezone().isoformat(timespec="seconds")
        with self._lock:
            self._rows.append(row)
            new = not self._path.exists()
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
        return row

    def rows(self) -> list[dict]:
        with self._lock:
            return list(self._rows)

    def clear(self) -> int:
        with self._lock:
            n = len(self._rows)
            self._rows.clear()
            self._path.unlink(missing_ok=True)
        return n

    def csv_text(self) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(self.rows())
        return buf.getvalue()


def group_inspections(rows: list[dict], limit: int) -> list[dict]:
    """Une inspection = une pièce analysée par une ou plusieurs méthodes (même inspection_id)."""
    order, groups = [], {}
    for r in rows:
        key = r["inspection_id"] or f"{r['time']}|{r['method']}|{r['image_name']}"
        if key not in groups:
            order.append(key)
            groups[key] = {k: r[k] for k in ("time", "category", "lighting", "severity", "truth", "image_name")}
            groups[key]["id"] = key
            groups[key]["methods"] = {}
        groups[key]["methods"][r["method"]] = {k: r[k] for k in ("decision", "score", "threshold",
                                                                    "threshold_source", "calibrated_at")}
    return [groups[k] for k in reversed(order)][:limit]


def summarize(rows: list[dict]) -> list[dict]:
    """Par méthode : pièces vues, rejets, et, quand la vérité est connue, fausses alertes et défauts manqués."""
    out = {}
    for r in rows:
        s = out.setdefault(r["method"], {"method": r["method"], "inspected": 0, "rejected": 0, "known_good": 0,
                                         "false_alarms": 0, "known_bad": 0, "missed": 0})
        s["inspected"] += 1
        rejected = r["decision"] == "anomaly"
        s["rejected"] += rejected
        if r["truth"] == "normal":
            s["known_good"] += 1
            s["false_alarms"] += rejected
        elif r["truth"] == "anomaly":
            s["known_bad"] += 1
            s["missed"] += not rejected
    return list(out.values())
