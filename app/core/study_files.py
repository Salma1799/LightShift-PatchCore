"""Fichiers de résultats lus par l'onglet « Résultats de l'étude » de l'interface.

Seuls les fichiers listés ici sont servis (pas de chemin libre). Tous sont produits par les scripts du
protocole : aucun chiffre n'est écrit à la main dans l'interface.
"""

import re
from pathlib import Path

from app import config

# nom -> (dossier de base, chemin relatif)
FILES = {
    "by_category": ("protocol", "summary/summary_by_category.csv"),
    "by_shift": ("protocol", "summary/summary_by_shift.csv"),
    "pixel": ("protocol", "summary/summary_pixel.csv"),
    "costs": ("protocol", "summary/summary_costs.csv"),
    "qr4": ("protocol", "summary/qr4_calibration_size.csv"),
    "reproduction": ("protocol", "summary/reproduction_patchcore.csv"),
    "ablations": ("protocol", "ablations/ablations_toutes_categories.csv"),
    "verification_app": ("protocol", "verification_app/verification_app.csv"),
    "fig_recall_vs_fpr": ("protocol", "summary/fig_recall_vs_fpr.png"),
    "fig_f1_by_shift": ("protocol", "summary/fig_f1_by_shift.png"),
    "fig_qr4": ("protocol", "summary/fig_qr4_calibration_size.png"),
    "ad2_bootstrap": ("results", "mvtec_ad2/bootstrap.csv"),
    "ad2_metrics": ("results", "mvtec_ad2/metrics.csv"),
}


def path_of(name: str) -> Path | None:
    if name not in FILES:
        return None
    base, rel = FILES[name]
    root = config.PROTOCOL_DIR if base == "protocol" else config.REPO_ROOT / "results"
    p = root / rel
    return p if p.is_file() else None


def _rows(lines: list[str]) -> list[list[str]]:
    """Lignes d'un tableau Markdown -> cellules (sans la ligne de séparation)."""
    out = []
    for line in lines:
        if not line.startswith("|") or re.match(r"^\|\s*-", line):
            continue
        out.append([c.strip() for c in line.strip().strip("|").split("|")])
    return out[1:]  # sans l'en-tête


def hypotheses(md: Path | None = None) -> list[dict]:
    """Hypothèses écrites avant les calculs et leur verdict, lus dans docs/HYPOTHESES.md."""
    md = md or config.REPO_ROOT / "docs" / "HYPOTHESES.md"
    if not md.is_file():
        return []
    text = md.read_text(encoding="utf-8")
    before, _, after = text.partition("## Verdict après les expériences")
    plain = lambda s: re.sub(r"[*`]", "", s)
    preds = {r[0]: {"question": plain(r[1]), "prediction": plain(r[2])} for r in _rows(before.splitlines()) if len(r) >= 3}
    out = []
    for r in _rows(after.splitlines()):
        if len(r) >= 3 and r[0] in preds:
            out.append({"id": r[0], **preds[r[0]], "verdict": plain(r[1]), "evidence": plain(r[2])})
    return out
