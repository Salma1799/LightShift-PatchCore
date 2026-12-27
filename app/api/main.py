"""API LightShift-PatchCore.

Lancer :  uvicorn app.api.main:app --reload
Docs   :  http://localhost:8000/docs
"""

import base64
import math
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response

from app import config
from app.api.schemas import (CalibrateResponse, DriftPoint, DriftResponse, DriftSeries, ErrorResponse,
                             HealthResponse, PredictResponse)
from app.core.conformal import conformal_rank, conformal_threshold, is_anomaly, min_calibration_size
from app.core.imaging import InvalidImageError, contour_png, decode_image, encode_png_base64, heatmap_overlay
from app.core import mvtec, study_files
from app.core.history import InspectionLog, group_inspections, summarize
from app.core.lighting import apply_lighting_shift
from app.core.thresholds import ThresholdStore
from app.models.examples import draw_part
from app.models.base import CLEAN
from app.models.registry import build_model

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

ERRORS = {400: {"model": ErrorResponse}, 422: {"model": ErrorResponse},
          501: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}


class Metrics:
    WINDOW = 500   # latences gardées pour les percentiles

    def __init__(self):
        self._lock = threading.Lock()
        self.latencies = deque(maxlen=self.WINDOW)
        self.data = {"predict_requests": 0, "predict_errors": 0, "decisions": {"normal": 0, "anomaly": 0},
                     "calibrations": 0, "total_inference_ms": 0.0}

    def record_prediction(self, decision: str, ms: float):
        with self._lock:
            self.data["predict_requests"] += 1
            self.data["decisions"][decision] += 1
            self.data["total_inference_ms"] += ms
            self.latencies.append(ms)

    def record_error(self):
        with self._lock:
            self.data["predict_errors"] += 1

    def record_calibration(self):
        with self._lock:
            self.data["calibrations"] += 1

    def snapshot(self) -> dict:
        with self._lock:
            n = self.data["predict_requests"]
            out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.data.items()}
            out["mean_inference_ms"] = round(self.data["total_inference_ms"] / n, 2) if n else None
            lat = np.array(self.latencies)
            out["latency_ms"] = {
                "p50": round(float(np.percentile(lat, 50)), 2) if lat.size else None,
                "p95": round(float(np.percentile(lat, 95)), 2) if lat.size else None,
                "window": int(lat.size),
            }
            return out


def create_app(backend: Optional[str] = None, state_dir: Optional[Path] = None) -> FastAPI:
    model = build_model(backend)
    if hasattr(model, "warm_up") and os.getenv("WARM_UP", "1") == "1":   # évite qu'une première analyse lente fausse la latence p95
        threading.Thread(target=model.warm_up, args=(config.CATEGORIES, config.METHODS), daemon=True).start()
    store = ThresholdStore(state_dir or config.STATE_DIR)
    log = InspectionLog(state_dir or config.STATE_DIR)
    metrics = Metrics()

    api = FastAPI(
        title="LightShift-PatchCore API",
        version="0.1.0",
        description="Détection d'anomalies industrielles robuste aux changements d'éclairage.",
    )

    # ---------------------------------------------------------------- helpers
    def check_category(category: str):
        if category not in config.CATEGORIES:
            raise HTTPException(422, f"Catégorie inconnue '{category}'. Valeurs : {config.CATEGORIES}")

    def check_method(method: str):
        if method not in config.METHODS:
            raise HTTPException(422, f"Méthode inconnue '{method}'. Valeurs : {config.METHODS}")

    async def read_image(upload: UploadFile):
        data = await upload.read()
        if len(data) > config.MAX_IMAGE_BYTES:
            raise HTTPException(400, f"Image trop lourde ({len(data)} octets, max {config.MAX_IMAGE_BYTES}).")
        try:
            return decode_image(data)
        except InvalidImageError as exc:
            raise HTTPException(400, f"{upload.filename}: {exc}") from exc

    def current_threshold(category: str, method: str, condition=CLEAN):
        """Ordre de priorité : limite recalibrée par l'utilisateur (/calibrate) > limite B3 recalculée
        automatiquement pour l'éclairage courant (méthodes b3 et lightshift) > limite source."""
        saved = store.get(model.name, method, category)
        if saved is not None:
            return float(saved["threshold"]), "calibrated"
        try:
            auto = model.auto_threshold(category, method, condition) if hasattr(model, "auto_threshold") else None
            if auto is not None:
                return float(auto), "auto"
            return float(model.default_threshold(category, method)), "default"
        except FileNotFoundError as exc:      # pas de checkpoint pour cette catégorie
            raise HTTPException(503, str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(501, str(exc)) from exc

    def prepare(rgb, condition):
        """Image transmise au modèle : d'origine si le modèle applique lui-même l'éclairage
        (backend protocol, comme les expériences), déjà éclairée sinon."""
        if getattr(model, "applies_shift_itself", False) or condition[0] is None:
            return rgb
        return apply_lighting_shift(rgb, *condition)

    def run_model(image, category: str, method: str, condition=CLEAN):
        if not model.is_ready():
            raise HTTPException(503, "Modèle non disponible (checkpoints manquants ?). Voir /health.")
        try:
            return model.predict(prepare(image, condition), category, method, condition)
        except NotImplementedError as exc:
            raise HTTPException(501, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc)) from exc

    # ---------------------------------------------------------------- routes
    @api.get("/", include_in_schema=False)
    def interface():
        """Interface web (banc d'inspection)."""
        return FileResponse(WEB_DIR / "index.html", media_type="text/html")

    def examples_source(category: str) -> str:
        if config.EXAMPLES_SOURCE == "synthetic":
            return "synthetic"
        if config.EXAMPLES_SOURCE == "mvtec":
            return "mvtec"
        # auto : le modèle de démo ne connaît pas les photos MVTec, on ne les propose qu'au vrai modèle
        return "mvtec" if model.name != "mock" and mvtec.is_available(category) else "synthetic"

    @api.get("/examples/{category}", responses={200: {"content": {"image/png": {}, "image/jpeg": {}}}})
    def example(category: str, kind: str = "good", seed: int = 1, defect: Optional[str] = None):
        """Pièce d'exemple pour la démo.

        kind : good (pièce saine à juger), bad (pièce défectueuse), calibration (pièce saine
        réservée à la recalibration). Avec les vraies photos MVTec, les en-têtes X-Example-*
        indiquent le fichier choisi et le type de défaut.
        """
        check_category(category)
        if kind not in ("good", "bad", "calibration"):
            raise HTTPException(422, "kind doit valoir 'good', 'bad' ou 'calibration'.")
        if examples_source(category) == "mvtec":
            try:
                path = mvtec.pick(category, kind, seed, defect)
            except FileNotFoundError as exc:
                raise HTTPException(404, str(exc)) from exc
            media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            headers = {"X-Example-Source": "mvtec", "X-Example-Name": mvtec.label(path),
                       "X-Example-Defect": path.parent.name if kind == "bad" else ""}
            return FileResponse(path, media_type=media, headers=headers)
        png = base64.b64decode(encode_png_base64(
            draw_part(category, kind == "bad", seed + (5000 if kind == "calibration" else 0))))
        return Response(content=png, media_type="image/png",
                        headers={"X-Example-Source": "synthetic", "X-Example-Name": "", "X-Example-Defect": ""})

    @api.get("/examples/{category}/contour", responses={200: {"content": {"image/png": {}}}, 404: {"model": ErrorResponse}})
    def example_contour(category: str, name: str):
        """Contour du vrai défaut d'une photo MVTec renvoyée par /examples (nom lu dans X-Example-Name),
        en PNG transparent à superposer. Sert à voir si la carte de chaleur tombe au bon endroit."""
        check_category(category)
        path = mvtec.mask_for(category, name)
        if path is None:
            raise HTTPException(404, f"Pas de masque de défaut pour « {name} ».")
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise HTTPException(404, f"Masque illisible : {path.name}")
        return Response(content=contour_png(mask), media_type="image/png")

    @api.get("/health", response_model=HealthResponse)
    def health():
        ready = model.is_ready()
        return HealthResponse(status="ok" if ready else "degraded", model_loaded=ready,
                              model_backend=model.name, model_version=model.version,
                              categories=config.CATEGORIES, methods=config.METHODS,
                              examples_source={c: examples_source(c) for c in config.CATEGORIES},
                              calibration_pool={c: (len(mvtec.calibration_good(c)) if examples_source(c) == "mvtec" else None)
                                                for c in config.CATEGORIES})

    @api.post("/predict", response_model=PredictResponse, responses=ERRORS)
    async def predict(
        image: UploadFile = File(..., description="Image PNG ou JPG"),
        category: str = Form(..., description="metal_nut, screw ou transistor"),
        method: str = Form("baseline", description="baseline, b3 ou lightshift"),
        shift: Optional[str] = Form(None, description="Optionnel : simuler un éclairage (démo)"),
        severity: int = Form(1, description="Niveau du changement d'éclairage : 1, 2 ou 3"),
        inspection_id: Optional[str] = Form(None, description="Optionnel : regroupe dans l'historique les "
                                                               "analyses d'une même pièce par plusieurs méthodes"),
        truth: Optional[str] = Form(None, description="Optionnel : 'normal' ou 'anomaly' si la vérité est connue "
                                                      "(pièce d'exemple) ; sert à compter les erreurs dans l'historique"),
    ):
        check_category(category)
        check_method(method)
        if shift is not None and shift not in config.SHIFTS:
            raise HTTPException(422, f"Shift inconnu '{shift}'. Valeurs : {config.SHIFTS}")
        if severity not in config.SEVERITIES:
            raise HTTPException(422, f"Sévérité invalide {severity}. Valeurs : {config.SEVERITIES}")
        if truth not in (None, "", "normal", "anomaly"):
            raise HTTPException(422, "truth doit valoir 'normal' ou 'anomaly'.")

        rgb = await read_image(image)
        condition = (shift, severity) if shift is not None else CLEAN

        start = time.perf_counter()
        try:
            pred = run_model(rgb, category, method, condition)
        except HTTPException:
            metrics.record_error()
            raise
        elapsed_ms = (time.perf_counter() - start) * 1000
        shown = pred.processed_image if pred.processed_image is not None else prepare(rgb, condition)

        threshold, source = current_threshold(category, method, condition)
        decision = "anomaly" if is_anomaly(pred.score, threshold) else "normal"
        metrics.record_prediction(decision, elapsed_ms)
        saved = store.get(model.name, method, category) if source == "calibrated" else None
        log.add(inspection_id=(inspection_id or "")[:64], category=category, method=method,
                lighting=shift or "origine", severity=severity if shift else "", score=round(pred.score, 6),
                threshold=round(threshold, 6), threshold_source=source,
                calibrated_at=saved["calibrated_at"] if saved else "", decision=decision, truth=truth or "",
                image_name=(image.filename or "")[:120], model_version=model.version)

        return PredictResponse(
            category=category, method=method, score=round(pred.score, 6),
            threshold=round(threshold, 6), threshold_source=source, decision=decision,
            anomaly_map=encode_png_base64(heatmap_overlay(
                shown, pred.anomaly_map, pred.map_threshold if pred.map_threshold is not None else threshold)),
            processed_image=encode_png_base64(shown) if shift else None,
            applied_shift=shift, applied_severity=severity if shift else None,
            inference_time_ms=round(elapsed_ms, 2),
            model_backend=model.name, model_version=model.version,
        )

    @api.post("/preview", responses=ERRORS)
    async def preview(
        image: UploadFile = File(..., description="Image PNG ou JPG"),
        severity: int = Form(2, description="Niveau du changement d'éclairage : 1, 2 ou 3"),
        size: int = Form(144, description="Côté des vignettes, en pixels"),
    ):
        """Vignettes de la pièce sous chaque éclairage (sans modèle, instantané). Même transformation que
        les expériences : image ramenée à 256 × 256, puis changement d'éclairage, puis réduction."""
        if severity not in config.SEVERITIES:
            raise HTTPException(422, f"Sévérité invalide {severity}. Valeurs : {config.SEVERITIES}")
        size = max(48, min(int(size), 256))
        rgb = cv2.resize(await read_image(image), (256, 256), interpolation=cv2.INTER_AREA)
        thumb = lambda x: encode_png_base64(cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA))
        return {"severity": severity, "previews": {"normal": thumb(rgb),
                **{s: thumb(apply_lighting_shift(rgb, s, severity)) for s in config.SHIFTS}}}

    @api.post("/calibrate", response_model=CalibrateResponse, responses=ERRORS)
    async def calibrate(
        images: list[UploadFile] = File(..., description="Images NORMALES du nouvel éclairage"),
        category: str = Form(...),
        alpha: float = Form(0.1, description="Taux de fausses alertes visé, ex. 0.1 = 10 %"),
        method: str = Form("baseline"),
        shift: Optional[str] = Form(None, description="Optionnel (démo) : appliquer ce changement d'éclairage aux images"),
        severity: int = Form(1, description="Niveau du changement d'éclairage : 1, 2 ou 3"),
    ):
        """Brique B3 : recalcule le seuil à partir d'images normales du nouvel éclairage.

        Ces images ne doivent PAS être celles utilisées ensuite pour évaluer le modèle.
        """
        check_category(category)
        check_method(method)
        if shift is not None and shift not in config.SHIFTS:
            raise HTTPException(422, f"Shift inconnu '{shift}'. Valeurs : {config.SHIFTS}")
        if severity not in config.SEVERITIES:
            raise HTTPException(422, f"Sévérité invalide {severity}. Valeurs : {config.SEVERITIES}")
        if not 0 < alpha < 1:
            raise HTTPException(422, "alpha doit être strictement entre 0 et 1.")
        if len(images) > config.MAX_CALIBRATION_IMAGES:
            raise HTTPException(400, f"Trop d'images (max {config.MAX_CALIBRATION_IMAGES}).")

        n_min = min_calibration_size(alpha)
        if len(images) < n_min:
            raise HTTPException(
                422, f"{len(images)} image(s) ne suffisent pas pour alpha={alpha} : "
                     f"il en faut au moins {n_min}, sinon le seuil conforme est infini.")

        condition = (shift, severity) if shift is not None else CLEAN
        scores = []
        for upload in images:
            rgb = await read_image(upload)
            scores.append(run_model(rgb, category, method, condition).score)

        new_threshold = conformal_threshold(scores, alpha)
        assert math.isfinite(new_threshold)  # garanti par le contrôle n_min ci-dessus
        previous, _ = current_threshold(category, method, condition)
        entry = store.set(model.name, method, category, new_threshold, alpha, len(scores))
        metrics.record_calibration()

        return CalibrateResponse(
            category=category, method=method, n_images=len(scores), alpha=alpha,
            new_threshold=round(new_threshold, 6), previous_threshold=round(previous, 6),
            scores_min=round(min(scores), 6), scores_max=round(max(scores), 6),
            scores=[round(x, 6) for x in sorted(scores)], rank=conformal_rank(len(scores), alpha),
            calibrated_at=entry["calibrated_at"],
            note=("Garantie : FPR <= alpha en moyenne si les futures images normales viennent du même "
                  "éclairage que ces images. Aucune garantie sur le rappel des défauts."),
        )

    @api.post("/drift", response_model=DriftResponse, responses=ERRORS)
    async def drift(
        image: UploadFile = File(..., description="Image PNG ou JPG"),
        category: str = Form(...),
    ):
        """Vue de dérive : la même image sous chaque lumière et chaque intensité, pour chaque méthode.
        Chaque point porte sa propre limite (B3 et LightShift la recalculent pour chaque éclairage) et
        le rapport score / limite : au-dessus de 1, la pièce est signalée."""
        check_category(category)
        rgb = await read_image(image)
        if not model.is_ready():
            raise HTTPException(503, "Modèle non disponible (checkpoints manquants ?). Voir /health.")

        conditions = [CLEAN] + [(s, v) for s in config.SHIFTS for v in config.SEVERITIES]
        series = []
        for method in config.METHODS:
            points, error = [], None
            try:
                clean_threshold, source = current_threshold(category, method, CLEAN)
                for cond in conditions:
                    threshold, _ = current_threshold(category, method, cond)
                    score = model.predict(prepare(rgb, cond), category, method, cond).score
                    points.append(DriftPoint(shift=cond[0], severity=cond[1], score=round(score, 6),
                                             threshold=round(threshold, 6), ratio=round(score / threshold, 6) if threshold else None,
                                             alert=is_anomaly(score, threshold)))
            except (NotImplementedError, HTTPException) as exc:
                points, error = [], getattr(exc, "detail", None) or str(exc)
                clean_threshold, source = float("nan"), "default"
            series.append(DriftSeries(method=method, threshold=round(clean_threshold, 6) if points else None,
                                      threshold_source=source, points=points, error=error))
        return DriftResponse(category=category, series=series)

    @api.delete("/calibrate/{category}")
    def reset_calibration(category: str, method: str = "baseline"):
        check_category(category)
        check_method(method)
        removed = store.reset(model.name, method, category)
        threshold, source = current_threshold(category, method)
        return {"category": category, "method": method, "reset": removed,
                "threshold": threshold, "threshold_source": source}

    @api.get("/study")
    def study():
        """Résultats du protocole commun (results/protocol/summary/study_summary.json), s'ils existent."""
        path = config.PROTOCOL_DIR / "summary" / "study_summary.json"
        if not path.exists():
            raise HTTPException(404, "Résultats du protocole pas encore disponibles : lancez "
                                     "notebooks/protocole_kaggle.ipynb puis placez results/protocol/ dans le dépôt.")
        import json
        return json.loads(path.read_text(encoding="utf-8"))

    @api.get("/study/file/{name}", responses={200: {"content": {"text/csv": {}, "image/png": {}}}, 404: {"model": ErrorResponse}})
    def study_file(name: str):
        """Un fichier de résultats de la liste app/core/study_files.py (CSV ou figure PNG)."""
        path = study_files.path_of(name)
        if path is None:
            raise HTTPException(404, f"Fichier de résultats « {name} » indisponible.")
        media = "image/png" if path.suffix == ".png" else "text/csv; charset=utf-8"
        return FileResponse(path, media_type=media)

    @api.get("/history")
    def history(limit: int = 30):
        """Historique des inspections : les dernières pièces (toutes méthodes regroupées) et, par méthode, les
        rejets, fausses alertes et défauts manqués (quand la vérité est connue)."""
        rows = log.rows()
        return {"total_predictions": len(rows), "summary": summarize(rows),
                "inspections": group_inspections(rows, max(1, min(int(limit), 500)))}

    @api.get("/history/export.csv", response_class=PlainTextResponse)
    def history_csv():
        return PlainTextResponse(log.csv_text(), media_type="text/csv; charset=utf-8",
                                 headers={"Content-Disposition": "attachment; filename=historique_inspections.csv"})

    @api.delete("/history")
    def history_clear():
        return {"removed": log.clear()}

    @api.get("/metrics")
    def get_metrics():
        snap = metrics.snapshot()
        thresholds = {}
        for m in config.METHODS:
            for c in config.CATEGORIES:
                try:
                    t, src = current_threshold(c, m)
                    thresholds[f"{m}:{c}"] = {"threshold": t, "source": src}
                except HTTPException:
                    thresholds[f"{m}:{c}"] = {"threshold": None, "source": "unavailable"}
        snap["thresholds"] = thresholds
        return snap

    return api


app = create_app()
