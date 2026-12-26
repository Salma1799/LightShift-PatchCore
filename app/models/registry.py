"""Choix du modèle selon MODEL_BACKEND (une seule ligne à changer pour passer au vrai)."""

from app import config


def build_model(backend: str | None = None):
    backend = (backend or config.MODEL_BACKEND).lower()
    if backend == "mock":
        from app.models.mock import MockModel
        return MockModel()
    if backend == "patchcore":
        from app.models.patchcore_backend import PatchcoreModel
        return PatchcoreModel(config.CHECKPOINT_ROOT, config.CATEGORIES, config.SCORE_MODE)
    if backend == "protocol":
        from app.models.protocol_backend import ProtocolModel
        return ProtocolModel(config.PROTOCOL_DIR, config.PROTOCOL_SEED, config.CATEGORIES, config.REPO_ROOT,
                             config.PROTOCOL_SPLITS)
    raise ValueError(f"MODEL_BACKEND inconnu : {backend} (attendu : mock, patchcore ou protocol)")
