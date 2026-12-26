"""Les tests du protocole demandent torch, timm, scipy, pandas et PyYAML (requirements-protocol.txt).

Sans eux (CI légère de l'application), ces tests sont ignorés au lieu d'échouer.
"""
import importlib.util

_MISSING = [m for m in ("torch", "timm", "scipy", "sklearn", "pandas", "yaml")
            if importlib.util.find_spec(m) is None]


def pytest_ignore_collect(collection_path, config):
    return bool(_MISSING) and collection_path.suffix == ".py" and collection_path.name.startswith("test_")
