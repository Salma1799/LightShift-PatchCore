"""Partitions figées du protocole commun.

Pour chaque graine et chaque catégorie, chaque image ORIGINALE reçoit un seul rôle :

    train/good officiel -> bank (banque mémoire) | adapt (alignement B2) | calibration (seuil)
    test officiel       -> validation (choix de méthode) | test (évaluation finale)

Le découpage du test est stratifié par type de défaut. Les changements d'éclairage sont appliqués
APRÈS ce découpage : une image et toutes ses versions éclairées restent dans le même rôle.
Chaque partition est enregistrée en CSV avec l'empreinte SHA-256 de chaque fichier, et une
empreinte globale permet de vérifier que tout le monde évalue exactement les mêmes images.

    python -m src.protocol.splits                 # crée data/splits/seed_<s>/<category>.csv
    python -m src.protocol.splits --verify        # vérifie que les fichiers n'ont pas changé
"""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from src.protocol.config import REPO_ROOT, load_config
from src.protocol.data import list_category, sha256_file

ROLES_TRAIN = ("bank", "adapt", "calibration")
ROLES_TEST = ("validation", "test")
FIELDS = ["image_id", "category", "role", "source_split", "defect_type", "label", "path", "mask_path", "sha256"]


def _cut(items: list, ratios: dict, roles: tuple) -> dict:
    """Découpe une liste déjà mélangée selon des proportions ; le dernier rôle prend le reste."""
    n, out, start = len(items), {}, 0
    for i, role in enumerate(roles):
        if i == len(roles) - 1:
            out[role] = items[start:]
        else:
            k = int(round(n * ratios[role]))
            out[role] = items[start:start + k]
            start += k
    return out


def assign_roles(records, seed: int, train_ratios: dict, test_ratios: dict) -> dict:
    """image_id -> rôle. Déterministe : même entrée + même graine = même partition."""
    rng = random.Random(f"{seed}")
    roles = {}
    good_train = sorted(r.image_id for r in records if r.source_split == "train" and r.label == 0)
    rng.shuffle(good_train)
    for role, ids in _cut(good_train, train_ratios, ROLES_TRAIN).items():
        roles.update({i: role for i in ids})

    by_type = defaultdict(list)                      # stratification par type de défaut
    for r in records:
        if r.source_split == "test":
            by_type[r.defect_type].append(r.image_id)
    for defect in sorted(by_type):
        ids = sorted(by_type[defect])
        rng.shuffle(ids)
        for role, part in _cut(ids, test_ratios, ROLES_TEST).items():
            roles.update({i: role for i in part})
    return roles


def build_split(root: Path, category: str, seed: int, train_ratios: dict, test_ratios: dict,
                with_hashes: bool = True) -> list[dict]:
    records = list_category(root, category)
    roles = assign_roles(records, seed, train_ratios, test_ratios)
    rows = []
    for r in records:
        if r.image_id not in roles:          # ex. dossier train autre que good : ignoré
            continue
        rows.append({
            "image_id": r.image_id, "category": category, "role": roles[r.image_id],
            "source_split": r.source_split, "defect_type": r.defect_type, "label": r.label,
            "path": _rel(r.path), "mask_path": _rel(r.mask_path) if r.mask_path else "",
            "sha256": sha256_file(r.path) if with_hashes else "",
        })
    check_disjoint(rows)
    return rows


def check_disjoint(rows: list[dict]) -> None:
    seen = {}
    for row in rows:
        if row["image_id"] in seen and seen[row["image_id"]] != row["role"]:
            raise AssertionError(f"Fuite : {row['image_id']} dans deux rôles")
        seen[row["image_id"]] = row["role"]
        if row["role"] in ROLES_TRAIN and row["label"] != 0:
            raise AssertionError(f"Image défectueuse dans un rôle d'apprentissage : {row['image_id']}")
        if row["role"] in ROLES_TRAIN and row["source_split"] != "train":
            raise AssertionError(f"Image de test dans banque/adaptation/calibration : {row['image_id']}")
        if row["role"] in ROLES_TEST and row["source_split"] != "test":
            raise AssertionError(f"Image d'apprentissage dans validation/test : {row['image_id']}")


def split_fingerprint(rows: list[dict]) -> str:
    """Empreinte d'une partition : rôles + contenu des fichiers (indépendante de l'ordre)."""
    lines = sorted(f"{r['category']}|{r['image_id']}|{r['role']}|{r['sha256']}" for r in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def write_split(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_split(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
    return rows


def split_path(cfg: dict, seed: int, category: str) -> Path:
    return _abs(cfg["splits"]["out_dir"]) / f"seed_{seed}" / f"{category}.csv"


def create_all(cfg: dict, with_hashes: bool = True) -> dict:
    root = _abs(cfg["data"]["root"])
    manifest = {"seeds": {}, "ratios": {"train_good": cfg["splits"]["train_good"], "test": cfg["splits"]["test"]}}
    for seed in cfg["splits"]["seeds"]:
        manifest["seeds"][str(seed)] = {}
        for cat in cfg["data"]["categories"]:
            rows = build_split(root, cat, seed, cfg["splits"]["train_good"], cfg["splits"]["test"], with_hashes)
            write_split(rows, split_path(cfg, seed, cat))
            counts = defaultdict(int)
            for r in rows:
                counts[f"{r['role']}_{'defect' if r['label'] else 'good'}"] += 1
            manifest["seeds"][str(seed)][cat] = {"fingerprint": split_fingerprint(rows), "counts": dict(sorted(counts.items()))}
    out = _abs(cfg["splits"]["out_dir"]) / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def verify_all(cfg: dict) -> list[str]:
    """Recalcule les empreintes et renvoie la liste des différences (vide = tout est identique)."""
    saved = json.loads((_abs(cfg["splits"]["out_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    problems = []
    for seed, cats in saved["seeds"].items():
        for cat, info in cats.items():
            rows = read_split(split_path(cfg, int(seed), cat))
            for r in rows:
                if r["sha256"] and sha256_file(_abs(r["path"])) != r["sha256"]:
                    problems.append(f"seed {seed} {cat} : fichier modifié {r['image_id']}")
            if split_fingerprint(rows) != info["fingerprint"]:
                problems.append(f"seed {seed} {cat} : empreinte différente du manifeste")
    return problems


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--data-root", help="dossier MVTec AD (sinon celui de la config)")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, {"data.root": args.data_root} if args.data_root else None)
    if args.verify:
        problems = verify_all(cfg)
        print("\n".join(problems) if problems else "✓ Partitions identiques au manifeste")
        raise SystemExit(1 if problems else 0)
    manifest = create_all(cfg)
    for seed, cats in manifest["seeds"].items():
        for cat, info in cats.items():
            print(f"seed {seed} {cat:11s} {info['counts']}  empreinte {info['fingerprint'][:12]}")


if __name__ == "__main__":
    main()
