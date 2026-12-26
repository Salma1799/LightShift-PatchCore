"""Petit jeu de données factice au format MVTec AD (pièces dessinées) pour tester le protocole hors ligne."""

from pathlib import Path

import cv2
import numpy as np

from app.models.examples import draw_part


def make_fake_mvtec(root: Path, categories=("screw",), n_train=20, n_test_good=8, n_test_bad=8, size=96) -> Path:
    root = Path(root)
    for cat in categories:
        base = root / cat

        def save(rel, rgb):
            p = base / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), cv2.cvtColor(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))

        for i in range(n_train):
            save(f"train/good/{i:03d}.png", draw_part(cat, False, 100 + i))
        for i in range(n_test_good):
            save(f"test/good/{i:03d}.png", draw_part(cat, False, 900 + i))
        for i in range(n_test_bad):
            save(f"test/scratch/{i:03d}.png", draw_part(cat, True, 700 + i))
            m = np.zeros((size, size), np.uint8)
            cv2.circle(m, (size // 2, size // 2), size // 6, 255, -1)
            (base / "ground_truth/scratch").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(base / f"ground_truth/scratch/{i:03d}_mask.png"), m)
    return root
