from pathlib import Path
import json, random
import numpy as np
import pandas as pd

def ensure_parent(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

def safe_to_csv(df, path, index=False):
    path = ensure_parent(path)
    df.to_csv(path, index=index, encoding='utf-8-sig')

def safe_to_json(obj, path):
    path = ensure_parent(path)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)

def clip_proba(prob, eps=1e-6):
    import numpy as np
    return np.clip(prob, eps, 1-eps)
