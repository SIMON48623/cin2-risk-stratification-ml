from pathlib import Path
import shutil

def export_figure_bundle(mapping):
    for src, dst in mapping.items():
        src_path = Path(src); dst_path = Path(dst); dst_path.parent.mkdir(parents=True, exist_ok=True)
        if src_path.exists() and src_path.resolve() != dst_path.resolve(): shutil.copy2(src_path, dst_path)
