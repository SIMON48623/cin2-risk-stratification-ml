from pathlib import Path

def write_text_report(path, lines):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines: f.write(str(line).rstrip()+"\n")
