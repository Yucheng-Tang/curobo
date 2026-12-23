"""Offline source checks. Run only on the explicit read-only inputs in compose.yaml."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import yaml

if not __debug__:
    sys.exit("Run with assertions enabled")
sys.path.insert(0, str(Path.cwd()))
count = 0
for root in sys.argv[1:]:
    path = Path(root)
    if not path.exists():
        sys.exit(f"Missing input: {root}")
    for file in sorted(path.rglob("*")) if path.is_dir() else [path]:
        if not file.is_file() or file.is_symlink() or file.stat().st_size > 1048576:
            continue
        if file.suffix == ".py":
            compile(file.read_bytes(), str(file), "exec")
        elif file.suffix == ".xml":
            ET.parse(file)
        elif file.suffix in (".yaml", ".yml"):
            list(yaml.compose_all(file.read_text(), Loader=yaml.SafeLoader))
        elif file.name.startswith("Dockerfile"):
            if not any(line.strip().upper().startswith("FROM ") for line in file.read_text().splitlines()):
                sys.exit(f"Missing FROM in {file}")
        else:
            continue
        count += 1
if not count:
    sys.exit("No supported inputs")
print(f"Checked {count} source and configuration files", flush=True)
