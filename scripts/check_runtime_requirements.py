"""Check the mandatory GitHub FlowRec pins without changing an environment."""
import importlib.metadata
import json
from pathlib import Path
import sys


def main():
    requirements = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'requirements.txt'
    errors = []
    versions = {}
    if sys.version_info[:2] != (3, 11):
        errors.append(f'Python 3.11 required, got {sys.version.split()[0]}')
    for line in requirements.read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        name, expected = line.split('==')
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = 'MISSING'
        versions[name] = actual
        if actual != expected:
            errors.append(f'{name}: expected {expected}, got {actual}')
    print(json.dumps(dict(python=sys.version.split()[0], executable=sys.executable,
                          requirements=str(requirements), versions=versions, errors=errors), indent=2))
    return bool(errors)


if __name__ == '__main__':
    raise SystemExit(main())
