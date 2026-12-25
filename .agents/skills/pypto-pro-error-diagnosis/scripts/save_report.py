"""Save a UTF-8 Markdown diagnosis from stdin in ./diagnosis_reports/."""

import argparse
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, nargs="?", help="Request path used only to name the report")
    request = parser.parse_args().request
    report = sys.stdin.buffer.read().decode("utf-8")
    if not report.strip():
        parser.error("Empty diagnosis report")
    directory = Path.cwd() / "diagnosis_reports"
    directory.mkdir(exist_ok=True)
    prefix = f"{request.stem}-report-" if request else "pypto-diagnosis-"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=directory,
                                     prefix=prefix, suffix=".md", delete=False) as output:
        output.write(report)
    sys.stdout.reconfigure(encoding="utf-8")
    print(Path(output.name).absolute())


if __name__ == "__main__":
    main()
