"""Check the project setup, then run every stage in order."""

import importlib.util
import os
import subprocess
import sys

REQUIRED_FILES = [
    "data/raw/subscribers.csv", "data/raw/recharges.csv", "data/raw/plans.csv",
    "data/raw/tickets.csv", "data/raw/few_shot_examples.csv",
    "data/raw/policy_eval.csv", "sql/queries.sql", "mock_llm.py",
]
REQUIRED_DIRS = ["data/policies"]
REQUIRED_MODULES = [
    "pandas", "numpy", "sklearn", "joblib", "pydantic",
    "langchain_core", "chromadb", "requests",
]
STAGES = ["part_a.py", "part_b.py", "part_c.py", "part_d.py", "copilot.py"]


def check_setup() -> bool:
    ok = True
    for path in REQUIRED_FILES:
        if not os.path.isfile(path):
            print(f"MISSING FILE: {path}")
            ok = False
    for path in REQUIRED_DIRS:
        if not os.path.isdir(path) or not any(
            name.endswith(".txt") for name in os.listdir(path)
        ):
            print(f"MISSING FOLDER (or no .txt files): {path}")
            ok = False
    for module in REQUIRED_MODULES:
        if importlib.util.find_spec(module) is None:
            print(f"MISSING PACKAGE: {module}  (pip install -r requirements.txt)")
            ok = False
    return ok


def main() -> None:
    if not check_setup():
        sys.exit("\nFix the items above, then run again.")
    for stage in STAGES:
        print(f"\n######## {stage}")
        if subprocess.run([sys.executable, stage]).returncode != 0:
            sys.exit(f"{stage} failed - stopping.")
    print("\nAll stages complete.")


if __name__ == "__main__":
    main()
