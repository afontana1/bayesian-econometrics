"""Print the preserved workflow catalog and verify the MATLAB entry points exist."""

from pathlib import Path

from bvar.legacy import get_legacy_workflows, verify_legacy_workflows


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for workflow in get_legacy_workflows():
        print(f"[{workflow.family}] {workflow.name}")
        print(f"  MATLAB: {workflow.matlab_entry}")
        print(f"  Status: {workflow.python_status}")
        if workflow.python_interface:
            print(f"  Python: {workflow.python_interface}")
    missing = verify_legacy_workflows(repo_root)
    print("Missing entries:", missing if missing else "none")


if __name__ == "__main__":
    main()
