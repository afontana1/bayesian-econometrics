from __future__ import annotations

import argparse
from pprint import pprint

from _bootstrap import add_python_root_to_path

add_python_root_to_path()

from causal_inference.applications.ajr import run as run_ajr
from causal_inference.applications.eminent_domain import (
    export_stata_style_data,
    run as run_eminent_domain,
)
from causal_inference.applications.levitt import run as run_levitt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one of the causal_inference application examples.")
    parser.add_argument(
        "example",
        choices=["ajr", "levitt", "eminent-domain", "eminent-domain-export"],
        help="Application example to run.",
    )
    args = parser.parse_args()

    if args.example == "ajr":
        pprint(run_ajr())
    elif args.example == "levitt":
        pprint(run_levitt())
    elif args.example == "eminent-domain":
        pprint(run_eminent_domain())
    else:
        print(export_stata_style_data())


if __name__ == "__main__":
    main()
