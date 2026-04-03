from __future__ import annotations

import argparse
from pprint import pprint

from .applications.ajr import run as run_ajr
from .applications.eminent_domain import export_stata_style_data, run as run_eminent_domain
from .applications.levitt import run as run_levitt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the causal inference Python rewrites.")
    parser.add_argument(
        "example",
        choices=["ajr", "levitt", "eminent-domain", "eminent-domain-export"],
        help="Example to run.",
    )
    args = parser.parse_args()

    if args.example == "ajr":
        pprint(run_ajr())
    elif args.example == "levitt":
        pprint(run_levitt())
    elif args.example == "eminent-domain":
        pprint(run_eminent_domain())
    else:
        path = export_stata_style_data()
        print(path)


if __name__ == "__main__":
    main()
