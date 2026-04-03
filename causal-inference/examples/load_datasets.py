from __future__ import annotations

from _bootstrap import add_python_root_to_path

add_python_root_to_path()

from causal_inference.core.datasets import (
    load_ajr_dataset,
    load_eminent_domain_dataset,
    load_levitt_dataset,
)


def main() -> None:
    ajr = load_ajr_dataset().data
    levitt = load_levitt_dataset().data
    eminent_domain = load_eminent_domain_dataset()

    print("AJR dataset")
    print(f"rows: {ajr.shape[0]}")
    print(f"columns: {len(ajr.dtype.names)}")
    print(f"sample fields: {ajr.dtype.names[:5]}")
    print()

    print("Levitt dataset")
    print(f"rows: {levitt.shape[0]}")
    print(f"columns: {len(levitt.dtype.names)}")
    print(f"sample fields: {levitt.dtype.names[:5]}")
    print()

    print("Eminent domain dataset")
    print(f"panel rows: {eminent_domain.panel.shape[0]}")
    print(f"panel columns: {len(eminent_domain.panel.dtype.names)}")
    print(f"probability rows: {eminent_domain.probabilities.shape[0]}")
    print(f"probability columns: {len(eminent_domain.probabilities.dtype.names)}")


if __name__ == "__main__":
    main()
