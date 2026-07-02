from __future__ import annotations

from front.app import run_server


def main() -> None:
    """Dedicated launcher for the LLM-DFT-JFSim local web console.

    This file is intentionally small so it can be packaged as an EXE without
    changing the simulation entry point in main.py.
    """
    run_server()


if __name__ == "__main__":
    main()

