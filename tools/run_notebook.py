"""Run a notebook headless in the current environment and always save it with its outputs.

A planned stop (an exception raised by a cell, e.g. StopRun in notebook 07) ends the run; the notebook is still written
with the outputs up to that cell, so the stop message is kept. Exit code 0: all cells ran; 1: a cell stopped the run.

Usage: python tools/run_notebook.py notebooks/07_global_exposure_run.ipynb
"""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, DeadKernelError


def main(path: str) -> int:
    path = Path(path).resolve()
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}})
    code = 0
    try:
        client.execute()
    except CellExecutionError as err:
        code = 1
        print(str(err).strip().splitlines()[-1])
    except DeadKernelError:
        code = 1
        print("the kernel died (often memory); outputs up to the last finished cell are saved")
    finally:
        nbformat.write(nb, path)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
