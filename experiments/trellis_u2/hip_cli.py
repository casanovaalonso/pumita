"""Exit the standalone HIP tools after explicit cleanup, outside DLL teardown."""

import os
import sys
import traceback


def run_and_exit(main, *args):
    # On Windows, teardown can stall when PyTorch and HIP DLLs share a process.
    # The caller must close its own outputs and handles before returning.
    code = 1
    try:
        main(*args)
        import torch

        torch.cuda.synchronize()
        code = 0
    except BaseException:
        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
