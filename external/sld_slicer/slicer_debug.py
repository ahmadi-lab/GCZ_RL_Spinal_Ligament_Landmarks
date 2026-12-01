"""Debug helper: run sld_slicer_run.py inside Slicer and write any exception to slicer_debug_log.txt."""
import os
import runpy
import traceback

import slicer

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    runpy.run_path(os.path.join(HERE, "sld_slicer_run.py"), run_name="__main__")
    msg = "completed"
except SystemExit as e:
    msg = f"SystemExit {e}"
except BaseException:  # noqa: BLE001
    msg = traceback.format_exc()
with open(os.path.join(HERE, "slicer_debug_log.txt"), "w", encoding="utf-8") as fh:
    fh.write(msg)
slicer.app.exit(0)
