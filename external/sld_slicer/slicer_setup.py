"""3D Slicer setup for the released SLD (run inside Slicer: Slicer.exe --no-main-window --no-splash --python-script slicer_setup.py).

Installs exactly what SpineToolkit/SpineLib/__init__.py installs when it is imported on Windows, but without the automatic
restart, so that the installation can be scripted: the Python packages of SpineLib/requirements.txt and wxPython (pip, into
Slicer's own Python), and the Slicer extensions SlicerIGT and SlicerVMTK (Extensions Manager). Writes slicer_setup_log.json
next to this script. Environment variable GCZRL_SPINETOOLKIT: root of the SpineToolkit checkout (pinned commit 62f39cf)."""
import json
import os
import sys
import time
import traceback

import slicer

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = {"slicer_version": slicer.app.applicationVersion, "slicer_revision": slicer.app.revision, "python": sys.version, "steps": []}


def step(name, fn):
    t0 = time.time()
    try:
        res = fn()
        LOG["steps"].append({"step": name, "ok": True, "result": str(res), "seconds": round(time.time() - t0, 1)})
    except Exception as e:  # noqa: BLE001
        LOG["steps"].append({"step": name, "ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:],
                             "seconds": round(time.time() - t0, 1)})
    with open(os.path.join(HERE, "slicer_setup_log.json"), "w", encoding="utf-8") as fh:
        json.dump(LOG, fh, indent=1)


root = os.environ["GCZRL_SPINETOOLKIT"]
req = open(os.path.join(root, "SpineLib", "requirements.txt"), encoding="utf-8").read()
step("pip_install requirements.txt", lambda: slicer.util.pip_install(req))
step("pip_install wxPython", lambda: slicer.util.pip_install("wxPython"))
em = slicer.app.extensionsManagerModel()
em.interactive = False
step("update extension metadata", lambda: em.updateExtensionsMetadataFromServer(True, True))
for ext in ("SlicerIGT", "SlicerVMTK"):
    step(f"install extension {ext}", lambda ext=ext: em.downloadAndInstallExtensionByName(ext, True, True))
step("installed extensions", lambda: list(em.installedExtensions))


def versions():
    import importlib.metadata as md
    out = {}
    for p in ("open3d", "pyacvd", "pyvista", "scikit-spatial", "scikit-image", "scikit-learn", "seaborn", "pandas", "scipy", "numpy",
              "matplotlib", "wxPython", "vtk"):
        try:
            out[p] = md.version(p)
        except Exception:  # noqa: BLE001
            out[p] = None
    return out


step("package versions", versions)
slicer.app.exit(0)
