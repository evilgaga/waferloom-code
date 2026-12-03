# shim (2026-11-24): the single source of truth is ../dataflow.py; this file only re-exports it so that scripts
# that put compiler/ first on sys.path do not load a stale copy.  The root module is loaded under its own
# name so that identity checks (isinstance, module globals such as LITE) see one module.
import os as _os, sys as _sys, importlib.util as _ilu
_root = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
_m = _sys.modules.get("dataflow")
if _m is None or _os.path.abspath(getattr(_m, "__file__", "")) == _os.path.abspath(__file__):
    _spec = _ilu.spec_from_file_location("dataflow", _os.path.join(_root, "dataflow.py"))
    _m = _ilu.module_from_spec(_spec); _sys.modules["dataflow"] = _m; _spec.loader.exec_module(_m)
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
