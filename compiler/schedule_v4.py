# shim (2026-11-24): the single source of truth is ../schedule_v4.py; this file only re-exports it so that scripts
# that put compiler/ first on sys.path do not load a stale copy.  The root module is loaded under its own
# name so that identity checks (isinstance, module globals such as LITE) see one module.
import os as _os, sys as _sys, importlib.util as _ilu
_root = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
_m = _sys.modules.get("schedule_v4")
if _m is None or _os.path.abspath(getattr(_m, "__file__", "")) == _os.path.abspath(__file__):
    _spec = _ilu.spec_from_file_location("schedule_v4", _os.path.join(_root, "schedule_v4.py"))
    _m = _ilu.module_from_spec(_spec); _sys.modules["schedule_v4"] = _m; _spec.loader.exec_module(_m)
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
