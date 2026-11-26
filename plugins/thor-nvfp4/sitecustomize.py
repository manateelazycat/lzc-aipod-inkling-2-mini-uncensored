"""Thin sitecustomize wrapper for the Thor NVFP4 runtime adapter plugin.

Loaded when PYTHONPATH=/opt/inkling-plugin:/opt/inkling-overlay is set.
1. Executes the base image's /opt/inkling-overlay/sitecustomize.py first so all
   verified Thor sm_110a overlays (inkling_thor, kv12s, pfuse, dfbytes, vcap,
   vattn, rsfix, etc.) arm in their exact canonical order.
2. When INKLING_THOR_PRECISION=nvfp4 (or INKLING_THOR_NVFP4=1), installs the
   Thor SM110a online NVFP4 adapter for dense projections (qkvr, wo_ud) and
   the target LM head.
"""
import importlib.util
import os
import sys

_prec = os.environ.get("INKLING_THOR_PRECISION", "").strip().lower()
_nv4_flag = os.environ.get("INKLING_THOR_NVFP4", "").strip().lower()
_nv4_enabled = _prec == "nvfp4" or _nv4_flag not in ("", "0", "off", "none", "false", "no")

if _nv4_enabled:
    # NVFP4-branch defaults set before base sitecustomize loads inkling_thor/dfbytes.
    # BF16 branch never enters this block (zero impact on BF16).
    os.environ.setdefault("INKLING_THOR_DRAFT_NVFP4", "mlp_o_hot")
    os.environ.setdefault("INKLING_THOR_DRAFT_NVFP4_MAX_M", "16")

_BASE_SC = "/opt/inkling-overlay/sitecustomize.py"
if os.path.isfile(_BASE_SC):
    _spec = importlib.util.spec_from_file_location("_inkling_base_sitecustomize", _BASE_SC)
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)

if _nv4_enabled:
    try:
        import inkling_thor_nvfp4

        inkling_thor_nvfp4.install()
    except BaseException as _exc:  # noqa: BLE001
        sys.stderr.write(f"[inkling-thor-nvfp4 pid={os.getpid()}] FATAL at startup: {_exc!r}\n")
        sys.stderr.flush()
        os._exit(78)
