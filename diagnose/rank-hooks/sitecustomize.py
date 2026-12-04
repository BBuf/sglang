"""Diagnostic process injection. A normal interpreter loads no SGLang or torch here."""
import os

if os.environ.get("B200_BCG_AUDIT_DIR"):
    from bcg_audit_hooks import activate

    activate()
