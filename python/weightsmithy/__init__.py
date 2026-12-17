"""WeightSmithy Python shim: train elsewhere, patch here.

Thin wrapper over the Rust CLI binary. See `_core` for details.
"""

from ._core import (
    WeightSmithyError,
    apply_mode,
    console_main,
    diff_recipe,
    export_lora,
    find_binary,
    generate_real,
    hub_fetch,
    import_lora,
    load_mode,
    push_mode,
    run_cli,
    run_json,
    save_mode,
    verify,
)

__version__ = "0.1.0"

__all__ = [
    "WeightSmithyError",
    "apply_mode",
    "console_main",
    "diff_recipe",
    "export_lora",
    "find_binary",
    "generate_real",
    "hub_fetch",
    "import_lora",
    "load_mode",
    "push_mode",
    "run_cli",
    "run_json",
    "save_mode",
    "verify",
]
