'''Source-checkout CLI shim for the training-input binding validator.

The validator and its CLI live in :mod:`qalam_train_guard.binding` (standard
library only, with no qalam_ocr package imports).  This module keeps the
historical direct-script entry point working from a source checkout::

    python scripts/qalam_train_input_binding.py --config CONFIG --data-root DIR \
        --output REPORT

It resolves the repository ``src`` directory from its own location, imports the
package module through the normal import machinery, re-exports
``bind_training_inputs`` and ``main``, and forwards legacy private-helper reads
(used by the focused tests) to the core module.  The library never imports this
script, and this shim never re-implements, weakens, or bypasses validation.
'''

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[1] / 'src'
if str(_SRC) not in sys.path:
    # Direct script execution puts ``scripts`` on sys.path, not the checkout's
    # ``src``; add it so the package import below needs no PYTHONPATH.
    sys.path.insert(0, str(_SRC))

_core = importlib.import_module('qalam_train_guard.binding')

bind_training_inputs = _core.bind_training_inputs
main = _core.main

__all__ = ['bind_training_inputs', 'main']


def __getattr__(name: str) -> Any:
    '''Return a legacy private helper from the core, or raise AttributeError.'''
    try:
        return getattr(_core, name)
    except AttributeError:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}') from None


if __name__ == '__main__':
    raise SystemExit(main())
