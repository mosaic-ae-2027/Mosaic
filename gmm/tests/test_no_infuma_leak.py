"""Guard: the shipped gmm package drops the old "infuma" name entirely (AC-1.1).

Scans every file under the ``gmm`` package (all extensions, not just .py) plus
its public exports for any ``infuma``/``InfUMA``/``INFUMA``/``Infuma`` token. A
prior rename covered only a subset of extensions and missed a bash completion
file; this test makes that class of miss impossible to reintroduce.
"""

import os
import re

import gmm

_PATTERN = re.compile(r"infuma", re.IGNORECASE)


def _package_dir():
    return os.path.dirname(os.path.abspath(gmm.__file__))


def test_no_infuma_token_anywhere_in_package():
    pkg = _package_dir()
    offenders = []
    for root, _dirs, files in os.walk(pkg):
        if "__pycache__" in root:
            continue
        for fname in files:
            if fname.endswith((".pyc", ".pyo", ".so")):
                continue
            path = os.path.join(root, fname)
            if _PATTERN.search(fname):
                offenders.append(f"{path} (filename)")
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    for lineno, line in enumerate(fh, 1):
                        if _PATTERN.search(line):
                            offenders.append(f"{path}:{lineno}: {line.strip()}")
            except OSError:
                continue
    assert not offenders, "residual 'infuma' references found:\n" + "\n".join(offenders)


def test_public_api_has_no_infuma_symbol():
    assert not [s for s in gmm.__all__ if "infuma" in s.lower()]
