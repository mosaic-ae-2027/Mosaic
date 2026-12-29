#!/usr/bin/env python3
"""Verify frozen inputs and executor code without reading the 80+ GiB index."""
import argparse
import hashlib
import json
from pathlib import Path
from offline import ROOT, write_json, digest

p = argparse.ArgumentParser()
p.add_argument('--base', type=Path, required=True)
a = p.parse_args()
base = a.base.resolve()
checked = {}

def verify(path, expected):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, f'Frozen input or executor changed: {path}'
    checked[str(path.relative_to(ROOT))] = actual

manifest = json.loads((base / 'offline/manifest.json').read_text())
for path, expected in manifest['hashes'].items():
    verify(path, expected)
protocol = json.loads((base / 'live_protocol.json').read_text())
for name, expected in protocol['sha256'].items():
    source = ROOT / 'experiments/faiss_program_aware' / name
    # suite.py hashes the canonical JSON encoding of source text.
    assert digest(source.read_text()) == expected, source
    checked[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
for report_path in (base / 'live').glob('*/report.json'):
    assert json.loads(report_path.read_text())['code_sha256'] == protocol['sha256']['live.py'], report_path
for filename in ['data_plane_sources.json', 'loaded_python_sources.json', 'loaded_faiss_libraries.json']:
    snapshot = base / filename
    if snapshot.exists():
        for path, value in json.loads(snapshot.read_text()).items():
            verify(path, value if isinstance(value, str) else value['sha256'])
prior = json.loads((base / 'index_stat_before.json').read_text())
st = Path(prior['path']).stat()
assert (st.st_size, st.st_mtime_ns, st.st_ino) == (prior['size'], prior['mtime_ns'], prior['inode'])
write_json(base / 'provenance_validation.json', {
    'valid': True, 'sha256_verified_files': checked,
    'index_size_mtime_inode_unchanged': True,
    'index_verification_limit': 'Metadata identity only; no full-content hash of the large index.'})
print('PROVENANCE_VERIFIED', len(checked), 'files; index metadata unchanged')
