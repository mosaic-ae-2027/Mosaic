#!/usr/bin/env python3
"""Bundle accepted results, analysis code and small inputs; never includes the IVF index."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from offline import ROOT, write_json

p = argparse.ArgumentParser()
p.add_argument('--base', type=Path, required=True)
a = p.parse_args()
base = a.base.resolve()
assert json.loads((base / 'accepted_result.json').read_text())['valid']
assert json.loads((base / 'pipeline_state.json').read_text())['valid']
assert json.loads((base / 'provenance_validation.json').read_text())['valid']
readme = base / 'BUNDLE_README.md'
readme.write_text('''# Faiss Program-aware microbenchmark artifacts

The archive preserves repository-relative paths. Extract into a new directory.
Open results/faiss_program_aware/20260905/REPORT.md for the accepted results.
Figures are available as PNG, PDF, and editable SVG. CSV files contain the plotted data.

Included: experiment source, corrected coarse probes, small original query/embedding inputs,
frozen layouts, all final request traces, calibration, checks, resource samples and analysis.
Excluded: rejected preflights, the large IVF index, Faiss/CUDA binaries, Conda environments,
and unrelated repository files. This is an analysis artifact bundle, not a complete GPU runtime image.
Re-running the live suite requires the Faiss build, index and environment described in the experiment README.

To regenerate the principal plots from accepted observations in a Python environment with
NumPy and Matplotlib (without executing a GPU experiment):

    python3 experiments/faiss_program_aware/analyze.py --base results/faiss_program_aware/20260905
    python3 experiments/faiss_program_aware/extra_plots.py --base results/faiss_program_aware/20260905
    python3 experiments/faiss_program_aware/oracle_analysis.py --base results/faiss_program_aware/20260905
    python3 experiments/faiss_program_aware/queue_analysis.py --base results/faiss_program_aware/20260905

These commands overwrite derived analysis files only. The frozen original observations remain unchanged.
The packaged manifests record the original workspace paths; full live provenance verification
requires that original runtime and index. artifact_manifest.json records SHA-256 for each bundled file.
'''.replace('results/faiss_program_aware/20260905', str(base.relative_to(ROOT))))
files = set()
for directory in [ROOT / 'experiments/faiss_program_aware', *[base / n for n in [
        'analysis', 'offline', 'live', 'calibration', 'omp_diagnostics']]]:
    files.update(f for f in directory.rglob('*') if f.is_file() and '__pycache__' not in f.parts)
for pattern in ['*.json', '*.jsonl', '*.md', '*.log']:
    files.update(base.glob(pattern))
source = ROOT / json.loads((ROOT / 'experiments/faiss_program_aware/experiment.json').read_text())['source']
files.update(source / n for n in ['workloads.json', 'embeddings.npz', 'manifest.json'])
handoff = ROOT / 'docs/faiss-program-aware-microbench-20260905.md'
if handoff.exists():
    files.add(handoff)
manifest_path = base / 'artifact_manifest.json'
files.discard(manifest_path)
manifest = {}
for path in sorted(files):
    assert path.is_file() and path.is_relative_to(ROOT)
    manifest[str(path.relative_to(ROOT))] = {
        'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
write_json(manifest_path, {'files': manifest, 'large_index_and_runtime_included': False})
files.add(manifest_path)
archive = base / 'faiss_program_aware_artifacts.tar.gz'
with tarfile.open(archive, 'w:gz', compresslevel=5, dereference=True) as tar:
    for path in sorted(files):
        tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
with tarfile.open(archive, 'r:gz') as tar:
    for member in tar:
        expected = manifest.get(member.name)
        if expected:
            assert hashlib.sha256(tar.extractfile(member).read()).hexdigest() == expected['sha256'], member.name
sha = hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_suffix(archive.suffix + '.sha256').write_text(f'{sha}  {archive.name}\n')
print(json.dumps({'archive': str(archive), 'bytes': archive.stat().st_size,
                  'files': len(files), 'sha256': sha, 'verified': True}, indent=2))
