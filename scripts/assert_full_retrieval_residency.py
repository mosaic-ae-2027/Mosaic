"""Persist and require complete four-shard GPU residency at a startup gate."""
import argparse
import json
from pathlib import Path
import urllib.request


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = args.base_url.rstrip("/") + "/api/v1/admin/snapshot?include_cluster_stats=false&include_chunk_free=true&include_adapter_stats=false"
    with opener.open(url, timeout=60) as response:
        snapshot = json.load(response)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(snapshot, indent=2) + "\n")
    evicted, load = snapshot.get("evicted_lists", {}), snapshot.get("shard_load", {})
    if len(evicted) != 4 or any(evicted.values()) or sorted(load.values()) != [1024] * 4:
        raise SystemExit("full initial GPU residency verification failed")
    print("4096 lists resident across four GPUs; zero off-GPU lists")
