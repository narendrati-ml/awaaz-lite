"""Merge features-shard*/ train preparations into features/ (same acoustic schema, disjoint ids)."""
import json, os, sys
from pathlib import Path

root = Path(sys.argv[1])
target = root / "features"
(target / "train").mkdir(parents=True, exist_ok=True)
rows, rejected = [], 0
for shard in sorted(root.glob("features-shard*")):
    meta = json.loads((shard / "train.preparation.json").read_text())
    assert meta["complete"], f"{shard} is not complete"
    assert json.loads((shard / "features.json").read_text()) == json.loads((target / "features.json").read_text())
    for line in (shard / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            source, destination = shard / row["path"], target / row["path"]
            if not destination.exists():
                os.link(source, destination)
            rows.append(line)
    rejected += meta["rejected"]
assert len({json.loads(r)["id"] for r in rows}) == len(rows), "duplicate ids across shards"
(target / "train.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
(target / "train.preparation.json").write_text(json.dumps({"identity": {"merged_from": sorted(str(s) for s in root.glob("features-shard*"))},
                                                           "complete": True, "accepted": len(rows), "rejected": rejected}))
print(f"merged {len(rows)} train rows ({rejected} rejected)")
