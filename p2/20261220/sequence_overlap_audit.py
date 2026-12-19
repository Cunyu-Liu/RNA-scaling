#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "results_protocol_audit"
OUT = DATA / "sequence_overlap_audit.json"
COMP = (3, 2, 1, 0)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seq_key(ids):
    return tuple(int(x) for x in ids)


def revcomp_key(ids):
    return tuple(COMP[int(x)] for x in reversed(ids))


def seq_hash(ids):
    return hashlib.sha256(bytes(int(x) for x in ids)).hexdigest()


def summarize(rows):
    lengths = [len(r["ids"]) for r in rows]
    return {
        "n": len(rows),
        "length_min": min(lengths),
        "length_median": statistics.median(lengths),
        "length_max": max(lengths),
        "unique_sequences": len({seq_key(r["ids"]) for r in rows}),
        "unique_ids": len({r["id"] for r in rows}),
    }


def main():
    test_path = DATA / "bprna_test150_records.json"
    ts0_path = DATA / "bprna_ts0_records.json"
    test = json.loads(test_path.read_text())
    ts0 = json.loads(ts0_path.read_text())

    test_seq = {seq_key(r["ids"]) for r in test}
    ts0_seq = {seq_key(r["ids"]) for r in ts0}
    test_rc = {revcomp_key(r["ids"]) for r in test}
    ts0_rc = {revcomp_key(r["ids"]) for r in ts0}
    test_ids = {r["id"] for r in test}
    ts0_ids = {r["id"] for r in ts0}

    exact = sorted(test_seq & ts0_seq)
    rc_direct = sorted(test_seq & ts0_rc)
    rc_reverse = sorted(test_rc & ts0_seq)

    report = {
        "inputs": {
            str(test_path.relative_to(HERE.parents[2])): sha256(test_path),
            str(ts0_path.relative_to(HERE.parents[2])): sha256(ts0_path),
        },
        "test150": summarize(test),
        "bprna_ts0": summarize(ts0),
        "id_overlap": len(test_ids & ts0_ids),
        "exact_sequence_overlap": len(exact),
        "reverse_complement_overlap_test_to_ts0": len(rc_direct),
        "reverse_complement_overlap_ts0_to_test": len(rc_reverse),
        "exact_overlap_sha256": [seq_hash(list(x)) for x in exact],
        "pass": len(exact) == 0 and len(rc_direct) == 0 and len(rc_reverse) == 0,
        "scope": "Parsed P2.65 records after ACGU encoding, non-ACGU removal and 256-nt truncation.",
    }
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["pass"]:
        raise SystemExit("sequence overlap audit failed")


if __name__ == "__main__":
    main()
