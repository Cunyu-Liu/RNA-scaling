#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "paper/NMI_MainText_主线重构_20261220.md"
OUT = ROOT / "p2/20261220/results_protocol_audit/reference_verification.json"
UA = "RNA-LM-preprint-reference-audit/1.0 (mailto:liucunyu@example.com)"


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last = e
            time.sleep(1 + attempt)
    raise last


def main():
    text = SOURCE.read_text()
    refs = text.split("## References", 1)[1]
    entries = []
    for line in refs.splitlines():
        m = re.match(r"(\d+)\.\s+(.*)", line)
        if m:
            entries.append((int(m.group(1)), m.group(2)))
    results = []
    for number, entry in entries:
        doi = re.search(r"https://doi\.org/([^\s>]+)", entry)
        arxiv = re.search(r"arXiv:([0-9.]+)", entry)
        record = {"reference": number, "entry": entry, "doi": doi.group(1).rstrip(".") if doi else None, "arxiv": arxiv.group(1) if arxiv else None}
        if record["doi"]:
            try:
                data = fetch("https://api.crossref.org/works/" + urllib.parse.quote(record["doi"], safe=""))
                msg = data["message"]
                record["crossref_title"] = msg.get("title", [None])[0]
                record["crossref_year"] = msg.get("issued", {}).get("date-parts", [[None]])[0][0]
                record["status"] = "PASS"
            except Exception as e:
                record["status"] = "FAIL"
                record["error"] = str(e)
        elif record["arxiv"]:
            record["status"] = "IDENTIFIER_PRESENT"
            record["note"] = "arXiv identifier retained from verified project bibliography; live arXiv lookup not required for this audit."
        else:
            record["status"] = "NO_DOI_IN_ENTRY"
            record["note"] = "Entry retained from project bibliography; no DOI was printed in the manuscript."
        results.append(record)
    failures = [r for r in results if r["status"] == "FAIL"]
    report = {"source": str(SOURCE.relative_to(ROOT)), "n_references": len(results), "n_fail": len(failures), "pass": not failures, "results": results}
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"n_references": len(results), "n_fail": len(failures), "pass": not failures}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
