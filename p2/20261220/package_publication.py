#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parents[1]
MANIFEST = ROOT / "paper/RELEASE_MANIFEST_20261220.json"
REQUIRED_Q1Q6_FILES = (
    "p2/20261217/results_p8182_joint/analysis.json",
    "p2/20261217/results_p8182_joint/numbers.csv",
    "p2/20261217/results_p8182_joint/report.md",
    "p2/20261217/results_p8182_joint/fig_q1_recovered_split.png",
    "p2/20261217/results_p8182_joint/fig_q1_recovered_split.pdf",
    "p2/20261217/results_p8182_joint/fig_q6_training_seed_budget.png",
    "p2/20261217/results_p8182_joint/fig_q6_training_seed_budget.pdf",
)
EXTRA_WORKSPACE_FILES = (
    "论文/NMI_MainText_主线重构_20261220.md",
    "论文/NMI_MainText_主线重构_20261220.tex",
    "论文/NMI_MainText_主线重构_20261220.pdf",
    "论文/NMI_Preprint_Review_20261220.pdf",
    "论文/NMI_Preprint_FullPackage_20261220.pdf",
    "论文/SUPPLEMENT_主线重构_20261220.md",
    "论文/SUPPLEMENT_主线重构_20261220.pdf",
    "论文/PREPRINT_CHECKLIST_20261220.md",
    "论文/ARXIV_SUBMISSION_METADATA_20261220.md",
    "交接文档/current_progress.md",
    "交接文档/research_status.json",
    "交接文档/规模的两道门_组会汇报_主线重构_20261220.pptx",
    "交接文档/规模的两道门_组会汇报_主线重构_20261220.pdf",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--allow-pending", action="store_true")
    args = ap.parse_args()
    out_dir = args.out_dir.resolve()
    if out_dir.exists():
        raise SystemExit(f"output exists; refusing overwrite: {out_dir}")
    if subprocess.run(["git", "diff", "--quiet"], cwd=ROOT).returncode != 0:
        raise SystemExit("tracked working-tree changes present")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0:
        raise SystemExit("staged changes present")
    head = git_output("rev-parse", "HEAD")
    if len(head) != 40 or any(c not in "0123456789abcdef" for c in head):
        raise SystemExit(f"invalid Git HEAD: {head}")
    missing_required = [rel for rel in REQUIRED_Q1Q6_FILES if not (ROOT / rel).is_file()]
    if missing_required and not args.allow_pending:
        raise SystemExit(f"missing required Q1/Q6 release artifact: {missing_required[0]}")
    assert_command = [sys.executable, str(ROOT / "p2/20261220/assert_mainline_numbers.py")]
    if args.allow_pending:
        assert_command.append("--allow-pending")
    subprocess.run(assert_command, check=True)

    manifest = json.loads(MANIFEST.read_text())
    manifest_paths = {entry["path"] for entry in manifest["files"]}
    missing_manifest = sorted(set(REQUIRED_Q1Q6_FILES) - manifest_paths)
    if missing_manifest and not args.allow_pending:
        raise SystemExit(f"Q1/Q6 artifacts missing from release manifest: {missing_manifest}")
    sources: dict[str, Path] = {}
    expected: dict[str, str] = {}
    for entry in manifest["files"]:
        rel = entry["path"]
        path = ROOT / rel
        if not path.is_file():
            raise SystemExit(f"missing manifest file: {path}")
        if sha256(path) != entry["sha256"]:
            raise SystemExit(f"manifest hash mismatch: {rel}")
        sources[rel] = path
        expected[rel] = entry["sha256"]
    manifest_rel = str(MANIFEST.relative_to(ROOT))
    sources[manifest_rel] = MANIFEST
    expected[manifest_rel] = sha256(MANIFEST)
    mirrored_paper_files = (
        "NMI_MainText_主线重构_20261220.md",
        "NMI_MainText_主线重构_20261220.tex",
        "NMI_MainText_主线重构_20261220.pdf",
        "NMI_Preprint_Review_20261220.pdf",
        "NMI_Preprint_FullPackage_20261220.pdf",
        "SUPPLEMENT_主线重构_20261220.md",
        "SUPPLEMENT_主线重构_20261220.pdf",
        "PREPRINT_CHECKLIST_20261220.md",
        "ARXIV_SUBMISSION_METADATA_20261220.md",
    )
    for name in mirrored_paper_files:
        repo_path = ROOT / "paper" / name
        workspace_path = WORKSPACE / "论文" / name
        if repo_path.is_file() and workspace_path.is_file() and sha256(repo_path) != sha256(workspace_path):
            raise SystemExit(f"root/repository paper mismatch: {name}")
    repo_ppt = ROOT / "paper/规模的两道门_组会汇报_主线重构_20261220.pptx"
    workspace_ppt = WORKSPACE / "交接文档/规模的两道门_组会汇报_主线重构_20261220.pptx"
    if repo_ppt.is_file() and workspace_ppt.is_file() and sha256(repo_ppt) != sha256(workspace_ppt):
        raise SystemExit("root/repository PPT mismatch")
    for rel in EXTRA_WORKSPACE_FILES:
        path = WORKSPACE / rel
        if not path.is_file():
            raise SystemExit(f"missing workspace file: {path}")
        sources[rel] = path
        expected[rel] = sha256(path)

    out_dir.mkdir(parents=True)
    for rel, src in sorted(sources.items()):
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if sha256(dst) != expected[rel]:
            raise SystemExit(f"copy hash mismatch: {rel}")
    (out_dir / "GIT_HEAD.txt").write_text(head + "\n")
    sum_lines = []
    for rel in sorted(sources):
        sum_lines.append(f"{expected[rel]}  {rel}")
    sum_lines.append(f"{sha256(out_dir / 'GIT_HEAD.txt')}  GIT_HEAD.txt")
    (out_dir / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n")

    tar_path = out_dir.with_name(out_dir.name + ".tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        for path in sorted(out_dir.rglob("*")):
            if path.is_file():
                tf.add(path, arcname=str(path.relative_to(out_dir)), recursive=False)
    print(json.dumps({
        "git_head": head,
        "files": len(sources) + 1,
        "sha256_records": len(sum_lines),
        "package_dir": str(out_dir),
        "tar": str(tar_path),
        "tar_bytes": tar_path.stat().st_size,
        "tar_sha256": sha256(tar_path),
    }, indent=2))


if __name__ == "__main__":
    main()
