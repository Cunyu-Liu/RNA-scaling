#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="$(cd "$ROOT/../.." && pwd)"
NAME="规模的两道门_组会汇报_主线重构_20261220"
PPT="$ROOT/paper/$NAME.pptx"
PDF="$ROOT/paper/$NAME.pdf"
SOFFICE="$(command -v soffice || command -v libreoffice || true)"
if [[ -z "$SOFFICE" ]]; then
  echo "soffice/libreoffice not found" >&2
  exit 1
fi
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
"$SOFFICE" "-env:UserInstallation=file://$TMP/profile" --headless --convert-to pdf --outdir "$TMP" "$PPT"
GENERATED="$TMP/$NAME.pdf"
if [[ ! -s "$GENERATED" ]]; then
  echo "PDF rendering failed: $GENERATED" >&2
  exit 1
fi
cp "$GENERATED" "$PDF"
cp "$PPT" "$WORKSPACE/交接文档/$NAME.pptx"
cp "$PDF" "$WORKSPACE/交接文档/$NAME.pdf"
cp "$PPT" "$WORKSPACE/论文/$NAME.pptx"
cp "$PDF" "$WORKSPACE/论文/$NAME.pdf"
sha256sum "$PPT" "$PDF"
