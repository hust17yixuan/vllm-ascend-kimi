#!/usr/bin/env bash
# Apply the guide's patch and the ordinary-projection adaptation to the baseline worktree.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tree="${1:?Pass the existing clean A5 source worktree at fd82c5175e.}"
pkg=/mnt/share/m00938124/mega-kda-mx-install/20261124-dbd51b5a
expected=e983bac6775bd2767a1321d76dec7d89a2c8e5f8
test "$(git -C "$tree" rev-parse HEAD)" = fd82c5175eb2d470bae137b10777034faafb8aa2
git -C "$tree" diff --quiet
git -C "$tree" diff --cached --quiet
(cd "$pkg" && sha256sum -c SHA256SUMS)
git -C "$tree" apply --check --index --exclude=vllm_ascend/ops/kimi_kda.py "$pkg/vllm-ascend-23002.patch"
git -C "$tree" apply --check --index "$here/ordinary-kda.patch"
git -C "$tree" apply --index --exclude=vllm_ascend/ops/kimi_kda.py "$pkg/vllm-ascend-23002.patch"
git -C "$tree" apply --index "$here/ordinary-kda.patch"
git -C "$tree" apply --check --index "$here/full-kda.patch"
git -C "$tree" apply --index "$here/full-kda.patch"
test "$(git -C "$tree" write-tree)" = "$expected"
git -C "$tree" commit -s -m "Integrate the full MegaRecurrentKda ordinary decode path"
