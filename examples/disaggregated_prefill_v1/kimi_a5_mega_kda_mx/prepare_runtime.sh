#!/usr/bin/env bash
# Apply the guide's patch and the ordinary-projection adaptation to the baseline worktree.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tree="${1:?Pass the existing clean A5 source worktree at fd82c5175e.}"
pkg=/mnt/share/m00938124/mega-kda-mx-install/20261124-bf57ff79
expected=e75ff71eb68bcab57525ec8464be310d62d5bcc9
test "$(git -C "$tree" rev-parse HEAD)" = fd82c5175eb2d470bae137b10777034faafb8aa2
git -C "$tree" diff --quiet
git -C "$tree" diff --cached --quiet
(cd "$pkg" && sha256sum -c SHA256SUMS)
git -C "$tree" apply --check --index --exclude=vllm_ascend/ops/kimi_kda.py "$pkg/vllm-ascend-23002.patch"
git -C "$tree" apply --check --index "$here/ordinary-kda.patch"
git -C "$tree" apply --index --exclude=vllm_ascend/ops/kimi_kda.py "$pkg/vllm-ascend-23002.patch"
git -C "$tree" apply --index "$here/ordinary-kda.patch"
test "$(git -C "$tree" write-tree)" = "$expected"
git -C "$tree" commit -s -m "Integrate MegaKDA MX on the ordinary KDA projection path"
