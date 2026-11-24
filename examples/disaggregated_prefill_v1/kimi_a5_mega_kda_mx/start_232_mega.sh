#!/usr/bin/env bash
set -eo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$here/mega-kda-env.sh"
exec python3 -u "$here/launch_232_mega.py" "$@"
