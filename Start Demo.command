#!/bin/sh
set -eu
demo_root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "$demo_root/demo" "$@"
