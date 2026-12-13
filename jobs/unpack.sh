#!/usr/bin/env bash
# Unpack one uploaded archive into this run's /kaggle/working (Modal: many-small-file uploads drop the
# connection, so upload a single .tar.gz and unpack it remotely). Env: ARCHIVE (path under /kaggle/input).
set -euo pipefail
: "${ARCHIVE:?}"
tar -xzf "$ARCHIVE" -C /kaggle/working
find /kaggle/working -maxdepth 2 | head
