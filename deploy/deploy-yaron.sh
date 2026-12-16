#!/usr/bin/env bash
# Yaron's own folder on the drone site:  https://cave.16-76-185-174.sslip.io/yaron/
#
#   bash deploy/deploy-yaron.sh            # uploads ./yaron-web/  (create it, put index.html etc. inside)
#   bash deploy/deploy-yaron.sh some/dir   # uploads another folder
#
# The folder is MIRRORED: what is not in your local folder is removed from the server folder.
# Connects as user "yaron" with your own key (~/.ssh/id_ed25519, override with KEY=...).
# It can write only /srv/cave-yaron, so it can never touch Ori's pages (/srv/cave) or other apps.
set -euo pipefail
HOST=yaron@16.76.185.174
KEY=${KEY:-~/.ssh/id_ed25519}
cd "$(dirname "$0")/.."
DIR=${1:-yaron-web}
[ -d "$DIR" ] || { echo "no folder '$DIR' - create it and put index.html in it"; exit 1; }
tar -czf - -C "$DIR" . | ssh -i "$KEY" "$HOST" '
  find /srv/cave-yaron -mindepth 1 -delete &&
  tar -xzf - --no-same-owner --no-same-permissions -C /srv/cave-yaron &&
  chmod -R a+rX /srv/cave-yaron && echo uploaded'
echo "https://cave.16-76-185-174.sslip.io/yaron/"
