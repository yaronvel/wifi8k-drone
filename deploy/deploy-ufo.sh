#!/usr/bin/env bash
# Publish the view-only flight console relay to https://ufo.16-76-185-174.sslip.io
# The push token is real/ufo/.secrets/relay_token (gitignored); the server keeps it in /etc/ufo-relay.env.
set -euo pipefail
HOST=ec2-user@16.76.185.174
KEY=~/.ssh/kakabot-exchange.pem
cd "$(dirname "$0")/.."
TOKEN=$(cat real/ufo/.secrets/relay_token)
node --check deploy/ufo-relay/server.mjs
scp -i "$KEY" -q deploy/ufo-relay/server.mjs deploy/ufo-relay/ufo.caddy deploy/ufo-relay/ufo-relay.service "$HOST":/tmp/
printf 'UFO_TOKEN=%s\n' "$TOKEN" | ssh -i "$KEY" "$HOST" '
  set -e
  id uforelay >/dev/null 2>&1 || sudo useradd -r -s /sbin/nologin uforelay
  sudo install -m 600 -o root /dev/stdin /etc/ufo-relay.env
  sudo mkdir -p /opt/ufo-relay /var/lib/ufo-relay && sudo chown uforelay /var/lib/ufo-relay
  sudo install -m 644 /tmp/server.mjs /opt/ufo-relay/server.mjs
  sudo install -m 644 /tmp/ufo-relay.service /etc/systemd/system/ufo-relay.service
  sudo install -m 644 /tmp/ufo.caddy /etc/caddy/sites/ufo.caddy
  rm -f /tmp/server.mjs /tmp/ufo-relay.service /tmp/ufo.caddy
  sudo systemctl daemon-reload && sudo systemctl enable -q ufo-relay && sudo systemctl restart ufo-relay
  sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null && sudo systemctl reload caddy
  sleep 1; curl -s -o /dev/null -w "local %{http_code}\n" http://127.0.0.1:3600/state'
echo "https://ufo.16-76-185-174.sslip.io/"
