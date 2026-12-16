#!/usr/bin/env bash
# Publish team-web/ to https://drones.16-76-185-174.sslip.io (plan.html = the work plan).
# Edit team-web/*.html and run this again: same links, new content (no-cache, so a reload shows it).
set -euo pipefail
HOST=ec2-user@16.76.185.174
KEY=~/.ssh/kakabot-exchange.pem
cd "$(dirname "$0")/.."
tar -czf /tmp/team-web.tgz -C team-web . -C "$PWD/deploy" team.caddy
scp -i "$KEY" -q /tmp/team-web.tgz "$HOST":/tmp/
ssh -i "$KEY" "$HOST" '
  rm -rf /tmp/team-web && mkdir /tmp/team-web && tar -xzf /tmp/team-web.tgz -C /tmp/team-web &&
  sudo install -m 644 /tmp/team-web/team.caddy /etc/caddy/sites/team.caddy && rm /tmp/team-web/team.caddy &&
  sudo rm -rf /srv/drones-team && sudo cp -r /tmp/team-web /srv/drones-team &&
  sudo find /srv/drones-team -type d -exec chmod 755 {} + && sudo find /srv/drones-team -type f -exec chmod 644 {} + &&
  sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null &&
  sudo systemctl reload caddy && rm -rf /tmp/team-web /tmp/team-web.tgz && echo deployed'
echo "https://drones.16-76-185-174.sslip.io/plan.html"
