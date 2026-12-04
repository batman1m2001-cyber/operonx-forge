# Run forge on your own machine (forge.operonx.dev)

Forge holds keys that bill you (RunPod, R2) and your Infisical login. Run it only on a machine where
you alone have root.

Three processes:

```
browser → Cloudflare tunnel → gate (127.0.0.1:8770, password) → forge ui (127.0.0.1:8765)
```

## 1. Code and secrets

```bash
git clone https://github.com/batman1m2001-cyber/operonx-forge && cd operonx-forge
uv sync                      # or: python -m venv .venv && .venv/bin/pip install -e .
infisical login              # .infisical.json already points at the forge project
infisical run --env dev -- .venv/bin/forge ps      # proves the keys work: "no forge pods running"
```

Forge reads these secrets from Infisical (dev):

- `RUNPOD_API_KEY`
- `RUNPOD_SERVE_KEY`
- `HF_TOKEN`
- `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`
- `FORGE_UI_PASSWORD`: at least 16 characters; the gate refuses to start without it.
- `GITHUB_TOKEN`: optional; needed to add private repos.

Runs and models live in R2, so nothing is lost by moving machines. Projects are cloned again from
git on first use.

## 2. Services (systemd)

Install them as `/etc/systemd/system/forge-ui.service` and `/etc/systemd/system/forge-gate.service`.
Replace `/path/to/operonx-forge` with the real path.

```ini
[Unit]
Description=forge ui on 127.0.0.1:8765 (reached only through the gate)
After=network-online.target

[Service]
WorkingDirectory=/path/to/operonx-forge
Environment=HOME=/root
ExecStart=/usr/bin/infisical run --env dev --silent -- /path/to/operonx-forge/.venv/bin/forge ui --port 8765 --no-open
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```ini
[Unit]
Description=password gate (127.0.0.1:8770) in front of forge ui
After=network-online.target forge-ui.service

[Service]
WorkingDirectory=/path/to/operonx-forge
Environment=HOME=/root
ExecStart=/usr/bin/infisical run --env dev --silent -- /usr/bin/python3 /path/to/operonx-forge/deploy/gate.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
systemctl daemon-reload && systemctl enable --now forge-ui forge-gate
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8770/    # 401 = the gate asks for the password
```

`Environment=HOME=/root` is there so `infisical run` finds the login of the user who ran
`infisical login`. If you logged in as another user, use that user's home instead, or run the
service as that user.

## 3. Tunnel

Make a new tunnel on the home machine; do not copy the old server's tunnel credentials.

```bash
cloudflared tunnel login
cloudflared tunnel create forge-home
cloudflared tunnel route dns --overwrite-dns forge-home forge.operonx.dev
```

`~/.cloudflared/config.yml`:

```yaml
tunnel: forge-home
credentials-file: /root/.cloudflared/<tunnel-id>.json
ingress:
  - hostname: forge.operonx.dev
    service: http://127.0.0.1:8770
  - service: http_status:404
```

Then run it as a service: `cloudflared service install`, or a unit running `cloudflared tunnel run forge-home`.

## Checks after a restart

- `forge ps` shows no stray pods.
- The top bar shows the daily cap.
- Pod sessions live in memory: a restart forgets open sessions. Their pods still stop on their own
  (idle stop and deadline run inside the pod).

## 4. The operonx.dev product page

A static page in `site/` (index.html + img/). Serve it with any static server, e.g.
`python3 -m http.server 8810 --bind 127.0.0.1 --directory site`, and add a tunnel rule
`hostname: operonx.dev → http://127.0.0.1:8810` above the 404 fallback.
