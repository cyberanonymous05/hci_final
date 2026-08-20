# Running the study server on Lightning AI Studio

Free tier: ~22 GPU-hours/month on a T4, no credit card. The study (15
participants x 15 min) is ~3.75 GPU-hours, comfortably inside that even with
pilots. `server/deep_infer.py` auto-detects CUDA and switches to a faster
refresh stride on GPU, so this is faster than any CPU free tier.

Lightning's UI moves fast enough that exact button labels below might drift —
if something doesn't match what you see, screenshot it and I'll adjust.

## 1. Create a Studio

- Sign up at lightning.ai (no card needed for the free plan).
- New Studio -> pick a GPU machine type, **T4** (cheapest against your free
  credits). Studios open as a browser-based VS Code-like IDE with an
  integrated terminal — everything below runs in that terminal exactly like
  a normal Linux box.

## 2. Get the code

```bash
git clone https://github.com/cyberanonymous05/hci_final.git
cd hci_final
git checkout hci_improvement
```

## 3. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Lightning's GPU images usually ship a CUDA-matched torch already; check:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU seen')"
```
If `False`, reinstall against the box's CUDA version (check with `nvidia-smi`):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## 4. System libs for mediapipe/opencv

```bash
sudo apt-get update && sudo apt-get install -y libgl1 libglib2.0-0 libgomp1
```

## 5. Build the frontend

```bash
sudo apt-get install -y nodejs npm
cd web && npm install && npm run build && cd ..
```

`server/multitask_app.py` auto-mounts `web/dist` at `/` if present — same
origin as `/health` and `/ws`, no CORS needed.

## 6. Check the checkpoint came through

```bash
ls -la results/eager/gpu_checkpoints/deployed_multitask.pt   # ~48MB
```
It's a normal tracked file now, so the `git clone` in step 2 already brought
it down.

## 7. Start the server

```bash
uvicorn server.multitask_app:app --host 0.0.0.0 --port 8000
```

Check locally in a second terminal tab:
```bash
curl -s localhost:8000/health
```
Must show `"deep_arm": true` and all four dimensions in `adapting_dimensions`.

## 8. Expose the port publicly

In the Studio's sidebar look for **Ports** (sometimes under a "Plugins" panel)
— add port `8000`, mark it public, and Lightning gives you a stable
`https://...lightning.ai`-style public URL routed to that port (this is a
first-class Studio feature — no separate tunnel tool needed, unlike the
Cloudflare-tunnel plan in `docs/DEPLOY_GPU_TUNNEL.md`). Use that URL as
`{BASE_URL}` in `docs/study_materials/participant_order_sheet_n15.md`.

If Lightning puts the app behind its own reverse proxy, confirm WebSocket
upgrades pass through by testing `/ws` specifically, not just `/health` — a
plain HTTP proxy that isn't WebSocket-aware would break the live adaptation
even though `/health` looks fine. Test:
```bash
curl -s https://<your-public-url>/health
```
then actually open the study page in a browser (not curl, since `/ws` needs
a real WebSocket client) and confirm the interface reacts to your face before
trusting the link.

## 9. Mind the free-hour budget

Studios likely bill GPU-hours while running, whether or not a participant is
actively connected. Don't leave it running idle for days — start it shortly
before your collection window and stop it after, so 22 hours/month covers
pilots + the real 15 participants with room to spare. If it also has a
serverless auto-sleep-on-idle mode, a sleeping Studio means the first
participant to hit a stale link gets a cold-start delay or an error — worth
doing one pilot run right before opening links to real participants each day,
to confirm it's actually warm.

## Fallback

If Lightning's WebSocket routing or free-hour limits turn out not to work
for this, `docs/DEPLOY_GPU_TUNNEL.md` (personal Linux GPU box + Cloudflare
Tunnel) covers the identical server with no platform-specific proxy layer to
debug.
