# Running the study server on a GPU Linux box + Cloudflare Tunnel

Free, no signup, no card. `server/deep_infer.py` auto-detects CUDA
(`torch.cuda.is_available()`) and even switches to a faster refresh stride
(10 frames vs 32 on CPU), so this is strictly better than any 512MB free
hosting tier — it's the same server already verified working on this Mac,
just faster.

## 1. Get the code onto the GPU box

```bash
git clone https://github.com/cyberanonymous05/hci_final.git
cd hci_final
git checkout hci_improvement
```

## 2. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Torch will pull whatever CUDA build matches pip's default resolution. Check it actually sees the GPU before going further:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU seen')"
```

If that prints `False`, torch installed CPU-only — reinstall matching your
driver's CUDA version, e.g.:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

(check `nvidia-smi` for your driver's max supported CUDA version first, pick
the matching `cuXXX` index).

## 3. lightgbm — Linux is fine

The macOS OpenMP conflict noted in `requirements.txt` is a macOS-only issue
(both torch and the lightgbm pip wheel bundle `libomp.dylib`). On Linux,
`pip install lightgbm` (already in requirements.txt) works normally — no
conda needed. If you hit an OpenMP-related import error anyway:

```bash
sudo apt-get install -y libgomp1
```

## 4. mediapipe / opencv runtime libs

```bash
sudo apt-get update && sudo apt-get install -y libgl1 libglib2.0-0
```

## 5. Build the frontend

```bash
sudo apt-get install -y nodejs npm   # or use nvm if you want a specific Node version
cd web
npm install
npm run build
cd ..
```

This produces `web/dist/`, which `server/multitask_app.py` auto-mounts at
`/` if present (see the bottom of that file) — same origin as `/health` and
`/ws`, no CORS needed.

## 6. Verify the checkpoint made it

```bash
ls -la results/eager/gpu_checkpoints/deployed_multitask.pt
```

Should show ~48MB. It's a normal tracked file in the repo now (not gitignored,
not LFS), so `git clone` above should have brought it down already.

## 7. Start the server

```bash
source .venv/bin/activate
uvicorn server.multitask_app:app --host 0.0.0.0 --port 8000
```

Check locally first:
```bash
curl -s localhost:8000/health
```
Must show `"deep_arm": true` and all four dimensions in `adapting_dimensions`.

## 8. Cloudflare Tunnel

```bash
# Debian/Ubuntu:
curl -L --output cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
sudo dpkg -i cloudflared.deb

# then, with the server from step 7 still running:
cloudflared tunnel --url http://localhost:8000
```

It prints a public URL like `https://random-words-1234.trycloudflare.com`.
That's `{BASE_URL}` for `docs/study_materials/participant_order_sheet_n15.md`.

**This is a "quick tunnel"**: free, no account, but the URL is only valid
while `cloudflared` keeps running, and changes if you restart it. Keep both
the `uvicorn` process (step 7) and the `cloudflared` process (this step)
running in two terminals (or `tmux`/`screen`) for the entire time you're
collecting data. If the machine sleeps, reboots, or loses network, the URL
dies — for a scale-to-many-hours-unattended study, disable sleep
(`systemctl mask sleep.target suspend.target` or the desktop equivalent) on
this box for the collection window.

## 9. Verify end-to-end before sending links

```bash
curl -s https://random-words-1234.trycloudflare.com/health
```
Same check as step 7, now over the public URL. Then open
`https://random-words-1234.trycloudflare.com/?study=1&condition=static&pid=test&passage=dla&skipcheck=1`
in a browser and confirm the task loads and reacts.

## If you want a stable, unchanging URL across multiple sessions

Quick tunnels get a new random subdomain every restart. If the study runs
across more than one sitting and you don't want to re-send links each time,
that needs a **named tunnel**, which requires a free Cloudflare account and
a domain you control (Cloudflare Registrar domains start around $10/yr, or
use one you already own). Ask if you want that set up — for a single
sitting the quick tunnel above is enough and needs neither.
