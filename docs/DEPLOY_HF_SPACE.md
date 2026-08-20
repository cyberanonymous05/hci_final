> **Superseded.** As of ~mid-2026 Hugging Face moved the Docker SDK behind a
> paid plan (Static-only stays free); this plan no longer works without
> payment. Use `docs/DEPLOY_GPU_TUNNEL.md` instead (a GPU Linux box +
> Cloudflare Tunnel, free, no card). Left here for the same-origin
> static-mount + CORS-avoidance reasoning, which is still accurate and used
> by that doc too.

# Hosting the study on a free public URL (Hugging Face Spaces)

One process, one URL, no CORS: `server/multitask_app.py` now serves the built
frontend itself (`web/dist`) alongside `/health`, `/ws`, and the yoked-trace
queue (`/trace`, `/trace/next`) — see the mount at the bottom of that file and
`web/src/apiConfig.ts`. Hugging Face Spaces was picked over Render/Fly/Railway
because its free CPU tier (16GB RAM, no card required) is the only one with
headroom for torch + mediapipe + opencv; Vercel/Netlify were not needed since
there's nothing to split across two hosts.

## 1. One-time setup

```bash
pip install -U huggingface_hub
huggingface-cli login          # paste a token from huggingface.co/settings/tokens (write access)
```

Create the Space at huggingface.co/new-space:
- SDK: **Docker**
- Hardware: free CPU tier
- Visibility: your call (Public is simplest for participants with no login)

This gives you a git remote, e.g. `https://huggingface.co/spaces/<you>/<space-name>`.

## 2. Push the code

From the project root:

```bash
git remote add hf https://huggingface.co/spaces/<you>/<space-name>
git lfs install
git lfs track "results/eager/gpu_checkpoints/*.pt"   # the 50MB checkpoint needs LFS
git add .gitattributes
git add Dockerfile .dockerignore server/ model/ ar/ config/ web/ \
        results/eager/per_dimension_models/ \
        results/eager/deep_binary_thresholded.json \
        results/eager/gpu_checkpoints/deployed_multitask.pt
git commit -m "Deploy: study server + frontend for hosted human evaluation"
git push hf HEAD:main
```

HF builds the Dockerfile automatically. First build is slow (torch install)
— watch progress in the Space's "Logs" tab. Once it says the app is running,
your URL is `https://<you>-<space-name>.hf.space`.

## 3. Verify before sending any participant links

```bash
curl -s https://<you>-<space-name>.hf.space/health
```

Must show `"deep_arm": true` and all four dimensions in `adapting_dimensions`.
If `deep_arm` is false, the checkpoint didn't make it into the image — check
the LFS push actually uploaded 50MB (`git lfs ls-files` should list it) and
that the Dockerfile's `COPY results/eager/gpu_checkpoints/...` line matches.

Then open `https://<you>-<space-name>.hf.space/?study=1&condition=static&pid=test&passage=dla&skipcheck=1`
in a browser and confirm the task actually loads.

## 4. Send participant links

Use `docs/study_materials/participant_order_sheet_n15.md`, substituting your
real Space URL for `{BASE_URL}`.

## Notes / limits of the free tier

- **The camera frame itself is sent to the server**, not just extracted
  features (`server/multitask_app.py`'s `/ws` decodes a base64 JPEG per
  frame) — true for local dev too, but now the frame crosses the public
  internet to your Space over TLS rather than staying on localhost. Worth
  knowing before sending the link out, independent of the consent-process
  question.
- The yoked-trace queue (`/trace`) is in-memory. If the Space restarts mid-run
  (redeploy, or HF-side maintenance) any trace nobody has consumed yet is
  lost — a best-effort backup is appended to `results/study_traces.jsonl`
  inside the container, but that file does not survive a rebuild either, only
  a simple restart. For 15 participants over one sitting this is unlikely to
  matter; don't push a new commit to the Space mid-session.
- Free CPU Spaces do not sleep the way Render's free tier does, but they are
  still shared infrastructure — expect the per-frame WebSocket round trip to
  be slower than the localhost numbers in the protocol doc. If it feels
  laggy enough to affect the task, that's worth noting as a deviation in
  session notes.
