# Builds the whole study deployment (frontend + model server) into one image,
# served from one process/port so participants can run the study from their
# own rooms via a single public URL. See RUN_ON_LAPTOP.md for the local dev
# workflow this replaces for hosted sessions.

FROM node:20-slim AS webbuild
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.11-slim AS runtime
WORKDIR /app

# opencv/mediapipe runtime libs (headless box has no GUI stack).
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 libxcb1 libxrender1 libsm6 libxext6 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only torch: the default PyPI wheel pulls CUDA libraries that roughly
# 10x the image size and are useless on a CPU-only free host.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# Only what server/multitask_app.py's import chain and model loading touch at
# runtime -- not eager/ (training), tests/, docs/, or the DAiSEE data package.
COPY model/ ./model/
COPY server/ ./server/
COPY ar/ ./ar/
COPY config/ ./config/
COPY results/eager/per_dimension_models/ ./results/eager/per_dimension_models/
COPY results/eager/deep_binary_thresholded.json ./results/eager/deep_binary_thresholded.json
COPY results/eager/gpu_checkpoints/deployed_multitask.pt ./results/eager/gpu_checkpoints/deployed_multitask.pt
COPY --from=webbuild /web/dist ./web/dist

ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn server.multitask_app:app --host 0.0.0.0 --port ${PORT}"]
