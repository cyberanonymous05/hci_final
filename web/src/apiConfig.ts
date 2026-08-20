// Where the model server (server/multitask_app.py) lives.
//
// Dev (`npm run dev`): Vite serves the frontend on :5173, uvicorn serves the
// backend separately on :8000 -- unchanged from before.
//
// Production build: server/multitask_app.py mounts the built frontend and
// serves it from the same origin as /health and /ws (see its StaticFiles
// mount), specifically so a remote deploy needs no CORS configuration and no
// hardcoded hostname. wss:// is required (not ws://) because a page loaded
// over https refuses to open an insecure ws:// socket.
const SAME_ORIGIN = import.meta.env.PROD;

export const WS_URL = SAME_ORIGIN
  ? `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`
  : "ws://localhost:8000/ws";

export const HEALTH_URL = SAME_ORIGIN
  ? `${location.protocol}//${location.host}/health`
  : "http://localhost:8000/health";
