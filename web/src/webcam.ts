export function startWebcam(
  video: HTMLVideoElement,
  onFrame: (b64: string) => void,
  fps = 10,
  onDenied?: (err: unknown) => void,
): () => void {
  const canvas = document.createElement("canvas");
  canvas.width = 256; canvas.height = 256;
  const ctx = canvas.getContext("2d")!;
  let timer: number | undefined;
  let stopped = false;
  let tracks: MediaStreamTrack[] = [];

  // Declining the camera prompt, or an insecure/embedded context with no
  // mediaDevices at all, rejects this promise. Unhandled, that surfaced as an
  // unhandled rejection and left the caller with no way to know sensing never
  // started -- the showcase in particular needs to fall back rather than sit on
  // an empty dashboard.
  Promise.resolve()
    .then(() => navigator.mediaDevices.getUserMedia({ video: true }))
    .then((stream) => {
      if (stopped) { stream.getTracks().forEach((t) => t.stop()); return; }
      tracks = stream.getTracks();
      video.srcObject = stream;
      return video.play();
    })
    .then(() => {
      if (stopped || !tracks.length) return;
      timer = window.setInterval(() => {
        ctx.drawImage(video, 0, 0, 256, 256);
        onFrame(canvas.toDataURL("image/jpeg", 0.6).split(",")[1]);
      }, 1000 / fps);
    })
    .catch((err) => onDenied?.(err));

  return () => {
    stopped = true;
    if (timer) clearInterval(timer);
    // Release the camera: without this the indicator light stays on after the
    // condition unmounts, which participants read as still being recorded.
    tracks.forEach((t) => t.stop());
  };
}
