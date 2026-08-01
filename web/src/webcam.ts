export function startWebcam(
  video: HTMLVideoElement,
  onFrame: (b64: string) => void,
  fps = 10,
): () => void {
  const canvas = document.createElement("canvas");
  canvas.width = 256; canvas.height = 256;
  const ctx = canvas.getContext("2d")!;
  let timer: number | undefined;
  navigator.mediaDevices.getUserMedia({ video: true }).then((stream) => {
    video.srcObject = stream;
    video.play();
    timer = window.setInterval(() => {
      ctx.drawImage(video, 0, 0, 256, 256);
      onFrame(canvas.toDataURL("image/jpeg", 0.6).split(",")[1]);
    }, 1000 / fps);
  });
  return () => { if (timer) clearInterval(timer); };
}
