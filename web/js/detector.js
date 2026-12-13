
import { FilesetResolver, HandLandmarker } from '../vendor/mediapipe/vision_bundle.mjs';

const WASM_DIR = new URL('../vendor/mediapipe/wasm', import.meta.url).href;
const MODEL_URL = new URL('../model/hand_landmarker.task', import.meta.url).href;

export const HAND_CONNECTIONS = HandLandmarker.HAND_CONNECTIONS;

export async function createLandmarker(runningMode = 'VIDEO') {
  const fileset = await FilesetResolver.forVisionTasks(WASM_DIR);
  return HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL_URL },
    runningMode,
    numHands: 1,
  });
}

export function readHand(result) {
  if (!result.landmarks?.length) return null;
  const handedness = result.handedness ?? result.handednesses;
  const label = handedness?.[0]?.[0]?.categoryName ?? null;
  return { landmarks: result.landmarks[0], left: label === 'Left', label };
}

export class CameraError extends Error {}

export async function openCamera(video) {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    throw new CameraError('Kamera hanya bisa dipakai lewat https:// atau http://localhost. Buka halaman ini dari alamat tersebut.');
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (error) {
    const messages = {
      NotAllowedError: 'Izin kamera ditolak. Klik ikon kamera/gembok di address bar, izinkan kamera, lalu coba lagi.',
      NotFoundError: 'Kamera tidak ditemukan. Sambungkan webcam lalu coba lagi.',
      NotReadableError: 'Kamera sedang dipakai aplikasi lain. Tutup aplikasi itu lalu coba lagi.',
    };
    throw new CameraError(messages[error.name] ?? `Kamera tidak bisa dibuka (${error.name}).`);
  }
  video.srcObject = stream;
  await video.play();
  return stream;
}
