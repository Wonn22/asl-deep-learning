

import * as THREE from '../vendor/three/three.module.min.js';
import { createShowcase } from './showcase.js';

const TIPS = [4, 8, 12, 16, 20];
const css = (name) => new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim());

export function createHandScene(canvas, connections, { onLetter } = {}) {
  const TONES = { neutral: css('--butter'), good: css('--mint'), bad: css('--coral') };
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(0, 1, 1, 0, -4000, 4000);
  scene.add(new THREE.AmbientLight(0xffffff, 0.8));
  const sun = new THREE.DirectionalLight(0xffffff, 1.5);
  sun.position.set(-0.5, 0.8, 1);
  scene.add(sun);

  const boneMat = new THREE.MeshLambertMaterial({ color: TONES.neutral, emissive: TONES.neutral, emissiveIntensity: 0.6 });
  const jointMat = new THREE.MeshLambertMaterial({ color: css('--ink') });
  const tipColor = css('--lilac');
  const tipMat = new THREE.MeshLambertMaterial({ color: tipColor, emissive: tipColor, emissiveIntensity: 0.5 });
  const sphere = new THREE.SphereGeometry(1, 18, 12);
  const tube = new THREE.CylinderGeometry(1, 1, 1, 12, 1);
  const joints = Array.from({ length: 21 }, (_, i) => {
    const mesh = new THREE.Mesh(sphere, TIPS.includes(i) ? tipMat : jointMat);
    scene.add(mesh);
    return mesh;
  });
  const bones = connections.map(() => {
    const mesh = new THREE.Mesh(tube, boneMat);
    scene.add(mesh);
    return mesh;
  });

  const show = createShowcase(onLetter);
  const state = { pulseAt: -1e9, w: 1, h: 1, active: false, idle: false, points: null, aspect: 16 / 9, tone: 'neutral', raf: 0 };
  const color = TONES.neutral.clone();
  const up = new THREE.Vector3(0, 1, 0);
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();

  function resize() {
    const w = canvas.clientWidth || 1;
    const h = canvas.clientHeight || 1;
    if (w === state.w && h === state.h) return;
    state.w = w;
    state.h = h;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false);
    camera.right = w;
    camera.top = h;
    camera.updateProjectionMatrix();
  }

  function livePoints(landmarks) {
    const { w, h, aspect } = state;
    const scale = Math.max(w / aspect, h);
    const dw = scale * aspect;
    const dh = scale;
    const ox = (w - dw) / 2;
    const oy = (h - dh) / 2;
    return landmarks.map((p) => [w - (ox + p.x * dw), h - (oy + p.y * dh), -p.z * dw]);
  }

  function place(points) {
    const grow = 1 + 0.4 * Math.exp(-(performance.now() - state.pulseAt) / 160);
    const palm = (Math.hypot(points[5][0] - points[17][0], points[5][1] - points[17][1]) || 40) * grow;
    joints.forEach((mesh, i) => {
      mesh.position.set(...points[i]);
      mesh.scale.setScalar(Math.max(3, palm * (TIPS.includes(i) ? 0.125 : 0.095)));
    });
    bones.forEach((mesh, i) => {
      const { start, end } = connections[i];
      a.set(...points[start]);
      b.set(...points[end]);
      const len = a.distanceTo(b) || 1;
      mesh.position.copy(a).add(b).multiplyScalar(0.5);
      mesh.quaternion.setFromUnitVectors(up, b.clone().sub(a).normalize());
      mesh.scale.set(Math.max(2, palm * 0.06), len, Math.max(2, palm * 0.06));
    });
  }

  function frame(now) {
    state.raf = requestAnimationFrame(frame);
    resize();
    if (!state.points && state.idle) {
      show.render(renderer, state.w, state.h, now);
      return;
    }
    const points = state.points;
    joints.forEach((m) => { m.visible = Boolean(points); });
    bones.forEach((m) => { m.visible = Boolean(points); });
    color.lerp(TONES[state.tone], 0.25);
    boneMat.color.copy(color);
    boneMat.emissive.copy(color);
    if (points) place(points);
    renderer.render(scene, camera);
  }

  return {

    setHand(landmarks, aspect) {
      state.aspect = aspect || state.aspect;
      state.points = landmarks ? livePoints(landmarks) : null;
    },
    setIdle(on) {
      if (on === state.idle) return;
      state.idle = on;
      show.setRunning(on);
    },
    setTone(tone) { state.tone = tone in TONES ? tone : 'neutral'; },
    pulse() { state.pulseAt = performance.now(); },
    setActive(on) {
      if (on === state.active) return;
      state.active = on;
      if (on) state.raf = requestAnimationFrame(frame);
      else { cancelAnimationFrame(state.raf); renderer.clear(); }
    },
  };
}
