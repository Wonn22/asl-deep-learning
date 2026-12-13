
import * as THREE from '../vendor/three/three.module.min.js';
import { loadModelHand, POSES } from './model_hand.js';

const css = (name) => new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim());
const CYCLE_MS = 2800;
const FINGER_DELAY = [0.05, 0.09, 0.13, 0.17, 0];

export function createShowcase(onLetter) {
  const motion = window.Motion;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(28, 1, 0.1, 100);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb9a6ff, 1.5));
  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(-2, 3, 4);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xe9e2ff, 1.6);
  rim.position.set(3, 1, -3);
  scene.add(rim);

  const rig = new THREE.Group();
  scene.add(rig);
  let model = null;
  loadModelHand({ skin: css('--skin'), cuff: css('--lilac') }).then((loaded) => {
    model = loaded;
    model.root.position.y = -0.85;
    rig.add(model.root);
    paint();
  }).catch((error) => console.error('Hand model failed to load', error));

  const view = { w: 0, h: 0 };
  const lean = { x: 0, y: 0, tx: 0, ty: 0 };
  const fx = { wave: 0, punch: 0, enter: 1 };
  let values = POSES[0].values.slice();
  let index = 0;
  let controls = [];
  let timer = 0;

  const posed = (g) => model?.setGroup(g, values.slice(g * 4, g * 4 + 4));
  const paint = () => { for (let g = 0; g < 5; g++) posed(g); };

  function spring(from, to, onUpdate, options = {}) {
    if (!motion || reduced) { onUpdate(to); return null; }
    return motion.animate(from, to, { type: 'spring', stiffness: 190, damping: 12, onUpdate, ...options });
  }

  function goTo(next) {
    controls.forEach((c) => c?.stop());
    index = next;
    const from = values.slice();
    const target = POSES[next].values;
    onLetter?.(POSES[next].letter);
    controls = [0, 1, 2, 3, 4].map((g) => spring(0, 1, (t) => {
      for (let k = g * 4; k < g * 4 + 4; k++) values[k] = from[k] + (target[k] - from[k]) * t;
      posed(g);
    }, { delay: FINGER_DELAY[g] }));
    controls.push(spring(0.1, 0, (v) => { fx.punch = v; }, { stiffness: 260, damping: 8 }));
    controls.push(spring(fx.wave, next === 0 ? 1 : 0, (v) => { fx.wave = v; }, { stiffness: 90, damping: 14 }));
  }

  function enter() {
    spring(1, 0, (v) => { fx.enter = v; }, { stiffness: 80, damping: 11 });
    paint();
  }

  window.addEventListener('pointermove', (event) => {
    lean.tx = (event.clientX / window.innerWidth) * 2 - 1;
    lean.ty = (event.clientY / window.innerHeight) * 2 - 1;
  }, { passive: true });

  function layout(w, h) {
    view.w = w;
    view.h = h;
    const wide = w > 860;
    const handPx = wide ? h * 0.74 : Math.min(w * 0.5, h * 0.24);
    const dist = ((3.3 * h) / handPx / 2) / Math.tan(THREE.MathUtils.degToRad(14));
    camera.aspect = w / h;
    camera.position.set(0, 0, dist);
    camera.clearViewOffset();
    camera.setViewOffset(w, h, (wide ? -0.22 : -0.12) * w, wide ? 0 : -(0.28 - 0.5) * h, w, h);
    camera.updateProjectionMatrix();
  }

  return {
    setRunning(on) {
      clearInterval(timer);
      if (!on) return;
      goTo(0);
      enter();
      if (!reduced) timer = setInterval(() => { if (!document.hidden) goTo((index + 1) % POSES.length); }, CYCLE_MS);
    },
    render(renderer, w, h, now) {
      if (w !== view.w || h !== view.h) layout(w, h);
      lean.x += (lean.tx - lean.x) * 0.06;
      lean.y += (lean.ty - lean.y) * 0.06;
      const drift = reduced ? 0 : 1;
      rig.position.y = Math.sin(now * 0.0013) * 0.07 * drift - fx.enter * 0.5;
      rig.rotation.y = (Math.sin(now * 0.0007) * 0.28 + lean.x * 0.45) * drift - fx.enter * 1.6;
      rig.rotation.x = (lean.y * 0.22 + Math.sin(now * 0.0009) * 0.05) * drift;
      rig.rotation.z = Math.sin(now * 0.011) * 0.2 * fx.wave * drift;
      rig.scale.setScalar((1 + fx.punch) * (1 - fx.enter * 0.55));
      renderer.render(scene, camera);
    },
  };
}
