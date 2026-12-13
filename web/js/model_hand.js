

import * as THREE from '../vendor/three/three.module.min.js';
import { GLTFLoader } from '../vendor/three/loaders/GLTFLoader.js';

const rad = THREE.MathUtils.degToRad;

const FIST = [88, 102, 58];
const pose = (letter, fingers, thumb) => ({ letter, values: [...fingers.flat(), ...thumb] });
const flat = (s) => [0, 0, 0, s];
const TUCK = [-3, 0, 4, 8];
const curl = (finger) => [...FIST, TUCK[finger]];

export const POSES = [
  pose('Halo', [flat(8), flat(2), flat(-4), flat(-10)], [0, 0, 0, 0]),
  pose('A', [curl(0), curl(1), curl(2), curl(3)], [-22, 6, 10, 10]),
  pose('B', [flat(0), flat(0), flat(0), flat(0)], [-50, 42, 30, 22]),
  pose('L', [flat(2), curl(1), curl(2), curl(3)], [8, 0, 0, 0]),
  pose('V', [flat(16), flat(-10), curl(2), curl(3)], [-38, 36, 26, 18]),
  pose('Y', [curl(0), curl(1), curl(2), flat(-16)], [8, 0, 0, 0]),
];

const FINGER_BONES = ['index', 'middle', 'ring', 'pinky'];
const HAND_HEIGHT = 1.95;

export async function loadModelHand({ skin, cuff }) {
  const gltf = await new GLTFLoader().loadAsync(new URL('../assets/model/hand.glb', import.meta.url).href);
  const root = new THREE.Group();

  const frame = new THREE.Group();
  frame.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, -1, 0), new THREE.Vector3(1, 0, 0)));
  frame.add(gltf.scene);
  root.add(frame);

  const bones = {};
  gltf.scene.traverse((o) => {
    if (o.isBone) bones[o.name] = o;
    if (o.isSkinnedMesh) {
      o.frustumCulled = false;
      o.material = new THREE.MeshStandardMaterial({ color: skin, roughness: 0.5, metalness: 0 });
    }
  });
  const rest = Object.fromEntries(Object.entries(bones).map(([name, b]) => [name, b.quaternion.clone()]));

  root.updateMatrixWorld(true);
  const wrist = bones.wrist.getWorldPosition(new THREE.Vector3());
  const tip = bones['middle-finger-tip'].getWorldPosition(new THREE.Vector3());
  frame.scale.setScalar(HAND_HEIGHT / wrist.distanceTo(tip));
  frame.position.sub(wrist.multiplyScalar(frame.scale.x));

  const sleeve = new THREE.Mesh(new THREE.CapsuleGeometry(0.34, 0.18, 8, 28), new THREE.MeshStandardMaterial({ color: cuff, roughness: 0.6 }));
  sleeve.position.y = -0.1;
  sleeve.scale.z = 0.8;
  root.add(sleeve);

  const restPos = Object.fromEntries(Object.entries(bones).map(([n, b]) => [n, b.position.clone()]));

  const across = restPos['pinky-finger-metacarpal'].clone().sub(restPos['index-finger-metacarpal']);
  const along = restPos['middle-finger-metacarpal'].clone().sub(restPos.wrist);
  const X = across.clone().sub(along.clone().multiplyScalar(across.dot(along) / along.lengthSq())).normalize();
  const Z = X.clone().cross(along.normalize()).normalize();
  const cum = new THREE.Quaternion();
  const part = new THREE.Quaternion();
  const offset = new THREE.Vector3();

  function turnOf(turns) {
    const q = new THREE.Quaternion();
    for (const [axis, deg] of turns) {
      part.setFromAxisAngle(axis, rad(deg));
      q.premultiply(part);
    }
    return q;
  }

  function poseChain(names, turns) {
    cum.identity();
    names.forEach((name, i) => {
      const bone = bones[name];
      if (i === 0) bone.position.copy(restPos[name]);
      else bone.position.copy(bones[names[i - 1]].position).add(offset.copy(restPos[name]).sub(restPos[names[i - 1]]).applyQuaternion(cum));
      if (turns[i]) cum.premultiply(turnOf(turns[i]));
      bone.quaternion.copy(cum).multiply(rest[name]);
    });
  }

  const swingAxis = new THREE.Vector3();

  function setGroup(index, [a, b, c, d]) {
    if (index < 4) {
      const f = FINGER_BONES[index];
      poseChain(
        [`${f}-finger-phalanx-proximal`, `${f}-finger-phalanx-intermediate`, `${f}-finger-phalanx-distal`, `${f}-finger-tip`],
        [[[Z, d], [X, a]], [[X, b]], [[X, c]], null],
      );
    } else {
      swingAxis.copy(X).applyAxisAngle(Z, rad(a));
      const bend = (deg) => [[swingAxis.clone(), deg]];
      poseChain(
        ['thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip'],
        [[[Z, a], [X, b]], bend(c), bend(d), null],
      );
    }
  }

  return { root, setGroup, dispose() { root.traverse((o) => o.geometry?.dispose?.()); } };
}
