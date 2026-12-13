

const WRIST = 0;
const MIDDLE_MCP = 9;
const FINGERTIPS = [4, 8, 12, 16, 20];
const PALM_POINTS = [0, 5, 9, 13, 17];
const MIN_PALM = 1e-4;

const TIP_PAIRS = [];
for (let i = 0; i < FINGERTIPS.length; i++) {
  for (let j = i + 1; j < FINGERTIPS.length; j++) TIP_PAIRS.push([i, j]);
}

export function featureDim(withDistances) {
  return 63 + (withDistances ? TIP_PAIRS.length + FINGERTIPS.length : 0);
}

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export function landmarkFeatures(landmarks, left, aspect, withDistances) {
  const sign = left ? -1 : 1;
  let pts = landmarks.map((p) => [sign * p.x * aspect, p.y, p.z * aspect]);
  const [wx, wy, wz] = pts[WRIST];
  pts = pts.map(([x, y, z]) => [x - wx, y - wy, z - wz]);
  const palm = Math.max(Math.hypot(...pts[MIDDLE_MCP]), MIN_PALM);
  pts = pts.map(([x, y, z]) => [x / palm, y / palm, z / palm]);

  const features = pts.flat();
  if (withDistances) {
    const tips = FINGERTIPS.map((i) => pts[i]);
    const centre = [0, 1, 2].map((axis) => PALM_POINTS.reduce((sum, i) => sum + pts[i][axis], 0) / PALM_POINTS.length);
    for (const [i, j] of TIP_PAIRS) features.push(dist(tips[i], tips[j]));
    for (const tip of tips) features.push(dist(tip, centre));
  }
  return features;
}

export class LandmarkMLP {
  constructor(document) {
    if (document.schema !== 'landmark_mlp_web_v1') throw new Error('Unsupported model file');
    this.classNames = document.class_names;
    this.withDistances = document.with_distances;
    this.layers = document.layers;
  }

  static async load(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Model download failed (${response.status})`);
    return new LandmarkMLP(await response.json());
  }

  logits(features) {
    let x = features;
    this.layers.forEach((layer, index) => {
      const last = index === this.layers.length - 1;
      x = layer.w.map((row, o) => {
        let sum = layer.b[o];
        for (let i = 0; i < row.length; i++) sum += row[i] * x[i];
        return last ? sum : Math.max(0, sum);
      });
    });
    return x;
  }

  predict(landmarks, left, aspect) {
    const out = this.logits(landmarkFeatures(landmarks, left, aspect, this.withDistances));
    const peak = Math.max(...out);
    const exps = out.map((v) => Math.exp(v - peak));
    const total = exps.reduce((a, b) => a + b, 0);
    return exps.map((v) => v / total);
  }
}
