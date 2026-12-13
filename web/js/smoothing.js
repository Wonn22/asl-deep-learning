

export class ProbabilitySmoother {
  constructor(window = 5, threshold = 0.6) {
    this.window = window;
    this.threshold = threshold;
    this.values = [];
  }

  reset() {
    this.values = [];
  }

  update(probabilities) {
    this.values.push(probabilities);
    if (this.values.length > this.window) this.values.shift();
    const average = probabilities.map((_, i) => this.values.reduce((sum, v) => sum + v[i], 0) / this.values.length);
    let index = 0;
    average.forEach((p, i) => { if (p > average[index]) index = i; });
    const confidence = average[index];
    return { probabilities: average, index, confidence, visible: confidence >= this.threshold };
  }
}

export const AMBIGUOUS_MARGIN = 0.2;

export function ranking(probabilities) {
  return probabilities.map((_, i) => i).sort((a, b) => probabilities[b] - probabilities[a]);
}

export function labelWithRunnerUp(probabilities, names, index, margin = AMBIGUOUS_MARGIN) {
  const runnerUp = ranking(probabilities).find((i) => i !== index);
  if (probabilities[index] - probabilities[runnerUp] < margin) return `${names[index]} / ${names[runnerUp]}`;
  return names[index];
}
