

export const LETTERS = 'ABCDEFGHIKLMNOPQRSTUVWXY'.split('');
const CONFUSION_GROUPS = ['MN', 'ASET', 'PQ', 'UVR', 'GH', 'KV'];
export const HINTS = {
  M: 'M = jempol di bawah 3 jari', N: 'N = jempol di bawah 2 jari',
  P: 'P = seperti K, menunjuk ke bawah', Q: 'Q = seperti G, menunjuk ke bawah',
  G: 'G = telunjuk & jempol menyamping', H: 'H = telunjuk & tengah menyamping',
  A: 'A = kepalan, jempol di sisi telunjuk', S: 'S = kepalan, jempol melintang di depan',
  E: 'E = ujung jari menekuk ke telapak, jempol di depan',
  T: 'T = jempol menyelip di antara telunjuk dan tengah',
  U: 'U = telunjuk & tengah rapat dan tegak', V: 'V = telunjuk & tengah terbuka',
  R: 'R = telunjuk menyilang di depan tengah', K: 'K = telunjuk tegak, jempol di antara jari',
};
export const GENERIC_HINT = 'Coba cocokkan posisi jari dengan bentuk huruf ASL.';
const MAX_DT = 0.25;
const FINISHED = ['CORRECT', 'WRONG', 'SKIPPED'];

export const hintFor = (letter) => HINTS[String(letter).toUpperCase()] ?? GENERIC_HINT;
export const isFinished = (state) => FINISHED.includes(state);

const sameGroup = (a, b) => CONFUSION_GROUPS.some((group) => group.includes(a) && group.includes(b));

export function generateQuestions(letters, count, rng = Math.random) {
  const pool = [...letters];
  if (count <= pool.length) {
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    return pool.slice(0, count);
  }
  const result = [];
  while (result.length < count) {
    const options = pool.filter((l) => l !== result[result.length - 1]);
    result.push(options[Math.floor(rng() * options.length)]);
  }
  return result;
}

export class QuestionState {
  constructor(target, { threshold = 0.6, holdSeconds = 0.8, timeLimit = 8, difficulty = 'normal', lenientMin = 0.3, decayFactor = 2 } = {}) {
    Object.assign(this, { target, threshold, holdSeconds, timeLimit, difficulty, lenientMin, decayFactor });
    this.state = 'WAITING_HAND';
    this.progress = 0;
    this.elapsed = 0;
    this.timeToCorrect = null;
    this.mostDetected = null;
    this.histogram = new Map();
  }

  criterionMet(probabilities, names) {
    const target = names.indexOf(this.target);
    const order = probabilities.map((_, i) => i).sort((a, b) => probabilities[b] - probabilities[a]);
    const p = probabilities[target];
    if (order[0] === target && p >= this.threshold) return true;
    return this.difficulty === 'lenient' && order.slice(0, 2).includes(target)
      && sameGroup(this.target, names[order[0]]) && p >= this.lenientMin;
  }

  update(dt, hasHand, probabilities = null, names = []) {
    dt = Math.min(MAX_DT, Math.max(0, dt));
    if (isFinished(this.state)) return this.state;
    if (this.state === 'WAITING_HAND') {
      if (!hasHand) return this.state;
      this.state = 'ASSESSING';
    }
    this.elapsed += dt;
    let met = false;
    if (hasHand && probabilities) {
      let top = 0;
      probabilities.forEach((p, i) => { if (p > probabilities[top]) top = i; });
      this.histogram.set(names[top], (this.histogram.get(names[top]) ?? 0) + 1);
      met = this.criterionMet(probabilities, names);
    }
    this.progress = met
      ? Math.min(1, this.progress + dt / this.holdSeconds)
      : Math.max(0, this.progress - dt / (this.holdSeconds * this.decayFactor));
    if (this.progress >= 1) {
      this.state = 'CORRECT';
      this.timeToCorrect = this.elapsed;
    } else if (this.elapsed >= this.timeLimit) {
      this.state = 'WRONG';
      this.mostDetected = this.#mostDetected();
    }
    return this.state;
  }

  skip() {
    if (!isFinished(this.state)) {
      this.state = 'SKIPPED';
      this.mostDetected = this.#mostDetected();
    }
    return this.state;
  }

  #mostDetected() {
    let best = null;
    for (const [label, count] of this.histogram) {
      if (label !== this.target && (best === null || count > best[1])) best = [label, count];
    }
    return best ? best[0] : null;
  }
}

export class QuizSession {
  constructor(letters, count, options = {}, rng = Math.random) {
    this.letters = letters;
    this.count = count;
    this.options = options;
    this.rng = rng;
    this.restart();
  }

  restart() {
    this.questions = generateQuestions(this.letters, this.count, this.rng);
    this.index = 0;
    this.score = 0;
    this.results = [];
    this.question = new QuestionState(this.questions[0], this.options);
  }

  record(result = this.question.state.toLowerCase()) {
    if (this.results.some((row) => row.index === this.index)) return null;
    const row = { index: this.index, target: this.question.target, result,
                  timeToCorrect: this.question.timeToCorrect, mostDetected: this.question.mostDetected };
    this.results.push(row);
    if (result === 'correct') this.score += 1;
    return row;
  }

  advance() {
    if (this.index + 1 >= this.questions.length) return false;
    this.index += 1;
    this.question = new QuestionState(this.questions[this.index], this.options);
    return true;
  }
}
