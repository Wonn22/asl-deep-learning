import { CameraError, HAND_CONNECTIONS, createLandmarker, openCamera, readHand } from './detector.js';
import { createHandScene } from './hand3d.js';
import { LandmarkMLP } from './features.js';
import { GENERIC_HINT, LETTERS, QuizSession, hintFor, isFinished } from './quiz.js';
import { ProbabilitySmoother, labelWithRunnerUp, ranking } from './smoothing.js';

const $ = (id) => document.getElementById(id);
const RESULT_MS = 1500;
const SMOOTH_WINDOW = 5;
const CONFIDENT = 0.6;
const PRETTY = { del: 'Hapus', space: 'Spasi' };
const pretty = (name) => PRETTY[name] ?? name;
const prettyLabel = (label) => label.split(' / ').map(pretty).join(' / ');

const video = $('video');
const scene = createHandScene($('scene'), HAND_CONNECTIONS, {
  onLetter(letter) {
    $('introLetter').textContent = letter;
    pop($('introLetter'));
  },
});
const choice = (name) => document.querySelector(`input[name="${name}"]:checked`).value;

const app = {
  mode: 'free', model: null, landmarker: null, ready: false,
  smoother: new ProbabilitySmoother(SMOOTH_WINDOW, CONFIDENT),
  quiz: null, resultUntil: 0, lastVideoTime: -1, lastTick: null, shownRef: null, lastLabel: null,
};

const refImage = (figure) => {
  const img = document.createElement('img');
  img.hidden = true;
  figure.prepend(img);
  return img;
};
const freeImg = refImage($('freeRef'));
const quizImg = refImage($('quizRef'));

function setRef(img, letter, alt) {
  if (!letter || !LETTERS.includes(letter)) {
    img.hidden = true;
    return false;
  }
  const src = `assets/letters/${letter}.jpg`;
  if (!img.src.endsWith(src)) img.src = src;
  img.alt = alt;
  img.hidden = false;
  return true;
}

async function start() {
  const button = $('startBtn');
  const note = $('coverNote');
  button.disabled = true;
  button.textContent = 'Memuat…';
  note.className = 'cover-note';
  note.textContent = 'Menyiapkan kamera dan model (sekitar 15 MB, hanya sekali).';
  try {
    const [model, landmarker] = await Promise.all([
      LandmarkMLP.load(new URL('../model/landmark_mlp.json', import.meta.url).href),
      createLandmarker('VIDEO'),
    ]);
    app.model = model;
    app.landmarker = landmarker;
    await openCamera(video);
    await new Promise((resolve) => (video.videoWidth ? resolve() : video.addEventListener('loadedmetadata', resolve, { once: true })));
    app.ready = true;
    syncView();
    renderFree(null, null);
    requestAnimationFrame(tick);
  } catch (error) {
    note.className = 'cover-note error';
    note.textContent = error instanceof CameraError ? error.message : `Gagal memulai: ${error.message}`;
    button.disabled = false;
    button.textContent = 'Coba lagi';
  }
}

function tick(now) {
  requestAnimationFrame(tick);
  if (app.mode === 'guide' || video.readyState < 2 || video.currentTime === app.lastVideoTime) return;
  app.lastVideoTime = video.currentTime;
  const dt = app.lastTick === null ? 0 : (now - app.lastTick) / 1000;
  app.lastTick = now;

  const hand = readHand(app.landmarker.detectForVideo(video, now));
  let smoothed = null;
  if (hand) {
    smoothed = app.smoother.update(app.model.predict(hand.landmarks, hand.left, video.videoWidth / video.videoHeight));
  } else {
    app.smoother.reset();
  }
  scene.setHand(hand?.landmarks, video.videoWidth / video.videoHeight);
  scene.setTone(toneOf());
  if (app.mode === 'quiz') stepQuiz(dt, now, hand, smoothed);
  else renderFree(hand, smoothed);
}

function labelOf(smoothed) {
  return labelWithRunnerUp(smoothed.probabilities, app.model.classNames, smoothed.index);
}

function toneOf() {
  const state = app.mode === 'quiz' && app.quiz && !$('quizPlay').hidden ? app.quiz.question.state : '';
  return state === 'CORRECT' ? 'good' : state === 'WRONG' || state === 'SKIPPED' ? 'bad' : 'neutral';
}

function pop(element) {
  element.classList.remove('pop');
  void element.offsetWidth;
  element.classList.add('pop');
}

const barRows = [];
for (let i = 0; i < 3; i++) {
  const row = document.createElement('li');
  row.innerHTML = '<span class="name"></span><div class="track"><div class="fill"></div></div><span class="pct"></span>';
  $('freeBars').append(row);
  barRows.push(row);
}

function renderFree(hand, smoothed) {
  const letter = $('freeLetter');
  const label = smoothed?.visible ? prettyLabel(labelOf(smoothed)) : '–';
  if (label !== app.lastLabel) {
    app.lastLabel = label;
    pop(letter);
  }
  letter.textContent = label;
  letter.classList.toggle('dim', !smoothed?.visible);
  letter.classList.toggle('long', label.length > 3);
  $('freeStatus').textContent = !app.ready ? 'Kamera belum menyala'
    : !hand ? 'Tidak ada tangan' : smoothed.visible ? 'Tangan terdeteksi' : 'Ragu — tahan bentuk lebih stabil';
  $('freeConf').textContent = smoothed ? `Keyakinan ${Math.round(smoothed.confidence * 100)}%` : '';

  const top = smoothed ? ranking(smoothed.probabilities).slice(0, 3) : [];
  barRows.forEach((row, i) => {
    row.hidden = !smoothed;
    if (!smoothed) return;
    const p = smoothed.probabilities[top[i]];
    row.children[0].textContent = pretty(app.model.classNames[top[i]]);
    row.querySelector('.fill').style.width = `${(p * 100).toFixed(1)}%`;
    row.children[2].textContent = `${Math.round(p * 100)}%`;
  });

  const predicted = smoothed?.visible ? app.model.classNames[smoothed.index] : null;
  const shown = setRef(freeImg, predicted, `Contoh huruf ${predicted}`);
  $('freeRefCap').textContent = shown ? `Contoh huruf ${predicted} (foto dari dataset ASL-HG)`
    : smoothed ? 'Belum yakin — bandingkan dengan tab Panduan huruf.' : 'Tunjukkan tangan ke kamera.';
}

function showQuizPane(name) {
  document.body.dataset.quiz = name.toLowerCase();
  for (const pane of ['Setup', 'Play', 'End']) $(`quiz${pane}`).hidden = pane !== name;
}

function startQuiz() {
  app.quiz = new QuizSession(LETTERS, Number(choice('quizCount')), { difficulty: choice('quizDifficulty') });
  app.resultUntil = 0;
  app.smoother.reset();
  showQuizPane('Play');
  renderQuestion();
}

function renderQuestion() {
  const { quiz } = app;
  $('quizCounter').textContent = `Soal ${quiz.index + 1} / ${quiz.questions.length}`;
  $('quizScore').textContent = `Skor ${quiz.score}`;
  $('quizTarget').textContent = quiz.question.target;
  pop($('quizTarget'));
  const hint = hintFor(quiz.question.target);
  $('quizHint').textContent = hint === GENERIC_HINT ? '' : hint;
  $('quizPeek').textContent = 'Lihat contoh';
  $('quizRef').hidden = true;
  quizImg.hidden = true;
  app.smoother.reset();
}

function stepQuiz(dt, now, hand, smoothed) {
  const { quiz } = app;
  if (!quiz || $('quizPlay').hidden) return;
  const q = quiz.question;
  if (!isFinished(q.state)) q.update(dt, Boolean(hand), smoothed?.probabilities, app.model.classNames);
  if (isFinished(q.state) && !app.resultUntil) {
    app.resultUntil = now + RESULT_MS;
    quiz.record();
    if (q.state === 'CORRECT') { scene.pulse(); pop($('quizTarget')); }
    $('quizScore').textContent = `Skor ${quiz.score}`;
  }
  if (app.resultUntil && now >= app.resultUntil) {
    app.resultUntil = 0;
    if (quiz.advance()) renderQuestion();
    else return endQuiz();
  }
  renderQuizMeters(hand, smoothed);
}

function renderQuizMeters(hand, smoothed) {
  const q = app.quiz.question;
  $('quizTime').style.width = `${Math.max(0, 1 - q.elapsed / q.timeLimit) * 100}%`;
  $('quizHold').style.width = `${q.progress * 100}%`;
  $('quizTargetBox').dataset.state = q.state;
  const status = $('quizStatus');
  const outcome = {
    CORRECT: ['Benar!', 'good'],
    WRONG: [`Waktu habis. Terbaca: ${q.mostDetected ? pretty(q.mostDetected) : '–'}`, 'bad'],
    SKIPPED: ['Dilewati', 'bad'],
  }[q.state];
  if (outcome) [status.textContent, status.className] = [outcome[0], `quiz-status ${outcome[1]}`];
  else {
    status.className = 'quiz-status';
    status.textContent = !hand ? 'Tunjukkan tangan ke kamera'
      : smoothed?.visible ? `Terbaca: ${prettyLabel(labelOf(smoothed))}` : 'Terbaca: ?';
  }
}

function endQuiz() {
  const { quiz } = app;
  $('quizFinal').textContent = `${quiz.score} / ${quiz.questions.length}`;
  $('quizResults').replaceChildren(...quiz.results.map((row) => {
    const item = document.createElement('li');
    item.className = row.result;
    item.textContent = row.target;
    item.title = row.result === 'correct' ? 'Benar' : row.mostDetected ? `Terbaca ${row.mostDetected}` : 'Salah';
    return item;
  }));
  showQuizPane('End');
}

function togglePeek() {
  const figure = $('quizRef');
  const show = figure.hidden;
  if (show) setRef(quizImg, app.quiz.question.target, `Contoh huruf ${app.quiz.question.target}`);
  figure.hidden = !show;
  $('quizPeek').textContent = show ? 'Sembunyikan contoh' : 'Lihat contoh';
}

function buildGuide() {
  const dialog = $('zoom');
  const zoomImg = document.createElement('img');
  dialog.prepend(zoomImg);
  $('guideGrid').replaceChildren(...LETTERS.map((letter) => {
    const button = document.createElement('button');
    button.className = 'guide-item';
    button.type = 'button';
    button.innerHTML = `<img src="assets/letters/${letter}.jpg" alt="Huruf ${letter}" loading="lazy"><span>${letter}</span>`;
    button.addEventListener('click', () => {
      zoomImg.src = `assets/letters/${letter}.jpg`;
      zoomImg.alt = `Huruf ${letter}`;
      dialog.showModal();
    });
    return button;
  }));
}

function syncView() {
  const view = app.mode === 'guide' ? 'guide' : app.ready ? 'live' : 'intro';
  document.body.dataset.view = view;
  document.body.dataset.mode = app.mode;
  $('intro').hidden = view !== 'intro';
  $('live').hidden = view !== 'live';
  $('guide').hidden = view !== 'guide';
  scene.setActive(view !== 'guide');
  scene.setIdle(view === 'intro');
}

function setMode(mode) {
  app.mode = mode;
  document.querySelectorAll('.tab').forEach((tab) => tab.setAttribute('aria-selected', String(tab.dataset.mode === mode)));
  $('panelFree').hidden = mode !== 'free';
  $('panelQuiz').hidden = mode !== 'quiz';
  app.smoother.reset();
  app.resultUntil = 0;
  if (mode !== 'quiz') showQuizPane('Setup');
  if (mode === 'guide') scene.setHand(null);
  syncView();
}

document.querySelectorAll('.tab').forEach((tab) => tab.addEventListener('click', () => setMode(tab.dataset.mode)));
$('startBtn').addEventListener('click', start);
$('introGuide').addEventListener('click', () => setMode('guide'));
$('aboutBtn').addEventListener('click', () => $('about').showModal());
document.querySelector('.brand').addEventListener('click', (event) => { event.preventDefault(); setMode('free'); });
$('quizStart').addEventListener('click', startQuiz);
$('quizAgain').addEventListener('click', startQuiz);
$('quizPeek').addEventListener('click', togglePeek);
$('quizSkip').addEventListener('click', () => app.quiz?.question.skip());
$('quizStop').addEventListener('click', () => { app.quiz = null; showQuizPane('Setup'); });
buildGuide();
renderFree(null, null);
syncView();
