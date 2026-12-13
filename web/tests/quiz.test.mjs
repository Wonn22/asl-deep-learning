import assert from 'node:assert/strict';
import test from 'node:test';

import { LETTERS, QuestionState, QuizSession, generateQuestions, hintFor } from '../js/quiz.js';

const names = ['A', 'B', 'C'];

test('questions are unique when count fits, and never repeat back to back otherwise', () => {
  const few = generateQuestions(LETTERS, 10);
  assert.equal(new Set(few).size, 10);
  const many = generateQuestions(['A', 'B', 'C'], 30);
  assert.equal(many.length, 30);
  many.slice(1).forEach((l, i) => assert.notEqual(l, many[i]));
});

test('waits for a hand, then needs the hold time to be correct', () => {
  const q = new QuestionState('B', { holdSeconds: 0.8 });
  assert.equal(q.update(0.1, false), 'WAITING_HAND');
  assert.equal(q.elapsed, 0);
  assert.equal(q.update(0.2, true, [0.1, 0.8, 0.1], names), 'ASSESSING');
  q.update(0.2, true, [0.1, 0.8, 0.1], names);
  q.update(0.2, true, [0.1, 0.8, 0.1], names);
  assert.equal(q.update(0.2, true, [0.1, 0.8, 0.1], names), 'CORRECT');
  assert.ok(q.timeToCorrect > 0);
  assert.equal(q.update(0.2, true, [0.9, 0, 0.1], names), 'CORRECT');
});

test('progress decays when the target is lost and time runs out as WRONG', () => {
  const q = new QuestionState('B', { timeLimit: 1 });
  q.update(0.2, true, [0.1, 0.8, 0.1], names);
  const before = q.progress;
  q.update(0.2, true, [0.8, 0.1, 0.1], names);
  assert.ok(q.progress < before);
  for (let i = 0; i < 5; i++) q.update(0.25, true, [0.8, 0.1, 0.1], names);
  assert.equal(q.state, 'WRONG');
  assert.equal(q.mostDetected, 'A');
});

test('lenient mode accepts a close look-alike only inside a confusion group', () => {
  const lookAlikes = ['M', 'N', 'C'];
  const lenient = new QuestionState('N', { difficulty: 'lenient' });
  assert.equal(lenient.criterionMet([0.5, 0.4, 0.1], lookAlikes), true);
  assert.equal(new QuestionState('N').criterionMet([0.5, 0.4, 0.1], lookAlikes), false);
  assert.equal(new QuestionState('C', { difficulty: 'lenient' }).criterionMet([0.5, 0.2, 0.3], lookAlikes), false);
});

test('session records each question once and scores correct answers', () => {
  const session = new QuizSession(['A', 'B', 'C'], 2);
  session.question.state = 'CORRECT';
  assert.ok(session.record());
  assert.equal(session.record(), null);
  assert.equal(session.score, 1);
  assert.equal(session.advance(), true);
  session.question.skip();
  session.record();
  assert.equal(session.advance(), false);
  assert.deepEqual(session.results.map((r) => r.result), ['correct', 'skipped']);
  session.restart();
  assert.equal(session.results.length, 0);
});

test('hints exist for look-alike letters and fall back otherwise', () => {
  assert.match(hintFor('m'), /jempol/);
  assert.match(hintFor('B'), /Coba cocokkan/);
});
