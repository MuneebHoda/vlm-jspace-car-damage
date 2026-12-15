const assert = require('node:assert/strict');
const {test} = require('node:test');
const math = require('../tool/tabs/jspace_explorer/static/lab-math.js');
const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-8, `${actual} != ${expected}`);

test('overcomplete dictionary admits distinct exact supports', () => {
  const one = math.ambiguity(0), two = math.ambiguity(1), three = math.ambiguity(2);
  assert.deepEqual([one, two, three].map(d => d.support), [1, 2, 3]);
  for (const result of [one, two, three]) {
    assert.deepEqual(result.approx, [1, 1]);
    assert.equal(result.relative, 0);
  }
});

test('the best planar approximation retains an irreducible orthogonal component', () => {
  const trial = math.planarFit([1, -1, 1.5], [-0.5, 0.75, 0.25]);
  close(trial.residual[2], 1.5);
  assert.ok(trial.error > trial.floor);
  const best = math.planarFit([1, -1, 1.5], [1, -1, 0]);
  assert.deepEqual(best.residual, [0, 0, 1.5]);
  close(best.error, 1.5);
  close(math.planarFit([1, -1, 0], [1, -1, 0]).error, 0);
});

test('asymmetric Jacobian: rows are outputs, columns are inputs', () => {
  assert.deepEqual(math.transform([2, 1], false), [5, -1]);
  assert.deepEqual(math.jacobian([2, 1], false), [[2, 1], [-1, 1]]);
  assert.deepEqual(math.apply([[2, 1], [-1, 1]], [2, 1]), [5, -1]);
  const p = math.perturb([2, 1], false, 0, 0.5);
  assert.deepEqual(p.delta, [1, -0.5]);
  assert.deepEqual(p.ratios, [2, -1]);
});

test('nonlinear finite differences approach local analytic derivatives; contexts use equal weights', () => {
  const h = [1, 2];
  const a = math.jacobian(h, true);
  const p = math.perturb(h, true, 0, 1e-6);
  close(p.ratios[1], a[1][0]);
  close(p.ratios[0] - a[0][0], 2.5e-7);
  assert.deepEqual(math.meanJacobian([[-2, 0], [0, 1], [1, 2]], true), [[11/6, 1], [-1.25, 13/12]]);
});

test('a direction multiplies output gain before left-multiplying the transport and normalizes last', () => {
  const d = math.direction([2, 1], [1, 3], [[2, 1], [-1, 1]]);
  assert.deepEqual(d.weighted, [2, 3]);
  assert.deepEqual(d.products, [[4, -3], [2, 3]]);
  assert.deepEqual(d.transported, [1, 5]);
  close(Math.hypot(...d.unit), 1);
  close(d.unit[0], 1 / Math.sqrt(26));
});

test('exact toy sparse fitting uses signed coefficients and leaves no residual for two independent atoms', () => {
  const atoms = [[1, 0], [0, 1], [-1, 0]];
  const y = [2, -1];
  const one = math.sparseFit(y, atoms, 1);
  assert.deepEqual(one, [2, 0, 0]);
  const two = math.sparseFit(y, atoms, 2);
  assert.deepEqual(two, [2, -1, 0]);
  const split = math.reconstruct(y, atoms, two);
  assert.deepEqual(split.approx, y);
  assert.deepEqual(split.residual, [0, 0]);
  assert.equal(split.explained, 1);
  assert.equal(math.reconstruct(y, atoms, [8, 0, 0]).explained < 0, true);
  assert.deepEqual(math.reconstruct([0, 0], atoms, two), {
    approx: [2, -1], residual: [-2, 1], relative: null, explained: null,
  });
});
