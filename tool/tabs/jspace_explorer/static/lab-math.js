/* Toy-only calculations. No model calls or research artifacts. */
const JSpaceMath = (() => {
  'use strict';
  const dot = ([a, b], [c, d]) => a * c + b * d;
  const norm = ([a, b]) => Math.hypot(a, b);
  const apply = (matrix, vector) => matrix.map(row => dot(row, vector));
  const transform = ([x, y], curved) => [2*x + y + (curved ? x*x/4 : 0), -x + y - (curved ? x*y/4 : 0)];
  const jacobian = ([x, y], curved) => [[2 + (curved ? x/2 : 0), 1], [-1 - (curved ? y/4 : 0), 1 - (curved ? x/4 : 0)]];
  const meanJacobian = (contexts, curved) => {
    const matrices = contexts.map(h => jacobian(h, curved));
    return matrices[0].map((row, i) => row.map((_, j) => matrices.reduce((s, m) => s + m[i][j], 0) / matrices.length));
  };
  const perturb = (h, curved, coordinate, step) => {
    const shifted = h.map((v, i) => v + (i === coordinate ? step : 0));
    const before = transform(h, curved), after = transform(shifted, curved);
    const delta = after.map((v, i) => v - before[i]);
    return {before, after, delta, ratios: delta.map(v => v / step)};
  };
  const direction = (row, gain, matrix) => {
    const weighted = row.map((v, i) => v * gain[i]);
    const products = [0, 1].map(j => weighted.map((weight, i) => weight * matrix[i][j]));
    const transported = products.map(([a, b]) => a + b);
    const length = norm(transported);
    return {weighted, products, transported, length, unit: transported.map(v => length ? v / length : 0)};
  };
  const reconstruct = (target, atoms, coefficients) => {
    const approx = [0, 1].map(i => atoms.reduce((sum, atom, j) => sum + atom[i] * coefficients[j], 0));
    const residual = target.map((v, i) => v - approx[i]);
    const targetLength = norm(target);
    const relative = targetLength ? norm(residual) / targetLength : null;
    return {approx, residual, relative, explained: relative === null ? null : 1 - relative**2};
  };
  // Exhaustively fit every independent support of size <= K. In two dimensions,
  // dependent pairs add no span beyond the tested singletons.
  const sparseFit = (target, atoms, k) => {
    let best = atoms.map(() => 0), error = norm(target);
    function consider(indices, values) {
      const coefficients = atoms.map((_, i) => indices.includes(i) ? values[indices.indexOf(i)] : 0);
      const candidate = norm(reconstruct(target, atoms, coefficients).residual);
      if (candidate < error - 1e-12) { best = coefficients; error = candidate; }
    }
    if (k < 1) return best;
    atoms.forEach((a, i) => { if (dot(a, a)) consider([i], [dot(a, target) / dot(a, a)]); });
    if (k < 2) return best;
    atoms.forEach(([a, b], i) => atoms.slice(i + 1).forEach(([c, d], offset) => {
      const det = a*d - b*c;
      if (Math.abs(det) > 1e-12) consider([i, i + offset + 1], [(d*target[0]-c*target[1])/det, (a*target[1]-b*target[0])/det]);
    }));
    return best;
  };
  const ambiguity = (index) => {
    const target = [1, 1];
    const atoms = [[1, 0], [0, 1], [1, 1]];
    const coefficients = [[0, 0, 1], [1, 1, 0], [1.5, 1.5, -.5]][index];
    return {target, atoms, coefficients, support: coefficients.filter(Boolean).length,
      ...reconstruct(target, atoms, coefficients)};
  };
  const planarFit = ([x, y, z], [a, b, c]) => {
    const approx = [a + c, b + c, 0];
    const residual = [x - approx[0], y - approx[1], z];
    return {approx, residual, error: Math.hypot(...residual), floor: Math.abs(z)};
  };
  return {dot, norm, apply, transform, jacobian, meanJacobian, perturb, direction, reconstruct, sparseFit,
    ambiguity, planarFit};
})();
if (typeof module !== 'undefined') module.exports = JSpaceMath;
