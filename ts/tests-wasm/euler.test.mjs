import assert from "node:assert/strict";
import { test } from "node:test";

import * as wasm from "../../npm/eunoia_wasm.js";
import { euler, venn } from "../../npm/index.js";
import { eulerTrajectory } from "../../npm/trajectory.js";

test("Euler and Venn report invalid complement values", () => {
  const sets = { A: 5, B: 3 };
  for (const [complement, value] of [
    [-1, "-1"],
    [NaN, "NaN"],
    [Infinity, "inf"],
    [-Infinity, "-inf"],
  ]) {
    const message = new RegExp(
      `Invalid value ${value} for combination '<complement>'`,
    );
    assert.throws(() => euler({ sets, complement }), message);
    assert.throws(() => venn({ n: 2, complement }), message);
  }
});

test("the TypeScript fitting APIs report invalid combination sizes", () => {
  for (const fit of [euler, eulerTrajectory]) {
    for (const size of [-1, NaN, Infinity, -Infinity]) {
      assert.throws(() => fit({ sets: { A: 5, B: 3, "A&B": size } }), {
        name: "RangeError",
        message: `Invalid value ${size} for combination "A&B"`,
      });
    }
  }
});

test("the WASM fitting API reports invalid combination sizes", () => {
  for (const [size, value] of [
    [-1, "-1"],
    [NaN, "NaN"],
    [Infinity, "inf"],
    [-Infinity, "-inf"],
  ]) {
    const specs = [
      new wasm.DiagramSpec("A", 5),
      new wasm.DiagramSpec("B", 3),
      new wasm.DiagramSpec("A&B", size),
    ];
    assert.throws(
      () => wasm.record_trajectory(specs, "inclusive", "circle", 1n),
      (error) =>
        error ===
        `Failed to build spec: Invalid value ${value} for combination 'A&B'`,
    );
  }
});

test("an explicit zero inclusive intersection constrains its supersets", () => {
  const sets = { A: 5, B: 5, C: 5, "A&C": 1, "B&C": 1, "A&B&C": 1 };
  const options = { inputType: "inclusive", shape: "ellipse", seed: 1 };
  for (const fit of [euler, eulerTrajectory]) {
    assert.throws(
      () => fit({ ...options, sets: { ...sets, "A&B": 0 } }),
      /Invalid value -1 for combination 'A&B'/,
    );
  }
  const layout = euler({ ...options, sets, restarts: 1 });
  assert.equal(layout.metrics.targetAreas["A&B&C"], 1);
});

test("a consistent zero inclusive intersection fits", () => {
  const layout = euler({
    sets: { A: 5, B: 3, "A&B": 0 },
    inputType: "inclusive",
    seed: 1,
    restarts: 1,
  });
  assert.equal(layout.metrics.targetAreas["A&B"], 0);
});

test("the WASM fitting API distinguishes inclusive zeros from omitted intersections", () => {
  const fit = (sets) => {
    const specs = Object.entries(sets).map(
      ([name, size]) => new wasm.DiagramSpec(name, size),
    );
    const result = wasm.generate_circles_as_polygons(
      specs,
      "inclusive",
      16,
      1n,
      undefined,
      undefined,
      undefined,
      1,
      undefined,
    );
    try {
      return JSON.parse(result.target_areas_json);
    } finally {
      result.free();
    }
  };

  const sets = { A: 5, B: 5, C: 5, "A&C": 1, "B&C": 1 };
  assert.equal(fit({ ...sets, "A&B": 0 })["A&B"], 0);
  assert.throws(
    () => fit({ ...sets, "A&B": 0, "A&B&C": 1 }),
    /Invalid value -1 for combination 'A&B'/,
  );
  const omitted = fit({ ...sets, "A&B&C": 1 });
  assert.equal(omitted["A&B&C"], 1);
  assert.equal(Object.hasOwn(omitted, "A&B"), false);
});

test("bounded LM optimizer names preserve deprecated aliases", () => {
  const options = {
    sets: { A: 5, B: 3, "A&B": 1 },
    seed: 1,
    restarts: 1,
  };
  for (const [canonical, legacy] of [
    ["boundedLevenbergMarquardt", "trf"],
    ["cmaEsBoundedLm", "cmaEsTrf"],
  ]) {
    const current = euler({ ...options, optimizer: canonical });
    const previous = euler({ ...options, optimizer: legacy });
    assert.ok(current.metrics.loss < 1e-6);
    assert.ok(Math.abs(current.metrics.loss - previous.metrics.loss) < 1e-12);
    for (let i = 0; i < current.circles.length; i++) {
      for (const key of ["x", "y", "radius"]) {
        assert.ok(
          Math.abs(current.circles[i][key] - previous.circles[i][key]) < 1e-12,
        );
      }
    }
  }
});

test("invalid tolerances throw without trapping the WASM instance", () => {
  const sets = { A: 5, B: 3, "A&B": 1 };
  for (const tolerance of [-1, NaN, Infinity, -Infinity]) {
    assert.throws(
      () => euler({ sets, seed: 1, tolerance }),
      /tolerance must be finite and nonnegative/,
    );
  }
  assert.ok(Number.isFinite(euler({ sets, seed: 1 }).metrics.loss));
});

test("zero tolerance reaches the solver unchanged", () => {
  const sets = { A: 2.2, B: 2, C: 3, "A&B&C": 1 };
  const specs = Object.entries(sets).map(
    ([name, size]) => new wasm.DiagramSpec(name, size),
  );
  // The WASM function consumes the spec handles. Only its result needs freeing.
  const direct = wasm.generate_circles_as_polygons(
    specs,
    "exclusive",
    16,
    1n,
    wasm.WasmOptimizer.LevenbergMarquardt,
    wasm.WasmLossType.SumSquared,
    0,
    1,
    undefined,
  );
  try {
    const layout = euler({
      sets,
      seed: 1,
      optimizer: "levenbergMarquardt",
      loss: "sumSquared",
      tolerance: 0,
      restarts: 1,
      polygonVertices: 16,
    });
    assert.equal(layout.metrics.loss, direct.loss);
  } finally {
    direct.free();
  }
});
