import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import * as wasm from "../../npm/eunoia_wasm.js";
import {
  euler,
  placeLabelsForRegions,
  placeSetLabels,
  venn,
} from "../../npm/index.js";
import { boundingBox } from "../../npm/svg.js";

const fixture = JSON.parse(
  readFileSync(
    new URL(
      "../../crates/eunoia/tests/fixtures/leader_routing_gallery.json",
      import.meta.url,
    ),
    "utf8",
  ),
);
const point = ([x, y]) => ({ x, y });

test("straight leaders use the gaps near the clinical diagram's narrow overlaps", () => {
  const { regions } = euler({
    sets: {
      SE: 13,
      Treat: 28,
      "Anti-CCP": 101,
      DAS28: 91,
      "SE&Treat": 1,
      "SE&DAS28": 14,
      "Treat&Anti-CCP": 6,
      "SE&Anti-CCP&DAS28": 1,
    },
    shape: "ellipse",
    output: "regions",
    seed: 1,
  });
  const sizes = {
    "SE&Treat": { w: 0.58, h: 0.77 },
    "Anti-CCP&DAS28&SE": { w: 0.58, h: 0.77 },
    "Anti-CCP&Treat": { w: 0.58, h: 0.77 },
    "DAS28&SE": { w: 0.97, h: 0.77 },
  };
  for (const [placement, kind] of [
    [undefined, "exteriorRaycast"],
    ["raycast", "exteriorRaycast"],
    ["forceDirected", "exteriorForceDirected"],
    ["matched", "exteriorMatched"],
  ]) {
    const result = placeLabelsForRegions({
      regions,
      sizes,
      strategy: { leader: { type: "straight", placement } },
    });
    for (const key of ["SE&Treat", "Anti-CCP&DAS28&SE"]) {
      const { tether, leaderEnd } = result[key];
      assert.equal(result[key].kind, kind);
      assert.ok(
        Math.hypot(tether.x - leaderEnd.x, tether.y - leaderEnd.y) < 4.5,
        `${placement}: ${key}`,
      );
    }
    for (const key of ["Anti-CCP&Treat", "DAS28&SE"]) {
      assert.equal(result[key].kind, "interior");
    }
  }
  const interior = placeLabelsForRegions({
    regions,
    sizes,
    strategy: { leader: { type: "interior" } },
  });
  assert.deepEqual(Object.keys(interior).sort(), [
    "Anti-CCP&Treat",
    "DAS28&SE",
  ]);
});

test("balanced-four fits small labels and keeps large callouts close", () => {
  const layout = euler({
    sets: {
      A: 10,
      B: 10,
      C: 10,
      D: 10,
      "A&B": 4,
      "A&C": 4,
      "A&D": 4,
      "B&C": 4,
      "B&D": 4,
      "C&D": 4,
      "A&B&C": 1.5,
      "A&B&D": 1.5,
      "A&C&D": 1.5,
      "B&C&D": 1.5,
      "A&B&C&D": 0.5,
    },
    shape: "ellipse",
    output: "regions",
    seed: 1,
  });
  const { minX, minY, maxX, maxY } = boundingBox(layout);
  const unit = Math.max(maxX - minX, maxY - minY) / 100;
  // Measured Arimo text boxes at a label size of 6 on the 100-unit diagram.
  const sizes = Object.fromEntries(
    layout.regions.map(({ combination }) => [
      combination,
      {
        w: unit * (combination === "A&D" ? 9.42 : 9.75),
        h: unit * (combination.length === 1 ? 11.75 : 5),
      },
    ]),
  );
  const placements = placeLabelsForRegions({
    regions: layout.regions,
    sizes,
    strategy: {
      tether: "boundary",
      precision: unit * 0.3,
      leaderGap: unit * 1.5,
    },
  });
  const key = "B&C&D";
  assert.equal(placements[key].kind, "interior");
  assert.equal(placements[key].tether, undefined);
  const region = layout.regions.find((region) => region.combination === key);
  assertPaddedBoxCornersInside(region, placements[key].anchor, sizes[key], unit);

  const largeSizes = Object.fromEntries(
    layout.regions.map(({ combination }) => [
      combination,
      {
        w: unit * (combination === "A&D" ? 19.9775390625 : 20.7568359375),
        h: unit * (combination.length === 1 ? 28.25 : 12),
      },
    ]),
  );
  const large = placeLabelsForRegions({
    regions: layout.regions,
    sizes: largeSizes,
    strategy: {
      tether: "boundary",
      precision: unit * 0.7,
      leaderGap: unit * 3.5,
    },
  });
  assert.equal(large.B.kind, "exteriorRaycast");
  const { tether, leaderEnd } = large.B;
  const length = Math.hypot(tether.x - leaderEnd.x, tether.y - leaderEnd.y);
  assert.ok(length < 35 * unit, `B leader took a detour of ${length / unit} units`);
});

test("the five-set Venn overlap leaves room around the count", () => {
  const layout = venn({ n: 5, shape: "ellipse", output: "regions" });
  const { minX, minY, maxX, maxY } = boundingBox(layout);
  const unit = Math.max(maxX - minX, maxY - minY) / 100;
  const key = "B&C&D&E";
  const size = { w: 9.75 * unit, h: 5 * unit };
  const placements = placeLabelsForRegions({
    regions: layout.regions,
    sizes: { [key]: size },
    strategy: { precision: 0.3 * unit },
  });
  assert.equal(placements[key].kind, "interior");
  const region = layout.regions.find((region) => region.combination === key);
  assertPaddedBoxCornersInside(region, placements[key].anchor, size, 0.65 * unit);
});

test("nested set label stays inside enclosing set through TS and WASM", () => {
  const outlines = {
    A: [
      [-5, -5],
      [5, -5],
      [5, 5],
      [-5, 5],
    ],
    B: [
      [2.5, -1],
      [4.5, -1],
      [4.5, 1],
      [2.5, 1],
    ],
  };
  const sizes = { A: [0.6, 0.3], B: [0.6, 0.3] };
  const raw = JSON.parse(
    wasm.place_set_labels(
      JSON.stringify(outlines),
      undefined,
      JSON.stringify(sizes),
      undefined,
    ),
  );
  const typed = placeSetLabels({
    outlines: Object.entries(outlines).map(([label, vertices]) => ({
      label,
      vertices: vertices.map(point),
    })),
    sizes: Object.fromEntries(
      Object.entries(sizes).map(([key, [w, h]]) => [key, { w, h }]),
    ),
  });
  const p = typed.B;
  assert.deepEqual(p.anchor, point(raw.B.anchor));
  assert.ok(p.anchor.x + 0.3 < 2.5);
  assert.ok(Math.abs(p.anchor.x) + 0.3 < 5);
  assert.ok(Math.abs(p.anchor.y) + 0.15 < 5);
  assert.equal(p.kind, "exteriorSet");
  assert.equal(p.tether, undefined);
  assert.equal(p.leaderEnd, undefined);
  assert.deepEqual(p.leaderWaypoints, []);
});

const regions = Object.entries(fixture.regions).map(
  ([combination, pieces]) => ({
    combination,
    pieces: pieces.map(({ outer, holes }) => ({
      outer: { vertices: outer.map(point) },
      holes: holes.map((ring) => ({ vertices: ring.map(point) })),
    })),
  }),
);
const sizes = Object.fromEntries(
  Object.entries(fixture.sizes).map(([key, [w, h]]) => [key, { w, h }]),
);

function inRing([x, y], ring) {
  let inside = false;
  for (let i = 0; i < ring.length; i++) {
    const [ax, ay] = ring[i];
    const [bx, by] = ring[(i + 1) % ring.length];
    if (ay > y !== by > y && x < ax + ((bx - ax) * (y - ay)) / (by - ay)) {
      inside = !inside;
    }
  }
  return inside;
}

function assertPaddedBoxCornersInside(region, anchor, { w, h }, padding) {
  const hw = w / 2 + padding;
  const hh = h / 2 + padding;
  const corners = [-hw, hw].flatMap((dx) =>
    [-hh, hh].map((dy) => [anchor.x + dx, anchor.y + dy]),
  );
  const points = (ring) => ring.vertices.map(({ x, y }) => [x, y]);
  assert.ok(
    region.pieces.some(({ outer, holes }) =>
      corners.every((p) => inRing(p, points(outer)) &&
        holes.every((hole) => !inRing(p, points(hole)))),
    ),
    `Padded label corners should fit in ${region.combination}`,
  );
}

function traversal(start, end, own) {
  const d = [end[0] - start[0], end[1] - start[1]];
  const cross = (a, b) => a[0] * b[1] - a[1] * b[0];
  let total = 0;
  for (const [key, pieces] of Object.entries(fixture.regions)) {
    if (key === own) continue;
    for (const { outer, holes } of pieces) {
      const cuts = [0, 1];
      for (const ring of [outer, ...holes]) {
        for (let i = 0; i < ring.length; i++) {
          const a = ring[i];
          const b = ring[(i + 1) % ring.length];
          const edge = [b[0] - a[0], b[1] - a[1]];
          const denom = cross(d, edge);
          if (Math.abs(denom) < 1e-12) continue;
          const delta = [a[0] - start[0], a[1] - start[1]];
          const t = cross(delta, edge) / denom;
          const u = cross(delta, d) / denom;
          if (t > 0 && t < 1 && u >= -1e-10 && u <= 1 + 1e-10) cuts.push(t);
        }
      }
      cuts.sort((a, b) => a - b);
      for (let i = 1; i < cuts.length; i++) {
        const lo = cuts[i - 1];
        const hi = cuts[i];
        const t = (lo + hi) / 2;
        const midpoint = [start[0] + t * d[0], start[1] + t * d[1]];
        if (
          inRing(midpoint, outer) &&
          !holes.some((h) => inRing(midpoint, h))
        ) {
          total += (hi - lo) * Math.hypot(...d);
        }
      }
    }
  }
  return total;
}

for (const [placement, wirePolicy] of [
  ["raycast", "Raycast"],
  ["forceDirected", "ForceDirected"],
  ["matched", "Matched"],
]) {
  for (const tether of ["poi", "boundary"]) {
    test(`gallery leader clears foreign regions through TS and WASM (${placement}/${tether})`, () => {
      const typed = placeLabelsForRegions({
        regions,
        sizes,
        strategy: { leader: { type: "straight", placement }, tether },
      });
      const raw = JSON.parse(
        wasm.place_region_labels(
          JSON.stringify(fixture.regions),
          undefined,
          JSON.stringify(fixture.sizes),
          JSON.stringify({
            leader: { type: "straight", placement: wirePolicy },
            tether: tether === "poi" ? "Poi" : "Boundary",
          }),
        ),
      );
      const key = "Anti-CCP&Treat";
      const p = typed[key];
      assert.equal(p.kind, `exterior${wirePolicy}`);
      assert.deepEqual(p.anchor, point(raw[key].anchor));
      assert.deepEqual(p.tether, point(raw[key].tether));
      assert.deepEqual(p.leaderEnd, point(raw[key].leaderEnd));
      assert.deepEqual(p.leaderWaypoints, []);
      const length = traversal(raw[key].tether, raw[key].leaderEnd, key);
      assert.ok(length < 1e-5, `foreign traversal ${length}`);

      const baseline = fixture.baseline["raycast/poi"][key].placement;
      assert.ok(traversal(baseline.tether, baseline.leader_end, key) > 2);
      assert.equal(Object.keys(typed).length, Object.keys(sizes).length);
    });
  }
}
