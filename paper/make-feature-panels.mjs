import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  euler,
  labelObstacles,
  placeGlyphsForRegions,
  placeSetLabels,
} from "../npm/index.js";
import { boundingBox, toSvg } from "../npm/svg.js";
import { placeMemberLabels } from "../web/src/lib/member-layout.ts";

const members = {
  A: ["gene01", "gene02", "gene03", "gene04"],
  B: ["gene05", "gene06", "gene07"],
  C: ["gene08", "gene09", "gene10", "gene11"],
  "A&B": ["gene12", "gene13"],
  "A&C": ["gene14"],
  "B&C": ["gene15"],
  "A&B&C": ["gene16", "gene17", "gene18", "gene19", "gene20", "gene21"],
};
const setOrder = ["A", "B", "C"];
const fontFamily = "DejaVu Sans";

// Measure the full box around the same text anchor used by toSvg.
function measureText(strings) {
  const dir = mkdtempSync(join(tmpdir(), "eunoia-paper-labels-"));
  const path = join(dir, "text.svg");
  const referenceSize = 100;
  const texts = strings.map(
    (text, i) => `<text id="line${i}" x="0" y="0">${text}</text>`,
  );
  try {
    writeFileSync(
      path,
      `<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" font-family="${fontFamily}" font-size="${referenceSize}" text-anchor="middle" dominant-baseline="central">${texts.join("")}</svg>`,
    );
    const measured = new Map(
      execFileSync("inkscape", ["--query-all", path], { encoding: "utf8" })
        .trim()
        .split("\n")
        .map((row) => {
          const [id, ...bounds] = row.split(",");
          return [id, bounds.map(Number)];
        }),
    );
    const sizes = new Map(
      strings.map((text, i) => {
        const [x, y, w, h] = measured.get(`line${i}`);
        return [
          text,
          {
            w: (2 * Math.max(-x, x + w)) / referenceSize,
            h: (2 * Math.max(-y, y + h)) / referenceSize,
          },
        ];
      }),
    );
    return (text, size) => {
      const { w, h } = sizes.get(text);
      return { w: w * size, h: h * size };
    };
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

export function makeFeaturePanels(plotWidth, labelMm) {
  const sets = Object.fromEntries(
    Object.entries(members).map(([key, names]) => [key, names.length]),
  );
  const layout = euler({
    sets,
    shape: "ellipse",
    output: "regions",
    inputType: "exclusive",
    seed: 1,
  });
  const { minX, maxX } = boundingBox(layout);
  const unitsPerMm = (maxX - minX) / plotWidth;
  const labelSize = labelMm * unitsPerMm;
  const memberSize = 2.5 * unitsPerMm;
  const measure = measureText([...setOrder, ...Object.values(members).flat()]);
  const setSizes = Object.fromEntries(
    setOrder.map((name) => [name, measure(name, labelSize)]),
  );
  const setPlacements = placeSetLabels({
    outlines: layout.shapeOutlines,
    sizes: setSizes,
  });
  const padding = labelSize * 0.15;
  const strokeWidth = (0.5 * 25.4 * unitsPerMm) / 72;
  const common = {
    fontFamily,
    strokeWidth,
    labelSize,
    setOrder,
    setLabelSizes: setSizes,
    padding: 2 * strokeWidth,
  };
  const glyphs = placeGlyphsForRegions({
    regions: layout.regions,
    counts: sets,
    options: {
      obstaclePolicy: "strict",
      obstacles: labelObstacles({
        placements: setPlacements,
        sizes: setSizes,
        padding,
      }),
    },
  });
  const packed = placeMemberLabels({
    layout,
    labels: members,
    sizes: Object.fromEntries(
      Object.entries(members).map(([key, names]) => [
        key,
        names.map((name) => measure(name, memberSize)),
      ]),
    ),
    headerSizes: {},
    headerLines: {},
    missingHeaders: {},
    fontSize: memberSize,
    boxOptions: { minScale: 0.85, gap: 0.4, targetAspectRatio: 1 },
    strategy: {
      leader: { type: "straight" },
      tether: "boundary",
      leaderGap: padding,
    },
    setSizes,
    padding,
  });
  if (glyphs.unplaced || packed.boxes.unplaced) {
    throw new Error("Some glyphs or member names could not be placed");
  }

  const leaderColor = "#6b7280";
  const dots = toSvg(layout, {
    ...common,
    setLabelPlacements: setPlacements,
    glyphs,
  });
  const labels = toSvg(layout, {
    ...common,
    leaderColor,
    setLabelPlacements: packed.setPlacements,
    memberCallouts: packed.callouts,
    glyphBoxes: { ...packed.boxes, labels: members, fontSize: memberSize },
  }).replace(
    "</svg>",
    `<style>path[stroke="${leaderColor}"] { stroke-width: ${strokeWidth}; }</style>\n</svg>`,
  );

  // Give both panels the same viewBox so the fitted shapes have the same size.
  const viewBox = /viewBox="([^"]+)"/;
  const bounds = [dots, labels].map((svg) =>
    svg.match(viewBox)[1].split(/\s+/).map(Number),
  );
  const x = Math.min(...bounds.map(([left]) => left));
  const y = Math.min(...bounds.map(([, top]) => top));
  const w = Math.max(...bounds.map(([left, , width]) => left + width)) - x;
  const h = Math.max(...bounds.map(([, top, , height]) => top + height)) - y;
  return [dots, labels].map((svg, i) => ({
    svg: svg.replace(viewBox, `viewBox="${x} ${y} ${w} ${h}"`),
    label: ["Glyphs", "Member labels"][i],
  }));
}
