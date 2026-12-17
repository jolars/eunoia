// Generates the figures for the JOSS paper from the in-repo npm package.
//
// Usage: node paper/make-figures.mjs   (from the repository root, after
// `task build-wasm`). Writes SVGs to paper/images/ and converts them to PDF
// with Inkscape (text converted to paths), then crops the PDFs with pdfcrop.
// Pass figure names, such as euler_4set, to regenerate only those files.
// Generate the annotation figure separately with task paper-features.
//
// Sizing model. `toSvg` emits an SVG with only a `viewBox` (in layout units)
// and no physical width/height, and each fitted diagram lives at a different
// coordinate scale. Exported that way, the PDFs come out at wildly different,
// mostly tiny intrinsic sizes, which is why the document then has to override
// every image width by hand. Instead we bake a physical size (mm) into each
// figure and a fixed physical label height (mm) into every plot, so the figures
// render at sensible, consistent sizes with identical fonts and need no
// `width=` in paper.md. Change PLOT_MM/LABEL_MM here to rescale everything.

import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const { euler, placeLabelsForRegions, venn } = await import("../npm/index.js");
const { toSvg } = await import("../npm/svg.js");

const outDir = join(dirname(fileURLToPath(import.meta.url)), "images");
mkdirSync(outDir, { recursive: true });
const requestedFigures = new Set(process.argv.slice(2));

// Physical widths (mm): a standalone plot, one cell of the shape grid, and the
// label height. Label height is fixed and independent of the plot width, so the
// grid cells can be smaller than a standalone plot while the labels stay the
// same physical size everywhere.
const PLOT_MM = 70;
const CELL_MM = 34;
const LABEL_MM = 3;

// Headline example: a real, named four-set specification (eulerr's `gene_sets`
// clinical markers), which shows off fitting beyond three sets.
const geneSets = {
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
  order: ["SE", "Treat", "Anti-CCP", "DAS28"],
};

// Shape comparison: a varied three-set with moderate overlaps that renders
// cleanly across all four shape families. Placeholder to revisit with a real
// combination once one that fits the non-ellipse shapes well is chosen.
const shapeExample = {
  sets: {
    A: 20,
    B: 14,
    C: 18,
    "A&B": 6,
    "A&C": 5,
    "B&C": 4,
    "A&B&C": 2,
  },
  order: ["A", "B", "C"],
};

const svgOptions = {
  fontFamily: "DejaVu Sans, sans-serif",
};

function fit(sets, shape) {
  return euler({
    sets,
    shape,
    output: "regions",
    inputType: "exclusive",
    seed: 1,
  });
}

// viewBox width/height of a serialized SVG (layout units).
function viewBox(svg) {
  const m = svg.match(/viewBox="([^"]+)"/);
  const [, , w, h] = m[1].trim().split(/\s+/).map(Number);
  return { w, h };
}

// Inject a physical size onto the SVG root so the PDF exports at that size.
function withSize(svg, widthMm, heightMm) {
  return svg.replace(
    '<svg xmlns="http://www.w3.org/2000/svg"',
    `<svg xmlns="http://www.w3.org/2000/svg" width="${widthMm}mm" height="${heightMm}mm"`,
  );
}

// Serialize a layout whose label renders at LABEL_MM once the plot is shown
// `plotWmm` wide. `toSvg` puts font sizes in layout units, so the physical font
// is `labelSize * plotWmm / viewBoxWidth`; solving for LABEL_MM fixes it.
function serialize(layout, plotWmm, extra = {}) {
  const opts = { ...svgOptions, ...extra };
  const labelSize =
    opts.labelSize ?? (LABEL_MM * viewBox(toSvg(layout, opts)).w) / plotWmm;
  return toSvg(layout, { ...opts, labelSize });
}

// A standalone plot with physical size baked in.
function plotFigure(layout, extra = {}, widthMm = PLOT_MM) {
  const svg = serialize(layout, widthMm, extra);
  const { w, h } = viewBox(svg);
  return withSize(svg, widthMm, (widthMm * h) / w);
}

// Nest a cell SVG at (x, y) sized `w` x `h` in grid units, preserving its root
// viewBox so it scales into that box.
function nest(svg, x, y, w, h) {
  return svg.replace(
    '<svg xmlns="http://www.w3.org/2000/svg"',
    `<svg x="${x}" y="${y}" width="${w}" height="${h}"`,
  );
}

// Lay cells out in a `cols`-wide grid. Cells are width-fit (each nested box
// matches its plot's aspect ratio) so the horizontal scale, and thus the label
// font, is identical in every cell. The grid is given a physical size of
// `cols * CELL_MM` wide, so labels render at LABEL_MM just like standalone
// plots. `cell` is the cell width in grid units; mm-per-unit ties them together.
function grid(cells, cols, { cell = 100, band = 8, cellMm = CELL_MM } = {}) {
  const perMm = cell / cellMm; // grid units per mm
  const captionFont = LABEL_MM * perMm;
  const body = [];
  let vbH = 0;
  for (let start = 0; start < cells.length; start += cols) {
    const row = cells.slice(start, start + cols);
    const heights = row.map(({ svg }) => {
      const { w, h } = viewBox(svg);
      return (cell * h) / w;
    });
    for (const [col, { svg, label }] of row.entries()) {
      const x = col * cell;
      // Title band sits above the plot; the plot is nested below it.
      const caption = label
        ? `<text x="${x + cell / 2}" y="${vbH + band * 0.7}" ` +
          `text-anchor="middle" font-family="DejaVu Sans, sans-serif" ` +
          `font-weight="bold" font-size="${captionFont}">${label}</text>`
        : "";
      body.push(caption + nest(svg, x, vbH + band, cell, heights[col]));
    }
    vbH += band + Math.max(...heights);
  }
  const vbW = cols * cell;
  return withSize(
    `<svg xmlns="http://www.w3.org/2000/svg" ` +
      `viewBox="0 0 ${vbW} ${vbH}">\n${body.join("\n")}\n</svg>`,
    vbW / perMm,
    vbH / perMm,
  );
}

function write(name, svg) {
  if (requestedFigures.size > 0 && !requestedFigures.has(name)) return;
  const svgPath = join(outDir, `${name}.svg`);
  const pdfPath = join(outDir, `${name}.pdf`);
  writeFileSync(svgPath, svg);
  execFileSync("inkscape", [
    svgPath,
    "--export-type=pdf",
    "--export-text-to-path",
    "-o",
    pdfPath,
  ]);
  execFileSync("pdfcrop", ["--quiet", pdfPath, pdfPath]);
  console.log(`wrote ${name}.svg + ${name}.pdf`);
}

// Figure 1: the real four-set example, ellipse fit with quantities shown.
const ellipseFit = fit(geneSets.sets, "ellipse");
const clinicalWidth = 100;
const clinicalLabelSize =
  (LABEL_MM * viewBox(toSvg(ellipseFit, svgOptions)).w) / clinicalWidth;
const clinicalCounts = ellipseFit.metrics.targetAreas;
const countFontSize = 0.75 * clinicalLabelSize; // Same scale as toSvg's counts.
const countSizes = Object.fromEntries(
  Object.entries(clinicalCounts)
    .filter(([combination]) => combination.includes("&"))
    .map(([combination, count]) => [
      combination,
      {
        // DejaVu Sans digits are about 0.64 em wide. Leave space around the ink.
        w: countFontSize * (0.64 * String(count).length + 0.3),
        h: 1.25 * countFontSize,
      },
    ]),
);
const countPlacements = placeLabelsForRegions({
  regions: ellipseFit.regions,
  sizes: countSizes,
  strategy: {
    leader: { type: "straight" },
    tether: "boundary",
    leaderGap: countFontSize * 0.2,
  },
});
const clinicalLeaderColor = "#6b7280";
const clinicalFigure = plotFigure(
  ellipseFit,
  {
    setOrder: geneSets.order,
    showCounts: true,
    counts: clinicalCounts,
    formatCount: String,
    labelSize: clinicalLabelSize,
    placements: countPlacements,
    labelSizes: countSizes,
    leaderColor: clinicalLeaderColor,
  },
  clinicalWidth,
);
write(
  "euler_4set",
  clinicalFigure.replace(
    "</svg>",
    `<style>path[stroke="${clinicalLeaderColor}"] { stroke-width: ${clinicalLabelSize * 0.075}; }</style>\n</svg>`,
  ),
);
console.log(
  `  gene_sets ellipse: diagError = ${ellipseFit.metrics.diagError.toExponential(2)}`,
);

// Figure 2: the three-set example under all four shape families, in one row.
const shapes = ["circle", "ellipse", "square", "rectangle"];
write(
  "shape_families",
  grid(
    shapes.map((shape) => {
      const layout = fit(shapeExample.sets, shape);
      console.log(
        `  shapeExample ${shape}: diagError = ${layout.metrics.diagError.toExponential(2)}`,
      );
      return {
        svg: serialize(layout, CELL_MM, { setOrder: shapeExample.order }),
        label: shape,
      };
    }),
    shapes.length,
    { band: 12 },
  ),
);

// Figure 3: canonical five-set Venn diagram (ellipses).
write("venn5", plotFigure(venn({ n: 5, shape: "ellipse", output: "regions" })));

if (requestedFigures.has("features")) {
  const { makeFeaturePanels } = await import("./make-feature-panels.mjs");
  write(
    "features",
    grid(makeFeaturePanels(PLOT_MM, LABEL_MM), 2, { cellMm: PLOT_MM }),
  );
}
