# Quickstart: JavaScript {#quickstart-javascript}

`@jolars/eunoia` is the WebAssembly build of the eunoia engine. You hand it set
sizes, it fits an area-proportional Euler (or canonical Venn) diagram, and hands
back plain JavaScript objects describing the fitted shapes, polygons, or
per-region pieces that you draw however you like (SVG, Canvas, D3).

::: {.component name="eunoia" #docs-quickstart-javascript-1 props='{"component":"diagram","props":{"sets":{"A":5,"B":3,"A&B":1.5},"shape":"circle","caption":"The diagram fitted by the first example below."}}'}

The diagram fitted by the first example below.

:::

## Install {#install}

```bash
npm install @jolars/eunoia
```

The package is an ES module backed by WebAssembly, so it needs a bundler that
understands `import`-ed `.wasm` (Vite, webpack 5, Rollup, …). It ships its own
TypeScript types.

> Server-side rendering: call eunoia from the **client** (e.g. a dynamic `import("@jolars/eunoia")` inside `onMount`/`useEffect`) so the wasm module isn't instantiated during the server render.

## Without a Bundler {#without-a-bundler}

For a plain `<script type="module">`, an Observable notebook, or a raw-file CDN,
use the **`@jolars/eunoia/web`** entry instead. It is a single self-contained ES
module with the WebAssembly inlined, so there is nothing for a bundler to
resolve, but you must `await init()` once before calling `euler`/`venn`:

```html
<script type="module">
  import { euler, init } from "https://esm.sh/@jolars/eunoia/web";

  await init(); // instantiate the embedded wasm once; idempotent

  const layout = euler({ sets: { A: 5, B: 3, "A&B": 1.5 } });
  console.log(layout.circles);
</script>
```

In an Observable notebook the same thing across two cells:

```js
eunoia = import("https://esm.sh/@jolars/eunoia/web")
```

```js
layout = (await eunoia.init(), eunoia.euler({ sets: { A: 5, B: 3, "A&B": 1.5 } }))
```

Apart from that one `await init()`, every function below behaves identically on
the `./web` entry.

## Fit a Diagram {#fit-a-diagram}

```js
import { euler } from "@jolars/eunoia";

const layout = euler({
  sets: { A: 5, B: 3, "A&B": 1.5 },
});
```

`sets` is keyed by **combination expression**: a single set (`"A"`) or sets
joined with `&` (`"A&B"`). By default the values are *exclusive* sizes (the part
of `A` outside `B` is `5`, the overlap is `1.5`). Pass `inputType: "inclusive"`
if your numbers are set totals and inclusive intersections. For example, an
inclusive `A&B` includes items that also belong to `C`.

If you omit `A&B` in inclusive mode, Eunoia can still count a supplied `A&B&C`
in that overlap. If you set `A&B` to `0`, Eunoia rejects a positive `A&B&C`
because every item in all three sets also belongs to both `A` and `B`.

With no other options you get circles back:

```js
layout.mode; // "shapes"
layout.shape; // "circle"
layout.circles;
// [
//   { label: "A", x, y, radius, labelAnchor: { x, y } },
//   { label: "B", x, y, radius, labelAnchor: { x, y } },
// ]
layout.metrics.stress; // goodness-of-fit, plus loss, fittedAreas, …
```

## Choose What Comes Back {#choose-what-comes-back}

The `output` option decides the shape of the result. The `Layout` object is a
union discriminated on `mode`:

| `output`               | You get                                                                | Use it when                                      |
| ---------------------- | ---------------------------------------------------------------------- | ------------------------------------------------ |
| `"shapes"` *(default)* | The selected shape's geometric parameters                              | drawing native SVG shapes                       |
| `"polygons"`           | the shapes **plus** `polygons`, one closed outline per set             | filling/stroking exact set outlines as `<path>`  |
| `"regions"`            | `regions`, the exclusive pieces (`A` only, `A&B`, …) + `setAnchors`     | per-region fills, coloring, label placement      |

Every mode also carries `metrics` (loss, stress, fitted vs. target areas, …).
See [Goodness of Fit](../../concepts/goodness-of-fit/index.md) for what those mean.

## Render to SVG {#render-to-svg}

In `"shapes"` mode the fields give the geometry for native SVG elements.
Ellipses and rotated rectangles also need a rotation transform. Coordinates
are in abstract, centered units, so compute a bounding box and use it as the
`viewBox`:

```js
import { euler } from "@jolars/eunoia";

const palette = ["#4e79a7", "#f28e2b", "#59a14f"];

function renderCircles(circles, { size = 320, pad = 8 } = {}) {
  const minX = Math.min(...circles.map((c) => c.x - c.radius));
  const minY = Math.min(...circles.map((c) => c.y - c.radius));
  const maxX = Math.max(...circles.map((c) => c.x + c.radius));
  const maxY = Math.max(...circles.map((c) => c.y + c.radius));
  const w = maxX - minX;
  const h = maxY - minY;

  const shapes = circles
    .map(
      (c, i) =>
        `<circle cx="${c.x}" cy="${c.y}" r="${c.radius}" ` +
        `fill="${palette[i % palette.length]}" fill-opacity="0.5" />`,
    )
    .join("");

  const labels = circles
    .map(
      (c) =>
        `<text x="${c.labelAnchor.x}" y="${c.labelAnchor.y}" ` +
        `text-anchor="middle" dominant-baseline="central" ` +
        `font-size="${0.07 * Math.max(w, h)}">${c.label}</text>`,
    )
    .join("");

  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}" ` +
    `viewBox="${minX - pad} ${minY - pad} ${w + 2 * pad} ${h + 2 * pad}">` +
    `${shapes}${labels}</svg>`
  );
}

const layout = euler({ sets: { A: 5, B: 3, "A&B": 1.5 } });
document.body.innerHTML = renderCircles(layout.circles);
```

Or use the bundled serializer: the **`@jolars/eunoia/svg`** entry is wasm-free
and DOM-free, and turns a `Layout` straight into SVG. Use `toSvg` for a
complete document, or `svgBody` + `viewBox` when you want to own the `<svg>`
element:

```js
import { euler } from "@jolars/eunoia";
import { toSvg } from "@jolars/eunoia/svg";

const layout = euler({ sets: { A: 5, B: 3, "A&B": 1.5 }, output: "regions" });
document.body.innerHTML = toSvg(layout, { showLabels: true });
```

Because it never touches WebAssembly or the DOM, `./svg` works in server-side
rendering and from a CDN as-is.

For rotated rectangles, request `output: "polygons"` or `output: "regions"`
when using the bundled serializer.

`ellipses` carry `semiMajor`, `semiMinor`, and a `rotation` (radians);
`squares`/`rectangles` carry `side` or `width`/`height` centered on `x`, `y`.
`rotatedRectangles` carry `width`, `height`, and `rotation` in radians,
counterclockwise from the positive x-axis. Width and height follow the
rectangle's local axes before rotation.

For exact overlap shading rather than translucent stacking, switch to
`output: "regions"`, give each region its own fill from its `combination`, and
draw each piece's `outer` ring (plus any `holes`) as one `<path>`. See the
[Fitter Pipeline](../../concepts/fitter-pipeline/index.md) chapter for how regions are
derived.

## Pick a Different Shape {#pick-a-different-shape}

```js
euler({ sets: { A: 5, B: 3, "A&B": 1.5 }, shape: "ellipse" });

const boxes = euler({
  sets: { A: 5, B: 3, "A&B": 1.5 },
  shape: "rotatedRectangle",
  output: "polygons",
});
```

`shape` is one of `"circle"`, `"ellipse"`, `"square"`, `"rectangle"`, or
`"rotatedRectangle"`. Ellipses have more freedom than circles and often fit
three or more sets noticeably better. Rotated rectangles let straight-edged
boxes turn and use derivative-free fitting; see [Shapes](../../concepts/shapes/index.md).

## Venn Diagrams {#venn-diagrams}

For a fixed, *non*-proportional Venn template (the classic overlapping outlines),
use `venn` instead; it ignores set sizes and just lays out `n` sets:

```js
import { venn } from "@jolars/eunoia";

const layout = venn({ n: 3 }); // ellipses, 1 ≤ n ≤ 5
layout.polygons; // one outline per set; output defaults to "polygons"
```

Pick the shape with `shape`. `"ellipse"` (default) is the only one that
reaches `n = 5`; `"circle"` gives the classic 1–3-circle diagrams, and
`"square"`/`"rectangle"` are axis-aligned and support up to three sets.
`"rotatedRectangle"` supports up to four:

```js
venn({ n: 3, shape: "circle" }); // classic three-circle Venn
venn({ n: 4, shape: "rotatedRectangle" });
```

## Labels {#labels}

Interior labels come for free: each shape (and each region) carries a
`labelAnchor`, and `"regions"` mode adds `setAnchors`. When a region is too small
to hold its label, eunoia can place it outside with a leader line via
`placeLabelsForRegions`. That involves measuring rendered text and (often) a
resize loop, covered in [Label Placement](../../concepts/label-placement/index.md).

All three entry points ship from the one package: `@jolars/eunoia` (the bundler
default), `@jolars/eunoia/web` (bundler-less, `init()`), and `@jolars/eunoia/svg`
(wasm-free SVG). For the complete option and return-type listing, see the
TypeScript definitions shipped with the
[npm package](https://www.npmjs.com/package/@jolars/eunoia).
