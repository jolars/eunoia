# C ABI Contract {#c-abi-contract}

`eunoia-capi` is a thin C ABI seam over the Rust core, meant for hosts whose
only interop path is a C ABI—Julia today (via `ccall`/`Libdl`), and potentially
Go (cgo), C/C++, or Zig. Hosts with a native Rust-binding framework (JavaScript
via wasm-bindgen, Python via PyO3, R via extendr) bind the core directly and
never touch this surface.

Diagram and placement calls pass a JSON string and receive a JSON string.
[`Eunoia.jl`](https://github.com/jolars/Eunoia.jl) is the reference consumer.
The Rust source (`crates/eunoia-capi/src/lib.rs`) defines the ABI.

## The Contract in One Paragraph {#the-contract-in-one-paragraph}

Build a JSON request, hand its NUL-terminated bytes to one of the entry points,
and read back a freshly allocated JSON string. Check the boolean `ok` in the
response. On success the payload fields sit next to `"ok": true`. On failure
the response contains `"ok": false` and an `error` message. The JSON endpoints
also catch panics from the core and return them as errors. Release every
returned string exactly once with `eunoia_free`.

## Exported Symbols {#exported-symbols}

All symbols use the C calling convention. Strings are NUL-terminated UTF-8.

  | Symbol                    | C signature                                   | Returns                         |
  | ------------------------- | --------------------------------------------- | ------------------------------- |
  | `eunoia_euler`            | `char *eunoia_euler(const char *)`            | fitted Euler layout envelope    |
  | `eunoia_euler_initial_only` | `char *eunoia_euler_initial_only(const char *)` | initial Euler layout envelope |
  | `eunoia_record_trajectory` | `char *eunoia_record_trajectory(const char *)` | fitter trajectory envelope |
  | `eunoia_venn`             | `char *eunoia_venn(const char *)`             | canonical Venn layout envelope  |
  | `eunoia_place_labels`     | `char *eunoia_place_labels(const char *)`     | label/leader placement envelope |
  | `eunoia_label_boxes`      | `char *eunoia_label_boxes(const char *)`       | label obstacle boxes envelope   |
  | `eunoia_place_set_labels` | `char *eunoia_place_set_labels(const char *)` | exterior set-label envelope     |
  | `eunoia_place_glyphs`     | `char *eunoia_place_glyphs(const char *)`     | glyph placement envelope        |
  | `eunoia_place_glyph_boxes`| `char *eunoia_place_glyph_boxes(const char *)`| member-label box envelope       |
  | `eunoia_version`          | `char *eunoia_version(void)`                  | crate version string            |
  | `eunoia_free`             | `void eunoia_free(char *)`                    | —                               |

Use the C signatures above to declare the functions you call.

## Building the Library {#building-the-library}

`eunoia-capi` builds as both a `cdylib` (for runtime `dlopen`, as Julia does)
and a `staticlib`:

```bash
cargo build -p eunoia-capi --release
```

That writes `libeunoia_capi.{so,dylib}` (and `eunoia_capi.dll` on Windows), plus
`libeunoia_capi.a`, into `target/release/`. The crate compiles with the core's
`parallel` feature on, so the restart loop is rayon-parallel inside each call.

## `eunoia_euler` {#eunoia_euler}

Fits an area-proportional Euler diagram from set sizes and returns a layout.

Request:

```json
{
  "sets": [
    { "combination": "A", "size": 5 },
    { "combination": "B", "size": 3 },
    { "combination": "A&B", "size": 1 }
  ],
  "shape": "circle",
  "seed": 1
}
```

  | Field        | Type                           | Default       | Meaning                                                                                          |
  | ------------ | ------------------------------ | ------------- | ------------------------------------------------------------------------------------------------ |
  | `sets`       | array of `{combination, size}` | *(required)*  | Sizes keyed by combination string (`"A"`, `"A&B"`, …).                                           |
  | `shape`      | string                         | `"circle"`    | `"circle"`, `"ellipse"`, `"square"`, `"rectangle"`, or `"rotated_rectangle"`.                    |
  | `input_type` | string                         | `"exclusive"` | `"exclusive"` (disjoint pieces) or `"inclusive"` (full set unions).                              |
  | `complement` | number                         | —             | Area outside every set; fits a bounding container. See [Complement](../../concepts/complement/index.md). |
  | `seed`       | integer                        | —             | RNG seed for reproducible fits.                                                                  |
  | `max_sets`   | integer                        | core default  | Raise the set-count ceiling (clamped core-side).                                                 |

All remaining fields are optional fitting and plotting knobs; omitting one keeps
the core default. The enum-valued knobs are **snake_case** strings, validated up
front (a bad token errors regardless of the other inputs):

  | Field                               | Type    | Valid tokens/notes                                                                                                                                                                                                       |
  | ----------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
  | `loss`                              | string  | `sum_squared`, `sum_absolute`, `sum_absolute_region_error`, `sum_squared_region_error`, `max_absolute`, `max_squared`, `root_mean_squared`, `stress`, `diag_error`, `log_sum_absolute`, and the six `smooth_*` variants. |
  | `loss_eps`                          | number  | Smoothing `eps` for the `smooth_*` losses (default `1e-3`); ignored otherwise.                                                                                                                                           |
  | `optimizer`                         | string  | `levenberg_marquardt`, `bounded_levenberg_marquardt`, `lbfgs`, `nelder_mead`, `mads`, `cmaes`, `cmaes_lm`, `cmaes_bounded_lm`.                                                                                                                          |
  | `optimizer_pool`                    | array of strings | Final-stage optimizers to cycle through across restarts. Accepts the same tokens as `optimizer`. |
  | `mds_solver`                        | string  | `lbfgs`, `levenberg_marquardt`.                                                                                                                                                                                          |
  | `mds_solver_pool`                   | array of strings | Initial-layout solvers to cycle through across restarts. Accepts the same tokens as `mds_solver`. |
  | `initial_sampler`                   | string  | `uniform`, `latin_hypercube`.                                                                                                                                                                                            |
  | `n_restarts`                        | integer | Random restarts of the two-phase fit; lowest loss kept.                                                                                                                                                                  |
  | `cmaes_fallback_threshold`          | number  | Loss above which the CMA-ES escape kicks in.                                                                                                                                                                             |
  | `max_iterations`                    | integer | Per-optimizer iteration cap.                                                                                                                                                                                             |
  | `tolerance`, `xtol`, `ftol`, `gtol` | number  | Convergence tolerances.                                                                                                                                                                                                  |
  | `jobs`                              | integer | Parallel restart job count.                                                                                                                                                                                              |
  | `n_vertices`                        | integer | Vertices per polygonized shape/region (default `200`).                                                                                                                                                                   |
  | `label_precision`                   | number  | Pole-of-inaccessibility anchor precision (default `0.01`).                                                                                                                                                               |
  | `sliver_threshold`                  | number  | Sliver-rejection fraction (default `1e-3`).                                                                                                                                                                              |

These mirror the Rust `Fitter`/`PlotOptions`; the defaults are what you want
unless you are deliberately exploring. See the [Fitter
pipeline](../../concepts/fitter-pipeline/index.md) chapter for what they do.

The default optimizer for shapes with analytic gradients is `cmaes_bounded_lm`,
which uses bounded Levenberg-Marquardt for its retry and polishing stages.
The old tokens `trf` and `cmaes_trf` remain accepted as deprecated synonyms for
`bounded_levenberg_marquardt` and `cmaes_bounded_lm`, respectively.

Each pool takes precedence over its corresponding single solver field. A fit
with an empty pool returns an error. Repeating a token assigns that solver more
restarts per cycle.

For final-layout unbounded LM stages, `tolerance` sets the relative model-reduction
threshold (default `1e-3`), and `ftol` overrides it. The test checks both actual and
predicted reduction. `xtol` bounds the relative attempted step (default
`1e-6`), and `gtol` bounds residual/Jacobian-column orthogonality (default
`1e-8`). Zero disables the corresponding LM test. Bounded LM uses `gtol` as an
absolute scaled-gradient threshold instead; it ignores `xtol` and `ftol`.
L-BFGS uses `tolerance` for its absolute gradient-norm and cost-change tests.
All four values must be finite and nonnegative; invalid values return an error.

Success response (abridged):

```json
{
  "ok": true,
  "shape": "circle",
  "shapes": [
    { "type": "circle", "label": "A", "x": -0.6, "y": 0.0, "radius": 1.26,
      "label_anchor": { "x": -0.9, "y": 0.0 } },
    { "type": "circle", "label": "B", "x": 1.0, "y": 0.0, "radius": 0.98,
      "label_anchor": { "x": 1.2, "y": 0.0 } }
  ],
  "metrics": {
    "loss": 0.0001, "stress": 0.002, "diag_error": 0.001, "iterations": 42,
    "region_error": { "A": 0.01, "B": 0.02, "A&B": 0.005 },
    "target_areas": { "A": 5, "B": 3, "A&B": 1 },
    "fitted_areas": { "A": 5.01, "B": 2.98, "A&B": 1.02 }
  },
  "plot_data": {
    "region_pieces": { "A": [ { "outer": [[x, y], …], "holes": [] } ], "A&B": [ … ] },
    "region_anchors": { "A": [x, y], "A&B": [x, y] },
    "region_areas": { "A": 5.01, "A&B": 1.02 },
    "set_anchors": { "A": [x, y], "B": [x, y] },
    "set_anchor_regions": { "A": "A", "B": "B" },
    "shape_outlines": { "A": [[x, y], …], "B": [[x, y], …] }
  }
}
```

- `shapes` is a tagged union on `type`. Per shape the geometry fields vary: `circle` has `radius`; `ellipse` has `semi_major`/`semi_minor`/`rotation`; `square` has `side`; `rectangle` has `width`/`height`; `rotated_rectangle` adds `rotation`. Every variant carries `label` and a `label_anchor` point.
- `metrics` maps are keyed by combination string (always exclusive form). See [Goodness of Fit](../../concepts/goodness-of-fit/index.md).
- `plot_data` carries renderable geometry: every coordinate is an `[x, y]` pair, region keys are combination strings, set keys are set names. `set_anchor_regions` pairs a set's label with the region it anchored to (by key, so renderers needn't compare floats); sets that fell back to the whole-shape pole are omitted.
- `container` (`{x, y, width, height}`) is present only when the request set `complement`.

## `eunoia_euler_initial_only` {#eunoia_euler_initial_only}

Returns an Euler layout from the MDS initialization stage. Use the same
request and response format as [`eunoia_euler`](#eunoia_euler). This endpoint
skips the final area optimization.

## `eunoia_record_trajectory` {#eunoia_record_trajectory}

Records one Euler fit for diagnostics or animation. Use the
[`eunoia_euler`](#eunoia_euler) request format with `sets`, `shape`,
`input_type`, and `max_sets`. The seed defaults to `0`. Use `max_iterations`,
`tolerance`, `xtol`, `ftol`, and `gtol` to tune the final stage. Recording
uses Levenberg-Marquardt, reports sum-squared region-area loss, and skips
layout normalization and packing. Requests with a complement return an
error. Rotated rectangles lack the gradients needed to refine the final
layout in this diagnostic path.

The success response contains `shape` and a `frames` array in playback order.
Each frame contains `stage` (`"init"`, `"mds"`, or `"final"`), `iteration`
within the stage, `cost`, and `shapes`. Each shape uses the tagged geometry
and set label from the Euler layout format. Frames omit `label_anchor`.

## `eunoia_venn` {#eunoia_venn}

Lays out a canonical n-set Venn diagram—a fixed template, *not* proportional
(sizes are ignored, every intersection is drawn).

```json
{ "names": ["A", "B", "C"], "shape": "circle" }
```

  | Field        | Type            | Default      | Meaning                                                                 |
  | ------------ | --------------- | ------------ | ----------------------------------------------------------------------- |
  | `names`      | array of string | *(required)* | Set names, in order; their count selects the arrangement.               |
  | `shape`      | string          | `"circle"`   | Same shape tokens as `eunoia_euler`.                                    |
  | `complement` | number          | —            | Frames the diagram with a bounding container (surfaced as `container`). |

The response is the same `LayoutOut` envelope as `eunoia_euler`. Circles,
squares, and axis-aligned rectangles support up to three sets; rotated
rectangles support up to four, and ellipses support up to five.

## `eunoia_place_labels` {#eunoia_place_labels}

Resolves one collision-aware label position (and leader-line geometry where
needed) per region, given the region polygons and **caller-measured** label box
sizes. This usually means a render → measure → re-place loop; see [Label
placement](../../concepts/label-placement/index.md).

```json
{
  "regions": {
    "A": [ { "outer": [[x, y], …], "holes": [] } ],
    "A&B": [ { "outer": [[x, y], …], "holes": [] } ]
  },
  "sizes": { "A": [0.4, 0.2], "A&B": [0.3, 0.15] },
  "container": { "x": -2, "y": -1.5, "width": 4, "height": 3 },
  "strategy": { "leader": { "type": "straight" }, "tether": "poi" }
}
```

  | Field       | Type                       | Notes                                                                       |
  | ----------- | -------------------------- | --------------------------------------------------------------------------- |
  | `regions`   | `combo → [{outer, holes}]` | Region pieces; `outer` is a CCW ring, `holes` are CW rings, `[x, y]` pairs. |
  | `sizes`     | `combo → [width, height]`  | Measured label box sizes, in diagram units.                                 |
  | `container` | `{x, y, width, height}`    | Optional bounding frame.                                                    |
  | `strategy`  | object                     | Optional; omitted fields keep core defaults (see below).                    |

Set `leader.type` to `"straight"` (default), `"elbow"`, or `"interior"`. The
interior mode omits labels that do not fit from the returned map. The deprecated
`leader.placement` values (`"raycast"`, `"force_directed"`, and `"matched"`)
remain available for callers that explicitly choose a straight solver.

Set `leader.margin` to control clearance or `leader.min_gap` to space elbow
labels. `tether` chooses `"poi"` (default) or `"boundary"`. `leader_gap` sets
the gap from label to leader, and `precision` controls interior search accuracy.

Straight strategies test alternative exits to reduce traversal through other
regions. Without a container, they also search for shorter leaders into nearby
gaps and penalize the distance traveled through other regions. Both passes
preserve label clearance and matched angular order. Elbow leaders use separate
column-based routing.

Only regions present in **both** `regions` and `sizes` get a placement. The
success payload is a `placements` map:

```json
{
  "ok": true,
  "placements": {
    "A": { "anchor": [x, y], "kind": "interior" },
    "A&B": {
      "anchor": [x, y], "kind": "exterior_raycast",
      "tether": [x, y], "leader_end": [x, y], "leader_waypoints": [[x, y]]
    }
  }
}
```

`kind` is `interior`, `exterior_raycast`, `exterior_force_directed`,
`exterior_elbow`, `exterior_matched`, or `unknown` (forward-compat). `tether`,
`leader_end`, and `leader_waypoints` appear only for exterior placements that
need a leader line.

## `eunoia_label_boxes` {#eunoia_label_boxes}

Converts measured labels into rectangular obstacles for glyph placement. Pass
the `placements` object from [`eunoia_place_labels`](#eunoia_place_labels),
the corresponding `sizes` map, and optional `padding` in diagram units.
Each box uses its placement's `anchor` as the center. Positive padding
expands the box on all four sides. The default is zero.

The success response contains a `boxes` array of `{x, y, width, height}`
objects in combination key order. Only placements with a matching,
positive measured width and height produce boxes. Pass this array as
`options.obstacles` to either glyph-placement endpoint.

## `eunoia_place_set_labels` {#eunoia_place_set_labels}

Resolves one label position per **set**, sitting just outside that set's own
shape with no leader line. The sibling of `eunoia_place_labels`: keyed by set
name rather than region, and it needs the shape outlines
(`plot_data.shape_outlines`) rather than the region pieces, because what it hugs
is the set's own silhouette. See [Label
placement](../../concepts/label-placement/index.md).

For nested sets, the sweep favors keeping the inner label inside the enclosing
outline, clear of its boundary, while still outside its own shape. Shape
clearance remains best-effort when space is tight or the collision guard moves
a label.

```json
{
  "outlines": { "A": [[x, y], …], "B": [[x, y], …] },
  "sizes": { "A": [0.4, 0.2], "B": [0.4, 0.2] },
  "container": { "x": -2, "y": -1.5, "width": 4, "height": 3 },
  "strategy": { "margin": 0.05, "angular_steps": 180 }
}
```

  | Field       | Type                     | Notes                                                              |
  | ----------- | ------------------------ | ------------------------------------------------------------------ |
  | `outlines`  | `set → [[x, y], …]`      | Closed ring per set — `plot_data.shape_outlines` verbatim.         |
  | `sizes`     | `set → [width, height]`  | Measured label box sizes, in diagram units.                        |
  | `container` | `{x, y, width, height}`  | Optional; labels that fit inside it are preferred.                 |
  | `strategy`  | object                   | Optional; omitted fields keep core defaults.                       |

The `strategy` knobs: `margin` is the gap between the outline and the label box
(default half the label height); `angular_steps` is the number of candidate
angles swept around each shape (default 180, clamped up to 8); `obstacles` is a
list of `{x, y, width, height}` keep-out boxes — pass the measured region-label
boxes so set names avoid the quantities; `precision` is the
pole-of-inaccessibility precision.

Only sets present in **both** `outlines` and `sizes` get a placement. The
success payload is a `placements` map keyed by set name:

```json
{
  "ok": true,
  "placements": {
    "A": { "anchor": [x, y], "kind": "exterior_set" },
    "B": { "anchor": [x, y], "kind": "exterior_set" }
  }
}
```

`kind` is always `exterior_set`, and there is no leader geometry: the label is
adjacent to the shape it names, so there is nothing to connect.

## `eunoia_place_glyphs` {#eunoia_place_glyphs}

Set `options.boundary_gap` to control clearance to region edges, holes, and
label obstacles independently of `gap`. Centers keep a distance of at least
`radius * (1 + boundary_gap)` from these boundaries, while the minimum
center-to-center distance remains `2 * radius * (1 + gap)`. When
`boundary_gap` is omitted, automatic coverage placement prefers more edge
clearance where possible. Other arrangements and fixed radii use `gap`.

Packs equally-sized circular glyphs—one mark per data unit,
eulerGlyphs-style—inside each region, given the region polygons and a
per-region count. See [Glyphs](../../concepts/glyphs/index.md).

```json
{
  "regions": {
    "A": [ { "outer": [[x, y], …], "holes": [] } ],
    "A&B": [ { "outer": [[x, y], …], "holes": [] } ]
  },
  "counts": { "A": 20, "A&B": 5 },
  "options": { "arrangement": "uniform", "gap": 0.25 }
}
```

  | Field     | Type                       | Notes                                                                       |
  | --------- | -------------------------- | --------------------------------------------------------------------------- |
  | `regions` | `combo → [{outer, holes}]` | Region pieces; `outer` is a CCW ring, `holes` are CW rings, `[x, y]` pairs. |
  | `counts`  | `combo → integer`          | Glyphs to place per region; zero or missing skips the region.               |
  | `options` | object                     | Optional; omitted fields keep core defaults (see below).                    |

Omit `arrangement` for `"coverage"`, a seeded scatter refined to reduce
empty space. Other options are `"uniform"` (hexagonal lattice),
`"rectangular"` (aligned grid), `"low_discrepancy"` (Halton candidates),
and `"random"` (seeded scatter). `seed` (default `0`) and `max_attempts`
(default `300`) affect coverage and random scatter. `precision` (default
`0.01`) tunes the pole-of-inaccessibility search.

Set `radius` for a fixed glyph radius. With automatic sizing, coverage caps
the diameter at 5% of the longest diagram span. `gap` defaults to `0.10`.
Use `obstacles` to pass keep-out boxes in the format
`{"x", "y", "width", "height"}` (center and full extents). Glyphs keep the
same clearance to these boxes as to region edges. Degenerate boxes are ignored.

`obstacle_policy` is `"best_effort"` (default, permits overlap when glyphs do
not fit) or `"strict"` (requires clearance and reports overflow in `unplaced`).
Both preserve the automatic radius floor of half the radius chosen without
obstacles; see [Glyphs](../../concepts/glyphs/index.md#label-keep-out).

Only regions present in both `regions` and `counts`, with a positive count, get
glyphs. The success payload carries the diagram-wide radius and the center
points:

```json
{
  "ok": true,
  "radius": 0.21,
  "positions": { "A": [[x, y], …], "A&B": [[x, y], …] },
  "unplaced": { "A": 3 }
}
```

`unplaced` maps each overflowing region to the count that did not fit. It can
be present in either sizing mode, including when strict obstacles block
placement at the automatic radius floor.

## `eunoia_place_glyph_boxes` {#eunoia_place_glyph_boxes}

Packs per-item text boxes—member names—inside each region, given the region
polygons and the `width × height` you measured for every item. The
rectangular-footprint sibling of `eunoia_place_glyphs`. See
[Member labels](../../concepts/glyphs/index.md#member-labels).

```json
{
  "regions": {
    "A": [ { "outer": [[x, y], …], "holes": [] } ],
    "A&B": [ { "outer": [[x, y], …], "holes": [] } ]
  },
  "sizes": { "A": [[0.30, 0.10], [0.24, 0.10]], "A&B": [[0.20, 0.10]] },
  "options": { "arrangement": "uniform", "min_scale": 0.35 }
}
```

  | Field     | Type                       | Notes                                                                        |
  | --------- | -------------------------- | ---------------------------------------------------------------------------- |
  | `regions` | `combo → [{outer, holes}]` | Region pieces, exactly as for `eunoia_place_glyphs`.                         |
  | `sizes`   | `combo → [[w, h], …]`      | One measured box per item, **in the order you want them placed**.            |
  | `options` | object                     | Optional; omitted fields keep core defaults (see below).                     |

The `options` knobs: `arrangement` is `"uniform"` (default, row/shelf packing—
rows of one shared height, boxes left to right at their own widths, the block
centered on the region's pole of inaccessibility) or `"random"` (seeded
rectangular dart throwing); `scale` fixes the diagram-wide box factor (omit for
the auto mode); `min_scale` (default `0.35`) is the lower end of the auto
bracket; `gap` (default `0.25`) is breathing room as a fraction of the **row
height**, not of a radius; `seed`, `max_attempts`, `precision`, `obstacles`,
and `obstacle_policy` behave exactly as in `eunoia_place_glyphs`. Strict
obstacles preserve both `min_scale` and the floor of half the obstacle-free
scale; items that still do not fit are reported in `unplaced`. The returned
boxes remain a prefix of the input.

Set `target_aspect_ratio` to a positive width-to-height ratio to balance
uniform rows. For example, `"target_aspect_ratio": 1.0` favors a roughly
square occupied block, including its halo. The packer maximizes the placed
prefix before preferring the closest candidate ratio, keeping boundary,
hole, and obstacle clearance. This preference does not change automatic
scale selection. Omit it to keep the first complete packing. Non-positive
values disable it, and `"random"` ignores it.

The success payload carries the diagram-wide scale and one `[cx, cy, w, h]`
quad—center plus full extents—per placed item:

```json
{
  "ok": true,
  "scale": 0.82,
  "boxes": { "A": [[cx, cy, w, h], …], "A&B": [[cx, cy, w, h], …] },
  "unplaced": { "A": 3 }
}
```

`boxes[combo]` is always a **prefix** of `sizes[combo]`, so `boxes[combo][i]`
belongs to item `i`—render your text at `fontSize * scale`. Auto-scale only
ever shrinks (the bracket tops out at `1.0`), since the caller owns the
reference font size. Text boxes are much wider than tall, so `unplaced` is far
more common here than for the disc packer; see
[Member labels](../../concepts/glyphs/index.md#member-labels) for what to do about it.

## `eunoia_version` and `eunoia_free` {#eunoia_version-and-eunoia_free}

`eunoia_version()` takes no input and returns the crate version (e.g.
`"%EUNOIA_VERSION%"`) as a string you must free. `eunoia_free(ptr)` releases any
string returned by this library; passing `NULL` is a no-op.

## Combination Keying {#combination-keying}

A combination string is a single set name (`"A"`) or an intersection joined by
`&` with no spaces (`"A&B"`, `"A&B&C"`). Sizes and metrics are in **exclusive**
form (the piece belonging to exactly those sets) unless you set
`input_type: "inclusive"` on the request. Output maps are emitted in sorted key
order, so serialization is deterministic.

## Memory Ownership {#memory-ownership}

The caller owns every `char *` returned by the library, including the version
string and JSON error responses. Release each pointer exactly once with
`eunoia_free` after the last read. Passing `NULL` to `eunoia_free` is safe.

## Errors {#errors}

Failures come back as `{"ok": false, "error": "<message>"}`—a valid envelope, so
you parse it the same way and branch on `ok`. The `error` string is hand-escaped
so the error path can never itself fail to serialize. Representative messages:

- `null input pointer`: the input pointer was `NULL`.
- `input is not valid UTF-8: …`: the bytes weren't UTF-8.
- `invalid JSON: …`: the input didn't parse.
- `invalid optimizer 'x' (want …)`: an enum token was unrecognized.
- `failed to build spec: …` or `failed to fit diagram: …`: the core rejected the spec or the fit failed.
- `panic in eunoia core`: a panic was caught at the boundary.

## Thread-Safety {#thread-safety}

The entry points are pure and stateless: each call is self-contained, holds no
shared state, and exposes no synchronization primitives across the boundary. You
may call them concurrently from multiple threads. The only parallelism is the
rayon restart loop **inside** a single `eunoia_euler` call—it does not leak out.

## Worked Example (C) {#worked-example-c}

A minimal round-trip: declare the prototypes, fit, print, free. Link against the
built library.

```c
#include <stdio.h>

extern char *eunoia_euler(const char *);
extern void  eunoia_free(char *);

int main(void) {
    const char *request =
        "{\"sets\":["
        "{\"combination\":\"A\",\"size\":5},"
        "{\"combination\":\"B\",\"size\":3},"
        "{\"combination\":\"A&B\",\"size\":1}],"
        "\"seed\":1}";

    char *response = eunoia_euler(request);
    printf("%s\n", response);   /* {"ok":true,"shape":"circle",...} */
    eunoia_free(response);
    return 0;
}
```

```bash
cargo build -p eunoia-capi --release
cc example.c -L target/release -leunoia_capi -o example
LD_LIBRARY_PATH=target/release ./example
```
