//! Refine straight leaders without changing their edge type or attachment rule.

use std::f64::consts::TAU;

use super::{
    ExteriorEntry, ExteriorPolicy, InteriorAabb, LeaderStrategy, PlacementStrategy,
    principal_axis_direction, raycast_anchor, raycast_anchor_union, segment_vs_aabb,
    segments_properly_cross, straight_leader,
};
use crate::geometry::primitives::Point;
use crate::geometry::shapes::Rectangle;
use crate::plotting::regions::{RegionPiece, RegionPolygons, signed_clearance};
use crate::spec::Combination;

const TRAVERSAL_PENALTY: f64 = 4.0;
const LABEL_OVERLAP_PENALTY: f64 = 8.0;

struct Obstacle<'a> {
    combo: &'a Combination,
    piece: &'a RegionPiece,
    bounds: InteriorAabb,
}

pub(super) fn refine_straight_leaders(
    entries: &mut [ExteriorEntry],
    regions: &RegionPolygons,
    union: &[RegionPiece],
    bbox: &Rectangle,
    interior_boxes: &[InteriorAabb],
    strategy: &PlacementStrategy,
) {
    if entries.is_empty() {
        return;
    }
    let epsilon = 1e-8 * bbox.width().hypot(bbox.height());
    let obstacles: Vec<_> = regions
        .iter()
        .flat_map(|(combo, pieces)| {
            pieces.iter().filter_map(move |piece| {
                let mut bounds = InteriorAabb {
                    xmin: f64::INFINITY,
                    ymin: f64::INFINITY,
                    xmax: f64::NEG_INFINITY,
                    ymax: f64::NEG_INFINITY,
                };
                for p in piece.outer.vertices() {
                    bounds.xmin = bounds.xmin.min(p.x());
                    bounds.ymin = bounds.ymin.min(p.y());
                    bounds.xmax = bounds.xmax.max(p.x());
                    bounds.ymax = bounds.ymax.max(p.y());
                }
                (piece.outer.vertices().len() >= 3).then_some(Obstacle {
                    combo,
                    piece,
                    bounds,
                })
            })
        })
        .collect();
    #[allow(deprecated)] // Legacy matched placement still preserves label order.
    let matched_margin = match strategy.leader {
        LeaderStrategy::Straight(ExteriorPolicy::Matched { margin }) => {
            Some(margin.unwrap_or_else(|| {
                0.5 * entries.iter().map(|e| e.w.max(e.h)).fold(0.0_f64, f64::max)
            }))
        }
        _ => None,
    };
    // A complement container reserves its entire interior, so only diagrams
    // with a polygon silhouette can place callouts in gaps.
    let search_nearby = !union.is_empty();
    let center = bbox.center();
    let bbox_x = (center.x() - bbox.width() / 2.0)..=(center.x() + bbox.width() / 2.0);
    let bbox_y = (center.y() - bbox.height() / 2.0)..=(center.y() + bbox.height() / 2.0);
    let angle = |p: &Point| (p.y() - bbox.center().y()).atan2(p.x() - bbox.center().x());
    let mut order: Vec<_> = (0..entries.len()).collect();
    order.sort_by(|&a, &b| angle(&entries[a].anchor).total_cmp(&angle(&entries[b].anchor)));
    let mut boxes: Vec<_> = entries
        .iter()
        .map(|e| label_box(&e.anchor, e.w, e.h))
        .collect();
    let mut leaders: Vec<_> = entries
        .iter()
        .map(|e| straight_leader(e, &e.anchor, &regions.get(&e.combo).unwrap()[..], strategy))
        .collect();

    // Later labels see the placements already accepted by this pass.
    for i in 0..entries.len() {
        let entry = &entries[i];
        let pieces = &regions.get(&entry.combo).unwrap()[..];
        let original = leaders[i];
        let original_cost = foreign_length(original, &entry.combo, &obstacles, epsilon);
        let original_length = distance(original.0, original.1);
        let label_overlap: f64 = interior_boxes
            .iter()
            .chain((0..boxes.len()).filter(|&j| i != j).map(|j| &boxes[j]))
            .filter_map(|b| leader_box_interval(original, b, 0.0))
            .map(|(start, end)| (end - start) * original_length)
            .sum();
        let original_hits_label = label_overlap > epsilon;
        let original_weighted_cost = original_length
            + TRAVERSAL_PENALTY * original_cost
            + LABEL_OVERLAP_PENALTY * label_overlap;
        let old_angle = (entry.anchor.y() - entry.poi.y()).atan2(entry.anchor.x() - entry.poi.x());
        let margin = matched_margin.unwrap_or(entry.margin).max(0.0);
        let mut best_anchor = entry.anchor;
        let mut best_leader = original;
        let mut best_score = (original_cost, original_length, 0.0);
        let mut best_hits_label = original_hits_label;
        let neighbors = (matched_margin.is_some() && order.len() > 2).then(|| {
            let pos = order.iter().position(|&idx| idx == i).unwrap();
            let prev = angle(&entries[order[(pos + order.len() - 1) % order.len()]].anchor);
            let next = angle(&entries[order[(pos + 1) % order.len()]].anchor);
            (prev, next)
        });
        let clear = |anchor: &Point, leader: (Point, Point), clearance: f64| {
            if neighbors.is_some_and(|(prev, next)| {
                (angle(anchor) - prev).rem_euclid(TAU) > (next - prev).rem_euclid(TAU)
            }) {
                return false;
            }
            let label = label_box(anchor, entry.w + 2.0 * clearance, entry.h + 2.0 * clearance);
            let padded = label_box(anchor, entry.w + 2.0 * margin, entry.h + 2.0 * margin);
            !obstacles
                .iter()
                .any(|o| box_hits_piece(&padded, o, epsilon))
                && !interior_boxes.iter().any(|b| {
                    boxes_overlap(&label, b, epsilon) || leader_hits_box(leader, b, clearance)
                })
                && !(0..entries.len()).filter(|&j| j != i).any(|j| {
                    boxes_overlap(&label, &boxes[j], epsilon)
                        || leader_hits_box(leader, &boxes[j], clearance)
                        || leader_hits_box(leaders[j], &label, 0.0)
                        || (segments_properly_cross(
                            &leader.0,
                            &leader.1,
                            &leaders[j].0,
                            &leaders[j].1,
                        ) && !segments_properly_cross(
                            &original.0,
                            &original.1,
                            &leaders[j].0,
                            &leaders[j].1,
                        ))
                })
        };
        if original_cost > epsilon || original_hits_label {
            let mut directions = vec![
                (
                    entry.anchor.x() - entry.poi.x(),
                    entry.anchor.y() - entry.poi.y(),
                ),
                principal_axis_direction(pieces),
            ];
            let axis = directions[1];
            directions.push((-axis.0, -axis.1));
            // Vertex bearings include narrow exits where several region boundaries
            // meet; a uniform angular grid alone can miss these entirely.
            for piece in pieces {
                directions.extend(
                    piece
                        .outer
                        .vertices()
                        .iter()
                        .map(|p| (p.x() - entry.poi.x(), p.y() - entry.poi.y())),
                );
            }
            directions.extend((0..64).map(|k| {
                let a = TAU * k as f64 / 64.0;
                (a.cos(), a.sin())
            }));
            let mut directions: Vec<_> = directions
                .into_iter()
                .filter_map(|(x, y)| {
                    let length = x.hypot(y);
                    (length > 0.0 && length.is_finite()).then(|| (x / length, y / length))
                })
                .collect();
            directions.sort_by(|a, b| a.1.atan2(a.0).total_cmp(&b.1.atan2(b.0)));
            directions.dedup_by(|a, b| (a.0 - b.0).hypot(a.1 - b.1) < 1e-12);

            for dir in directions {
                // The silhouette is usually tighter. Keeping the AABB candidate
                // also permits a safe fallback when polygon discretization leaves
                // its expanded label box too close to an edge.
                let anchors = [
                    raycast_anchor_union(&entry.poi, entry.w, entry.h, union, margin, dir),
                    Some(raycast_anchor(
                        &entry.poi, entry.w, entry.h, bbox, margin, dir,
                    )),
                ];
                for anchor in anchors.into_iter().flatten() {
                    if !anchor.x().is_finite() || !anchor.y().is_finite() {
                        continue;
                    }
                    let leader = straight_leader(entry, &anchor, pieces, strategy);
                    let cost = foreign_length(leader, &entry.combo, &obstacles, epsilon);
                    let deviation = ((dir.1.atan2(dir.0) - old_angle + TAU / 2.0).rem_euclid(TAU)
                        - TAU / 2.0)
                        .abs();
                    let score = (cost, distance(leader.0, leader.1), deviation);
                    // Clearing a label can justify some extra traversal.
                    // Bound that detour by the length of the actual overlap.
                    if (!original_hits_label && cost >= original_cost - epsilon)
                        || (original_hits_label
                            && score.1 + TRAVERSAL_PENALTY * cost
                                >= original_weighted_cost - epsilon)
                        || (!best_hits_label && !better(score, best_score, epsilon))
                    {
                        continue;
                    }
                    if !clear(&anchor, leader, 0.0) {
                        continue;
                    }
                    best_anchor = anchor;
                    best_leader = leader;
                    best_score = score;
                    best_hits_label = false;
                }
            }
        }
        if search_nearby {
            // Sample rings around the source, including gaps that an outward
            // ray cast to the far side of the silhouette would skip. Limit
            // the search to shorter placements and charge four extra units
            // of cost per unit of leader drawn through other regions.
            const RADIAL_STEPS: u32 = 24;
            const DIRECTIONS: u32 = 64;
            let clearance = 0.25 * entry.h;
            // A crowded route can have a better exit just past the diagram
            // bounds. Expand the search if it also crosses foreign regions.
            let search_beyond_bbox =
                best_score.0 > epsilon && !clear(&best_anchor, best_leader, clearance);
            let reach = distance(entry.poi, best_anchor);
            let step = (0.5 * entry.w.min(entry.h)).max(reach / f64::from(RADIAL_STEPS));
            let mut best_nearby_cost = if best_hits_label {
                original_weighted_cost
            } else {
                best_score.1 + TRAVERSAL_PENALTY * best_score.0
            };
            let directions: Vec<_> = (0..DIRECTIONS)
                .map(|k| (old_angle + TAU * f64::from(k) / f64::from(DIRECTIONS)).sin_cos())
                .collect();
            for ring in 1..=RADIAL_STEPS {
                let radius = f64::from(ring) * step;
                if radius >= reach {
                    break;
                }
                for &(dy, dx) in &directions {
                    let anchor =
                        Point::new(entry.poi.x() + radius * dx, entry.poi.y() + radius * dy);
                    let outside_bbox =
                        !bbox_x.contains(&anchor.x()) || !bbox_y.contains(&anchor.y());
                    if outside_bbox && !search_beyond_bbox {
                        continue;
                    }
                    let leader = straight_leader(entry, &anchor, pieces, strategy);
                    let length = distance(leader.0, leader.1);
                    let required_clearance = if outside_bbox { clearance } else { 0.0 };
                    if length >= best_score.1 - epsilon
                        || !clear(&anchor, leader, required_clearance)
                    {
                        continue;
                    }
                    let traversal = foreign_length(leader, &entry.combo, &obstacles, epsilon);
                    let cost = length + TRAVERSAL_PENALTY * traversal;
                    if cost < best_nearby_cost - epsilon {
                        best_anchor = anchor;
                        best_leader = leader;
                        best_nearby_cost = cost;
                    }
                }
            }
        }
        boxes[i] = label_box(&best_anchor, entry.w, entry.h);
        leaders[i] = best_leader;
        entries[i].anchor = best_anchor;
    }

    if matches!(
        strategy.leader,
        LeaderStrategy::Straight(ExteriorPolicy::Automatic { margin: None })
    ) {
        compact_straight_leaders(
            entries,
            &mut boxes,
            &mut leaders,
            interior_boxes,
            &obstacles,
            bbox,
            search_nearby,
        );
        spread_crowded_labels(
            entries,
            regions,
            interior_boxes,
            &obstacles,
            bbox,
            search_nearby,
            strategy,
        );
    }
}

fn compact_straight_leaders(
    entries: &mut [ExteriorEntry],
    boxes: &mut [InteriorAabb],
    leaders: &mut [(Point, Point)],
    interior_boxes: &[InteriorAabb],
    obstacles: &[Obstacle<'_>],
    bbox: &Rectangle,
    has_silhouette: bool,
) {
    let bounds = label_box(bbox.center(), bbox.width(), bbox.height());
    let extent = diagram_extent(bounds, obstacles);
    if !extent.is_finite() || extent <= 0.0 {
        return;
    }
    let epsilon = 1e-8 * extent;
    let clearance = 0.015 * extent;
    // Leave room for the outline stroke that may cover the leader at its tether.
    let min_length = 0.045 * extent;
    let min_saving = 0.015 * extent;

    for (i, entry) in entries.iter_mut().enumerate() {
        let (start, end) = leaders[i];
        let length = distance(start, end);
        if !length.is_finite() || length < min_length + min_saving || end == entry.anchor {
            continue;
        }
        let dx = (end.x() - start.x()) / length;
        let dy = (end.y() - start.y()) / length;
        let other_boxes = || {
            interior_boxes.iter().chain(
                boxes
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, b)| b),
            )
        };
        let overlaps_label = other_boxes().any(|b| boxes_overlap(&boxes[i], b, epsilon));
        let mut candidate = None;
        const MAX_SAMPLES: u32 = 400;
        let step = (0.0025 * extent).max(length / f64::from(MAX_SAMPLES));
        for sample in 0..MAX_SAMPLES {
            let remaining = min_length + f64::from(sample) * step;
            let saving = length - remaining;
            if saving < min_saving {
                break;
            }
            // A prefix of the existing leader preserves the tether and cannot
            // introduce a new outline or leader crossing.
            let anchor = Point::new(
                entry.anchor.x() - saving * dx,
                entry.anchor.y() - saving * dy,
            );
            let tip = Point::new(start.x() + remaining * dx, start.y() + remaining * dy);
            let leader = (start, tip);
            let padded = label_box(
                &anchor,
                entry.w + 2.0 * clearance,
                entry.h + 2.0 * clearance,
            );
            if touches_diagram(
                &padded,
                tip,
                (!has_silhouette).then_some(&bounds),
                obstacles,
                clearance,
                epsilon,
            ) {
                continue;
            }
            let has_room = |gap| {
                let padded = label_box(&anchor, entry.w + 2.0 * gap, entry.h + 2.0 * gap);
                !other_boxes()
                    .any(|b| boxes_overlap(&padded, b, epsilon) || leader_hits_box(leader, b, 0.0))
                    && !leaders
                        .iter()
                        .enumerate()
                        .any(|(j, &other)| j != i && leader_hits_box(other, &padded, 0.0))
            };
            if has_room(0.01 * extent) {
                candidate = Some((anchor, leader));
                break;
            }
            // A tighter position can still resolve an existing overlap.
            if overlaps_label && candidate.is_none() && has_room(0.005 * extent) {
                candidate = Some((anchor, leader));
            }
        }
        if let Some((anchor, leader)) = candidate {
            entry.anchor = anchor;
            boxes[i] = label_box(&anchor, entry.w, entry.h);
            leaders[i] = leader;
        }
    }
}

fn spread_crowded_labels(
    entries: &mut [ExteriorEntry],
    regions: &RegionPolygons,
    interior_boxes: &[InteriorAabb],
    obstacles: &[Obstacle<'_>],
    bbox: &Rectangle,
    has_silhouette: bool,
    strategy: &PlacementStrategy,
) {
    let bounds = label_box(bbox.center(), bbox.width(), bbox.height());
    let extent = diagram_extent(bounds, obstacles);
    if !extent.is_finite() || extent <= 0.0 {
        return;
    }
    let epsilon = 1e-8 * extent;
    let gap = 0.015 * extent;
    let mut boxes: Vec<_> = entries
        .iter()
        .map(|e| label_box(&e.anchor, e.w, e.h))
        .collect();
    let mut leaders: Vec<_> = entries
        .iter()
        .map(|e| straight_leader(e, &e.anchor, &regions.get(&e.combo).unwrap()[..], strategy))
        .collect();

    for (i, entry) in entries.iter_mut().enumerate() {
        let other_boxes = || {
            interior_boxes.iter().chain(
                boxes
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, b)| b),
            )
        };
        let padded_box =
            |anchor: &Point| label_box(anchor, entry.w + 2.0 * gap, entry.h + 2.0 * gap);
        let padded = padded_box(&entry.anchor);
        if !other_boxes().any(|b| boxes_overlap(&padded, b, epsilon)) {
            continue;
        }
        let original = leaders[i];
        let foreign: Vec<_> = obstacles
            .iter()
            .filter(|o| o.combo != &entry.combo)
            .map(|o| {
                (
                    o,
                    segment_length_in_piece(original.0, original.1, o, epsilon),
                )
            })
            .collect();
        let pieces = &regions.get(&entry.combo).unwrap()[..];
        // Try the closest moves first. The search is local so spreading a
        // crowded pair does not send its labels across the diagram.
        'search: for ring in 1..=12 {
            let radius = f64::from(ring) * 0.005 * extent;
            for step in 0..16 {
                let (dy, dx) = (TAU * f64::from(step) / 16.0).sin_cos();
                let anchor = Point::new(
                    entry.anchor.x() + dx * radius,
                    entry.anchor.y() + dy * radius,
                );
                let padded = padded_box(&anchor);
                if other_boxes().any(|b| boxes_overlap(&padded, b, epsilon)) {
                    continue;
                }
                let leader = straight_leader(entry, &anchor, pieces, strategy);
                if distance(leader.0, leader.1) < 0.045 * extent
                    || leader.1 == anchor
                    || touches_diagram(
                        &padded,
                        leader.1,
                        (!has_silhouette).then_some(&bounds),
                        obstacles,
                        gap,
                        epsilon,
                    )
                    || other_boxes().any(|b| leader_hits_box(leader, b, 0.005 * extent))
                    || leaders.iter().enumerate().any(|(j, &other)| {
                        j != i
                            && (leader_hits_box(other, &padded, 0.0)
                                || segments_properly_cross(
                                    &leader.0, &leader.1, &other.0, &other.1,
                                ))
                    })
                    || foreign.iter().any(|&(o, before)| {
                        segment_length_in_piece(leader.0, leader.1, o, epsilon)
                            > before + 0.0005 * extent
                    })
                {
                    continue;
                }
                entry.anchor = anchor;
                boxes[i] = label_box(&anchor, entry.w, entry.h);
                leaders[i] = leader;
                break 'search;
            }
        }
    }
}

fn diagram_extent(bounds: InteriorAabb, obstacles: &[Obstacle<'_>]) -> f64 {
    // Fitted regions may extend past a complement container.
    let envelope = obstacles.iter().fold(bounds, |a, o| InteriorAabb {
        xmin: a.xmin.min(o.bounds.xmin),
        ymin: a.ymin.min(o.bounds.ymin),
        xmax: a.xmax.max(o.bounds.xmax),
        ymax: a.ymax.max(o.bounds.ymax),
    });
    (envelope.xmax - envelope.xmin).max(envelope.ymax - envelope.ymin)
}

fn touches_diagram(
    label: &InteriorAabb,
    tip: Point,
    container: Option<&InteriorAabb>,
    obstacles: &[Obstacle<'_>],
    clearance: f64,
    epsilon: f64,
) -> bool {
    let tip_neighborhood = label_box(&tip, 2.0 * clearance, 2.0 * clearance);
    container.is_some_and(|bounds| {
        boxes_overlap(label, bounds, epsilon) || boxes_overlap(&tip_neighborhood, bounds, epsilon)
    }) || obstacles.iter().any(|o| {
        (boxes_overlap(&tip_neighborhood, &o.bounds, epsilon)
            && signed_clearance(tip.x(), tip.y(), o.piece) > -clearance)
            || box_hits_piece(label, o, epsilon)
    })
}

fn distance(a: Point, b: Point) -> f64 {
    (b.x() - a.x()).hypot(b.y() - a.y())
}

fn better(a: (f64, f64, f64), b: (f64, f64, f64), epsilon: f64) -> bool {
    a.0 < b.0 - epsilon
        || ((a.0 - b.0).abs() <= epsilon
            && (a.1 < b.1 - epsilon || ((a.1 - b.1).abs() <= epsilon && a.2 < b.2)))
}

fn label_box(anchor: &Point, w: f64, h: f64) -> InteriorAabb {
    InteriorAabb {
        xmin: anchor.x() - 0.5 * w,
        ymin: anchor.y() - 0.5 * h,
        xmax: anchor.x() + 0.5 * w,
        ymax: anchor.y() + 0.5 * h,
    }
}

fn boxes_overlap(a: &InteriorAabb, b: &InteriorAabb, epsilon: f64) -> bool {
    a.xmax.min(b.xmax) - a.xmin.max(b.xmin) > epsilon
        && a.ymax.min(b.ymax) - a.ymin.max(b.ymin) > epsilon
}

fn leader_hits_box((start, end): (Point, Point), b: &InteriorAabb, clearance: f64) -> bool {
    leader_box_interval((start, end), b, clearance).is_some()
}

fn leader_box_interval(
    (start, end): (Point, Point),
    b: &InteriorAabb,
    clearance: f64,
) -> Option<(f64, f64)> {
    segment_vs_aabb(
        &start,
        &end,
        b.xmin - clearance,
        b.ymin - clearance,
        b.xmax + clearance,
        b.ymax + clearance,
    )
}

fn box_hits_piece(b: &InteriorAabb, obstacle: &Obstacle<'_>, epsilon: f64) -> bool {
    if !boxes_overlap(b, &obstacle.bounds, epsilon) {
        return false;
    }
    let p = obstacle.piece;
    for x in [b.xmin, b.xmax] {
        for y in [b.ymin, b.ymax] {
            if signed_clearance(x, y, p) > epsilon {
                return true;
            }
        }
    }
    for ring in std::iter::once(&p.outer).chain(&p.holes) {
        let vertices = ring.vertices();
        for (a, c) in vertices
            .iter()
            .zip(vertices.iter().cycle().skip(1))
            .take(vertices.len())
        {
            if segment_vs_aabb(
                a,
                c,
                b.xmin + epsilon,
                b.ymin + epsilon,
                b.xmax - epsilon,
                b.ymax - epsilon,
            )
            .is_some()
            {
                return true;
            }
        }
    }
    false
}

fn foreign_length(
    (start, end): (Point, Point),
    own: &Combination,
    obstacles: &[Obstacle<'_>],
    epsilon: f64,
) -> f64 {
    obstacles
        .iter()
        .filter(|o| o.combo != own)
        .map(|o| segment_length_in_piece(start, end, o, epsilon))
        .sum()
}

fn segment_length_in_piece(start: Point, end: Point, obstacle: &Obstacle<'_>, epsilon: f64) -> f64 {
    let length = distance(start, end);
    if length <= epsilon || !leader_hits_box((start, end), &obstacle.bounds, 0.0) {
        return 0.0;
    }
    let d = (end.x() - start.x(), end.y() - start.y());
    let cross = |a: (f64, f64), b: (f64, f64)| a.0 * b.1 - a.1 * b.0;
    let mut cuts = vec![0.0, 1.0];
    for ring in std::iter::once(&obstacle.piece.outer).chain(&obstacle.piece.holes) {
        let vertices = ring.vertices();
        for (a, b) in vertices
            .iter()
            .zip(vertices.iter().cycle().skip(1))
            .take(vertices.len())
        {
            let edge = (b.x() - a.x(), b.y() - a.y());
            let delta = (a.x() - start.x(), a.y() - start.y());
            let denom = cross(d, edge);
            let edge_length = edge.0.hypot(edge.1);
            if denom.abs() <= 8.0 * f64::EPSILON * length * edge_length {
                // Collinear overlaps need endpoints too, so a run along a
                // boundary cannot be mistaken for a run through its interior.
                if cross(delta, d).abs() <= epsilon * length {
                    for p in [a, b] {
                        let t = ((p.x() - start.x()) * d.0 + (p.y() - start.y()) * d.1)
                            / length.powi(2);
                        cuts.push(t.clamp(0.0, 1.0));
                    }
                }
                continue;
            }
            let t = cross(delta, edge) / denom;
            let u = cross(delta, d) / denom;
            let edge_epsilon = epsilon / edge_length;
            if (0.0..=1.0).contains(&t) && (-edge_epsilon..=1.0 + edge_epsilon).contains(&u) {
                cuts.push(t);
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() <= epsilon / length);
    cuts.windows(2)
        .filter(|ts| {
            let t = 0.5 * (ts[0] + ts[1]);
            signed_clearance(start.x() + t * d.0, start.y() + t * d.1, obstacle.piece) > epsilon
        })
        .map(|ts| (ts[1] - ts[0]) * length)
        .sum()
}

#[cfg(test)]
#[allow(deprecated)] // Exercise all legacy strategies.
mod tests;
