//! Coverage refinement for a seed packing. Area samples pull their nearest
//! dot toward empty space, subject to the same constraints as the seed.

use super::{clear_of_obstacles, dist_to_rect, ring_bounds};
use crate::geometry::primitives::Point;
use crate::geometry::shapes::Rectangle;
use crate::plotting::regions::{RegionPiece, min_dist_to_rings, point_in_polygon, scan_intervals};

const SWEEPS: usize = 12;

#[inline]
fn distance2(a: Point, b: Point) -> f64 {
    (a.x() - b.x()).powi(2) + (a.y() - b.y()).powi(2)
}

pub(super) fn spread(
    points: &mut Vec<Point>,
    piece: &RegionPiece,
    obstacles: &[Rectangle],
    spacing: f64,
    inset: f64,
    step: f64,
) {
    if points.is_empty() || !step.is_finite() || step <= 0.0 {
        return;
    }

    let samples = sample(piece, obstacles, step);
    if samples.len() <= points.len() {
        return;
    }
    let rings: Vec<_> = std::iter::once(piece.outer.vertices())
        .chain(piece.holes.iter().map(|hole| hole.vertices()))
        .collect();
    let spacing2 = spacing.powi(2);
    let sample_is_clear = |p: Point| {
        clear_of_obstacles(p.x(), p.y(), obstacles, inset)
            && min_dist_to_rings(p.x(), p.y(), &rings) >= inset
    };
    let is_clear = |p: Point| {
        point_in_polygon(&p, &piece.outer)
            && !piece.holes.iter().any(|hole| point_in_polygon(&p, hole))
            && sample_is_clear(p)
    };

    let mut best = points.clone();
    let mut distances: Vec<_> = samples
        .iter()
        .map(|&sample| nearest(sample, points).1)
        .collect();
    let mut best_score = tail_score(&mut distances);
    refine(
        points.clone(),
        &samples,
        is_clear,
        spacing2,
        &mut best,
        &mut best_score,
    );
    // A second seed starts by filling the largest available gaps. In a tight
    // piece it may fail to fill the quota, leaving the complete seed in use.
    let feasible: Vec<_> = samples
        .iter()
        .copied()
        .filter(|&p| sample_is_clear(p))
        .collect();
    if let Some(alternate) = farthest_seed(&feasible, points.len(), spacing2) {
        refine(
            alternate,
            &samples,
            is_clear,
            spacing2,
            &mut best,
            &mut best_score,
        );
    }
    *points = best;
}

fn sample(piece: &RegionPiece, obstacles: &[Rectangle], step: f64) -> Vec<Point> {
    let Some((xmin, xmax, ymin, ymax)) = ring_bounds(piece.outer.vertices()) else {
        return Vec::new();
    };
    // The step comes from the full diagram span, so at most 100 samples fit
    // along either axis. Integer indices also avoid stalled float increments.
    let columns = ((xmax - xmin) / step).ceil().min(100.0) as usize;
    let rows = ((ymax - ymin) / step).ceil().min(100.0) as usize;
    let slices: Vec<_> = (0..rows)
        .map(|j| ymin + (j as f64 + 0.5) * step)
        .take_while(|&y| y < ymax)
        .map(|y| (y, scan_intervals(piece, y)))
        .collect();
    let mut samples = Vec::new();
    for i in 0..columns {
        let x = xmin + (i as f64 + 0.5) * step;
        if x >= xmax {
            break;
        }
        for (y, intervals) in &slices {
            if intervals
                .iter()
                .any(|&(left, right)| x >= left && x < right)
                && obstacles.iter().all(|rect| dist_to_rect(x, *y, rect) > 0.0)
            {
                samples.push(Point::new(x, *y));
            }
        }
    }
    samples
}

fn nearest(p: Point, points: &[Point]) -> (usize, f64) {
    let mut best = (0, distance2(p, points[0]));
    for (i, &q) in points.iter().enumerate().skip(1) {
        let d = distance2(p, q);
        if d < best.1 {
            best = (i, d);
        }
    }
    best
}

fn tail_score(distances: &mut [f64]) -> f64 {
    // Give the least-covered tenth of the sampled area the deciding vote.
    let count = distances.len().div_ceil(10);
    let start = distances.len() - count;
    distances.select_nth_unstable_by(start, f64::total_cmp);
    distances[start..].iter().sum::<f64>() / count as f64
}

fn farthest_seed(samples: &[Point], n: usize, spacing2: f64) -> Option<Vec<Point>> {
    if samples.len() < n {
        return None;
    }
    let (x, y) = samples.iter().fold((0.0, 0.0), |(x, y), p| {
        (
            x + p.x() / samples.len() as f64,
            y + p.y() / samples.len() as f64,
        )
    });
    let first = *samples.iter().min_by(|&&a, &&b| {
        let center = Point::new(x, y);
        distance2(a, center).total_cmp(&distance2(b, center))
    })?;
    let mut points = Vec::with_capacity(n);
    points.push(first);
    let mut nearest: Vec<_> = samples.iter().map(|&p| distance2(first, p)).collect();
    while points.len() < n {
        let (i, &farthest) = nearest
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))?;
        if farthest < spacing2 {
            return None;
        }
        let p = samples[i];
        points.push(p);
        for (distance, &sample) in nearest.iter_mut().zip(samples) {
            *distance = distance.min(distance2(p, sample));
        }
    }
    Some(points)
}

fn refine(
    mut points: Vec<Point>,
    samples: &[Point],
    is_clear: impl Fn(Point) -> bool,
    spacing2: f64,
    best: &mut Vec<Point>,
    best_score: &mut f64,
) {
    let mut distances = vec![0.0; samples.len()];
    let mut goals = vec![(0.0, 0.0, 0.0); points.len()];
    for sweep in 0..=SWEEPS {
        goals.fill((0.0, 0.0, 0.0));
        for (&sample, distance) in samples.iter().zip(&mut distances) {
            let (i, d) = nearest(sample, &points);
            *distance = d;
            let w = d.sqrt();
            let (x, y, weight) = &mut goals[i];
            *x += sample.x() * w;
            *y += sample.y() * w;
            *weight += w;
        }
        let score = tail_score(&mut distances);
        if score < *best_score {
            best.clone_from(&points);
            *best_score = score;
        }
        if sweep == SWEEPS {
            break;
        }
        let mut moved = false;
        for (i, &(x, y, weight)) in goals.iter().enumerate() {
            if weight <= 0.0 {
                continue;
            }
            let p = points[i];
            let dx = x / weight - p.x();
            let dy = y / weight - p.y();
            if dx == 0.0 && dy == 0.0 {
                continue;
            }
            for step in [1.0, 0.5, 0.25, 0.125] {
                let candidate = Point::new(p.x() + dx * step, p.y() + dy * step);
                if is_clear(candidate)
                    && points
                        .iter()
                        .enumerate()
                        .all(|(j, &q)| i == j || distance2(candidate, q) >= spacing2)
                {
                    moved |= candidate != p;
                    points[i] = candidate;
                    break;
                }
            }
        }
        if !moved {
            break;
        }
    }
}
