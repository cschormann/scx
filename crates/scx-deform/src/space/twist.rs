// Written for solidcorex. Apache-2.0.
//! The twist of a body about an axis ([`TwistMap`]): each slice square to the axis turns about it
//! rigidly, by an angle that follows a smooth law along the twist: evenly from nothing at the
//! start to its whole angle at the end ([`Law::even`]), eased at either end
//! ([`Law::eased`]), or any smooth formula. Material before the start turns rigidly by the
//! law's angle at the start (nothing, for the even and eased laws), and material past the end
//! by its angle at the end.
//!
//! The frame: a point `o` on the axis where the twist starts, the axis' unit direction `a`, and
//! two unit vectors `e1`, `e2` square to it with `e1 x e2 = a`. A point `p` with local
//! coordinates `x = e1.(p - o)`, `y = e2.(p - o)`, `z = a.(p - o)` goes to
//!
//! ```text
//! p' = o + (x cos θ - y sin θ) e1 + (x sin θ + y cos θ) e2 + z a,   θ = A f(clamp(z, 0, L) / L)
//! ```
//!
//! with `L` the twist's length, `A` its angle and `f` its law. The map keeps volumes (its
//! Jacobian determinant is 1) and is one to one whatever the law, so a twist never folds a
//! part into itself.
//!
//! The clamp leaves a crease in the image at the planes `z = 0` and `z = L` where the rate
//! jumps (where the law's slope is not zero), and a jump in curvature where only its
//! curvature is not. A face that crosses one of them has a kinked image no smooth fit follows; the caller
//! splits the body's faces at the two planes first. Each face then
//! lies in one of three pieces, before, within or after the twist, and is mapped by that
//! piece's own smooth map, which agrees with the twist on the face.

use std::sync::Arc;

use crate::space::{Box3, Hessian3, JetEnclosure, SecondJetEnclosure};
use crate::space::{MapFault, SpaceMap};
use scx_num::fmath as det;
use scx_num::frame::Frame;
use scx_num::interval::Ivl;
use scx_num::math::Affine;
use scx_num::units::Length;
use scx_num::vector3d::Point3;
use scx_num::vector3d::Vec3;
use scx_surface::{Plane, Surface, Uv, VolumeMap};

use crate::space::bend::{Limit, PARALLEL_TO_ROUNDING};
use crate::space::law::{Law, bounded_sin_cos as sin_cos_certified};
use crate::space::{Result, SLACK, middle, motion, square_at, square_plane};

const OP: &str = "deform::twist";

/// Largest length or coordinate the twist takes (mm).
const MAX_EXTENT: f64 = 1e7;

/// Most whole turns a twist may make.
const MAX_TURNS: f64 = 1000.0;

/// Which part of the twist a map is ([`TwistMap`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece {
    /// The whole twist: still before the start, twisting between start and end, turned by the
    /// whole angle after the end.
    Whole,
    /// Before the start: turned rigidly by the law's angle at the start.
    Before,
    /// The twist `θ = A f(z / L)` unclamped, wherever the law is defined (it is the twist
    /// between start and end).
    Within,
    /// After the end: turned rigidly by the law's angle at the end.
    After,
}

/// The twist of space about an axis (module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct TwistMap {
    origin: [f64; 3],
    /// Columns of the frame: `e1`, `e2`, `a` (the axis).
    basis: [[f64; 3]; 3],
    length: f64,
    /// The angle `A` the law scales (radians).
    angle: f64,
    /// The law `f`, over `u = z / L`.
    profile: Arc<Law>,
    /// `A f(0)` and `A f(1)`: the turns before the start and past the end.
    start_angle: f64,
    end_angle: f64,
    piece: Piece,
}

fn finite3(v: [f64; 3]) -> bool {
    v.iter().all(|c| c.is_finite() && c.abs() < MAX_EXTENT)
}

fn unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = norm(v);
    (l.is_finite() && l > 1e-12).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The sum of the scaled vectors `terms`.
fn combine(terms: &[(f64, [f64; 3])]) -> [f64; 3] {
    terms.iter().fold([0.0; 3], |acc, (f, v)| {
        [acc[0] + f * v[0], acc[1] + f * v[1], acc[2] + f * v[2]]
    })
}

fn pair(i: Ivl) -> (f64, f64) {
    (i.lo, i.hi)
}

fn all_finite<'a>(it: impl IntoIterator<Item = &'a (f64, f64)>) -> bool {
    it.into_iter()
        .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
}

/// Two places along the axis closer than this are one place (mm).
const SAME_PLACE: f64 = 1e-9;

/// How far along the axis through `origin` along `axis` (measured from `origin`, the way
/// `axis` points) the plane square to it that `place` gives lies: a plane square to the axis, a
/// line in such a plane, or a point it goes through ([`Limit`], as a bend's limits take them).
///
/// # Errors
///
/// [`MapFault`] for a non-finite input, a zero axis, a plane with no normal or
/// not square to the axis, or a line with no length or not square to it (to rounding,
/// [`PARALLEL_TO_ROUNDING`]).
pub fn station(origin: [f64; 3], axis: [f64; 3], place: &Limit) -> Result<f64> {
    if !finite3(origin) || !finite3(axis) {
        return Err(MapFault::new(OP, "the twist axis is not finite"));
    }
    let a = unit(axis).ok_or_else(|| MapFault::new(OP, "the twist axis is zero"))?;
    let at = match *place {
        Limit::Plane { origin: o, normal } => {
            if !finite3(o) || !finite3(normal) {
                return Err(MapFault::new(OP, "a twist plane is not finite"));
            }
            let n = unit(normal).ok_or_else(|| MapFault::new(OP, "a twist plane has no normal"))?;
            let across = cross(n, a);
            if dot(across, across) > PARALLEL_TO_ROUNDING * PARALLEL_TO_ROUNDING {
                return Err(MapFault::new(
                    OP,
                    "a twist's zero or limit plane must be square to its axis",
                ));
            }
            o
        }
        Limit::Line { origin: o, dir } => {
            if !finite3(o) || !finite3(dir) {
                return Err(MapFault::new(OP, "a twist line is not finite"));
            }
            let l = unit(dir).ok_or_else(|| MapFault::new(OP, "a twist line has no length"))?;
            if dot(l, a).abs() > PARALLEL_TO_ROUNDING {
                return Err(MapFault::new(
                    OP,
                    "a twist's zero or limit line must lie square to its axis",
                ));
            }
            o
        }
        Limit::Point { at } => {
            if !finite3(at) {
                return Err(MapFault::new(OP, "a twist point is not finite"));
            }
            at
        }
    };
    Ok(dot(combine(&[(1.0, at), (-1.0, origin)]), a))
}

/// A direction whose part square to the axis is shorter than this (of its unit length) runs along
/// the axis: no turn about it aligns it.
const ALONG_THE_AXIS: f64 = 1e-6;

/// What turns a side of a body into line with a line of the model ([`align`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aligned {
    /// The least turn (radians, right-handed about the axis, a quarter turn at most) that makes the
    /// side parallel to the line, both seen along the axis.
    pub turn: f64,
    /// How far along the axis from its origin the line passes it.
    pub at: f64,
    /// The side's part square to the axis, a unit.
    pub side: [f64; 3],
    /// The side turned a quarter about the axis.
    pub quarter: [f64; 3],
}

/// How far a twist about the axis through `origin` along `axis` must turn the direction `side` to
/// line it up with the line through `line_origin` along `line_dir`, and where along the axis: where
/// that line passes the axis closest.
///
/// # Errors
///
/// [`MapFault`] for a non-finite input, a zero axis, or a side or line with no
/// direction square to the axis.
pub fn align(
    origin: [f64; 3],
    axis: [f64; 3],
    side: [f64; 3],
    (line_origin, line_dir): ([f64; 3], [f64; 3]),
) -> Result<Aligned> {
    if ![origin, axis, side, line_origin, line_dir]
        .into_iter()
        .all(finite3)
    {
        return Err(MapFault::new(OP, "a line is not finite"));
    }
    let a = unit(axis).ok_or_else(|| MapFault::new(OP, "the twist axis is zero"))?;
    let square = |v: [f64; 3]| {
        let v = unit(v)?;
        let across = combine(&[(1.0, v), (-dot(v, a), a)]);
        (norm(across) > ALONG_THE_AXIS).then_some((v, across))
    };
    let runs_along = || MapFault::new(OP, "a line to align runs along the twist axis");
    let (_, s) = square(side).ok_or_else(runs_along)?;
    let s = unit(s).ok_or_else(runs_along)?;
    let (l, across) = square(line_dir).ok_or_else(runs_along)?;
    let from = combine(&[(1.0, line_origin), (-1.0, origin)]);
    // Along the line to where it is closest to the axis.
    let t = -dot(from, across) / dot(across, across);
    let at = dot(combine(&[(1.0, from), (t, l)]), a);
    let turn = det::atan2(dot(cross(s, across), a), dot(s, across));
    // A line runs both ways.
    let (pi, quarter) = (std::f64::consts::PI, std::f64::consts::FRAC_PI_2);
    let turn = if turn > quarter + PARALLEL_TO_ROUNDING {
        turn - pi
    } else if turn < PARALLEL_TO_ROUNDING - quarter {
        turn + pi
    } else {
        turn
    };
    if !(turn.is_finite() && at.is_finite()) {
        return Err(MapFault::new(OP, "a line is not finite"));
    }
    Ok(Aligned {
        turn,
        at,
        side: s,
        quarter: cross(a, s),
    })
}

/// The direction (a unit, square to `axis`) in which a box with sides `size` along X, Y and Z is
/// widest across `axis`: along the side that reaches furthest square to it, the first of two as
/// long. `None` for no axis or a box with no width across it.
#[must_use]
pub fn widest_across(axis: [f64; 3], size: [f64; 3]) -> Option<[f64; 3]> {
    let a = unit(axis)?;
    let [x, y, z] = size;
    let mut widest: Option<(f64, [f64; 3])> = None;
    for (side, size) in [
        ([1.0, 0.0, 0.0], x),
        ([0.0, 1.0, 0.0], y),
        ([0.0, 0.0, 1.0], z),
    ] {
        let across = combine(&[(1.0, side), (-dot(side, a), a)]);
        let reach = size.abs() * norm(across);
        // Written so a NaN is left out.
        let wider = reach > widest.map_or(0.0, |(most, _)| most * (1.0 + 1e-9));
        if wider {
            widest = Some((reach, across));
        }
    }
    unit(widest?.1)
}

/// The stretch of the axis through `origin` along `axis` (from `origin`, as [`station`]
/// measures) that the box `lo`..`hi` spans: its corners' least and greatest stations. A body
/// inside the box lies within it.
#[must_use]
pub fn box_cover(origin: [f64; 3], axis: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> [f64; 2] {
    let a = unit(axis).unwrap_or([0.0, 0.0, 1.0]);
    let (mut z_lo, mut z_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for corner in 0..8_u32 {
        let pick = |d: u32, l: f64, h: f64| if corner >> d & 1 == 0 { l } else { h };
        let c = [
            pick(0, lo[0], hi[0]),
            pick(1, lo[1], hi[1]),
            pick(2, lo[2], hi[2]),
        ];
        let z = dot(combine(&[(1.0, c), (-1.0, origin)]), a);
        z_lo = z_lo.min(z);
        z_hi = z_hi.max(z);
    }
    [z_lo, z_hi]
}

impl TwistMap {
    /// The twist about the axis through `origin` along `axis`, starting at `origin` and
    /// turning by `angle` (radians, right-handed about `axis`) over `length` along it.
    ///
    /// # Errors
    ///
    /// [`MapFault`] for a non-finite or out-of-range input, a zero axis, a
    /// length not above zero, or an angle of more than [`MAX_TURNS`] turns.
    pub fn new(origin: [f64; 3], axis: [f64; 3], length: f64, angle: f64) -> Result<Self> {
        Self::with_law(origin, axis, length, angle, Law::even())
    }

    /// The twist about the axis through `origin` along `axis`, starting at `origin`, whose
    /// angle at `z` along it is `angle f(z / length)` with `f` the law `profile`, held at its
    /// ends' values before the start and past the end.
    ///
    /// # Errors
    ///
    /// As [`TwistMap::new`], and for a law that is not defined or not smooth (its first three
    /// derivatives bounded) somewhere from `u = 0` to `u = 1`, nested too deeply, or turning by
    /// more than [`MAX_TURNS`] turns.
    pub fn with_law(
        origin: [f64; 3],
        axis: [f64; 3],
        length: f64,
        angle: f64,
        profile: Law,
    ) -> Result<Self> {
        if !finite3(origin) || !finite3(axis) {
            return Err(MapFault::new(OP, "the twist axis is not finite"));
        }
        if !(length.is_finite() && length > 0.0 && length < MAX_EXTENT) {
            return Err(MapFault::new(OP, "the twist's length must be above zero"));
        }
        if !(angle.is_finite() && angle.abs() <= MAX_TURNS * std::f64::consts::TAU) {
            return Err(MapFault::new(
                OP,
                "the twist angle is not finite or is too large",
            ));
        }
        let a = unit(axis).ok_or_else(|| MapFault::new(OP, "the twist axis is zero"))?;
        // `e1`: square to `a`, from the world axis least along it.
        let least = if a[0].abs() <= a[1].abs() && a[0].abs() <= a[2].abs() {
            [1.0, 0.0, 0.0]
        } else if a[1].abs() <= a[2].abs() {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let e1 =
            unit(cross(least, a)).ok_or_else(|| MapFault::new(OP, "the twist axis is zero"))?;
        let e2 = cross(a, e1);
        let basis = [
            [e1[0], e2[0], a[0]],
            [e1[1], e2[1], a[1]],
            [e1[2], e2[2], a[2]],
        ];
        if !profile.is_shallow() {
            return Err(MapFault::new(
                OP,
                "the twist's formula is nested too deeply",
            ));
        }
        if profile.first_rough(0.0, 1.0).is_some() {
            return Err(MapFault::new(
                OP,
                "the twist's formula is not defined, or not smooth, somewhere from u = 0 to 1",
            ));
        }
        let most = (0..64_u32)
            .map(|i| {
                let u = Ivl::new(f64::from(i) / 64.0, f64::from(i + 1) / 64.0);
                profile.jet(u).map_or(f64::INFINITY, |j| j.v.mag())
            })
            .fold(0.0_f64, f64::max);
        let turn = most * angle.abs();
        if turn.is_nan() || turn > MAX_TURNS * std::f64::consts::TAU {
            return Err(MapFault::new(
                OP,
                "the twist turns too far somewhere along it",
            ));
        }
        let (Some(f0), Some(f1)) = (profile.value(0.0), profile.value(1.0)) else {
            return Err(MapFault::new(
                OP,
                "the twist's formula is not defined at its ends",
            ));
        };
        Ok(Self {
            origin,
            basis,
            length,
            angle,
            profile: Arc::new(profile),
            start_angle: angle * f0,
            end_angle: angle * f1,
            piece: Piece::Whole,
        })
    }

    /// The steady twist about the axis through `origin` along `axis`: it turns by nothing at
    /// the plane square to the axis that `zero` gives, and by `angle` (radians, right-handed
    /// about `axis`) more for each `per` along the axis from there, the other way on the other
    /// side. It runs between the planes `limits` give (at most two); a side with no limit runs
    /// on to `cover`, the stretch of the axis (`[lo, hi]`, measured from `origin`) the
    /// deformed material spans, so that material is all twisted. Past either end the material
    /// turns rigidly by the turn there.
    ///
    /// One limit is the twist's end on its own side of the zero, so it may not be at the zero;
    /// two may hold the zero between them or not.
    ///
    /// # Errors
    ///
    /// As [`TwistMap::new`], and [`MapFault`] for a `per` not above zero, more
    /// than two limits, a zero or limit not square to the axis ([`station`]), a single limit at
    /// the zero, two limits at one place, or a span with no length.
    pub fn steady(
        origin: [f64; 3],
        axis: [f64; 3],
        zero: &Limit,
        angle: f64,
        per: f64,
        limits: &[Limit],
        cover: [f64; 2],
    ) -> Result<Self> {
        if !(per.is_finite() && per > 0.0 && per < MAX_EXTENT) {
            return Err(MapFault::new(
                OP,
                "the length the twist's angle is turned over must be above zero",
            ));
        }
        if !(angle.is_finite() && cover.iter().all(|c| c.is_finite() && c.abs() < MAX_EXTENT)) {
            return Err(MapFault::new(OP, "the twist angle is not finite"));
        }
        let z0 = station(origin, axis, zero)?;
        let at: Vec<f64> = limits
            .iter()
            .map(|l| station(origin, axis, l))
            .collect::<Result<_>>()?;
        let (lo, hi) = match at.as_slice() {
            [] => (cover[0].min(cover[1]), cover[0].max(cover[1])),
            [l] => {
                if (l - z0).abs() <= SAME_PLACE {
                    return Err(MapFault::new(
                        OP,
                        "a single limit cannot be at the twist's zero: it would not say which \
                         side the twist runs on",
                    ));
                }
                if *l < z0 {
                    (*l, cover[1].max(z0))
                } else {
                    (cover[0].min(z0), *l)
                }
            }
            [a, b] => {
                if (a - b).abs() <= SAME_PLACE {
                    return Err(MapFault::new(OP, "the twist's two limits are at one place"));
                }
                (a.min(*b), a.max(*b))
            }
            _ => {
                return Err(MapFault::new(
                    OP,
                    "a twist takes at most two limits, one at each end",
                ));
            }
        };
        let length = hi - lo;
        if !(length.is_finite() && length > SAME_PLACE) {
            return Err(MapFault::new(
                OP,
                "the twist spans no length: nothing to twist",
            ));
        }
        let a = unit(axis).ok_or_else(|| MapFault::new(OP, "the twist axis is zero"))?;
        let start = combine(&[(1.0, origin), (lo, a)]);
        // The turn at `lo + u L` is `angle (lo + u L - z0) / per`: the even law shifted so it is
        // nothing at the zero, scaled by the whole span's turn.
        let whole = angle * length / per;
        let law = Law::var().plus(Law::constant((lo - z0) / length));
        Self::with_law(start, axis, length, whole, law)
    }

    /// The planes square to the axis where the twist's rate jumps (its start and its end) that
    /// cut a body inside the box `lo`..`hi`: those the box reaches past on both sides by more
    /// than rounding.
    #[must_use]
    pub fn cut_planes(&self, lo: [f64; 3], hi: [f64; 3]) -> Vec<Plane> {
        let (mut z_lo, mut z_hi, mut reach) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64);
        for corner in 0..8_u32 {
            let pick = |d: u32, l: f64, h: f64| if corner >> d & 1 == 0 { l } else { h };
            let c = [
                pick(0, lo[0], hi[0]),
                pick(1, lo[1], hi[1]),
                pick(2, lo[2], hi[2]),
            ];
            let [_, _, z] = self.local(c);
            z_lo = z_lo.min(z);
            z_hi = z_hi.max(z);
            reach = reach.max(norm(combine(&[(1.0, c), (-1.0, self.origin)])));
        }
        if !(z_lo.is_finite() && z_hi.is_finite() && reach.is_finite()) {
            return Vec::new();
        }
        let gap = 1e-9 * (1.0 + reach);
        let a = self.col(2);
        [0.0, self.length]
            .into_iter()
            .filter(|&z| z_lo < z - gap && z_hi > z + gap)
            .filter_map(|z| {
                square_plane(
                    combine(&[(1.0, self.origin), (z, a)]),
                    self.col(0),
                    self.col(1),
                )
            })
            .collect()
    }

    /// The axis' unit direction.
    #[must_use]
    pub fn axis(&self) -> [f64; 3] {
        self.col(2)
    }

    /// The twist's length along the axis.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.length
    }

    /// Column `c` of the frame (0 `e1`, 1 `e2`, 2 `a`).
    fn col(&self, c: usize) -> [f64; 3] {
        self.basis.map(|row| row.get(c).copied().unwrap_or(0.0))
    }

    /// The frame's columns `e1`, `e2` and `a`.
    pub(super) fn frame(&self) -> [[f64; 3]; 3] {
        [0, 1, 2].map(|c| self.col(c))
    }

    /// The point the axis is measured from.
    pub(super) const fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// The angle and its rate along the axis over `z`, the law carried on past its ends.
    pub(super) fn angle_near(&self, z: Ivl) -> Option<[Ivl; 2]> {
        self.theta_jet(z).map(|[t, t1, ..]| [t, t1])
    }

    /// The local coordinates `(x, y, z)` of `p`.
    #[must_use]
    pub fn local(&self, p: [f64; 3]) -> [f64; 3] {
        let q = combine(&[(1.0, p), (-1.0, self.origin)]);
        [
            dot(q, self.col(0)),
            dot(q, self.col(1)),
            dot(q, self.col(2)),
        ]
    }

    /// The local coordinates of a box, enclosed.
    fn local_box(&self, b: Box3) -> Option<[Ivl; 3]> {
        if !b
            .iter()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo <= hi)
        {
            return None;
        }
        let [(x0, x1), (y0, y1), (z0, z1)] = b;
        let [ox, oy, oz] = self.origin;
        let q = [
            Ivl::new(x0, x1) - Ivl::from(ox),
            Ivl::new(y0, y1) - Ivl::from(oy),
            Ivl::new(z0, z1) - Ivl::from(oz),
        ];
        Some([0, 1, 2].map(|c| {
            let [b0, b1, b2] = self.col(c);
            q[0] * Ivl::from(b0) + q[1] * Ivl::from(b1) + q[2] * Ivl::from(b2)
        }))
    }

    /// The angle at axial coordinate `z` (not a number where the law is not defined).
    fn angle_at(&self, z: f64) -> f64 {
        let within = |z: f64| {
            self.profile
                .value(z / self.length)
                .map_or(f64::NAN, |f| self.angle * f)
        };
        match self.piece {
            Piece::Before => self.start_angle,
            Piece::Within => within(z),
            Piece::After => self.end_angle,
            Piece::Whole => {
                if z <= 0.0 {
                    self.start_angle
                } else if z >= self.length {
                    self.end_angle
                } else {
                    within(z)
                }
            }
        }
    }

    /// The angle `θ = A f(z / L)` and its first three derivatives along the axis over `z`,
    /// enclosed (the law unclamped); `None` where the law is not defined.
    fn theta_jet(&self, z: Ivl) -> Option<[Ivl; 4]> {
        let l = Ivl::from(self.length);
        let j = self.profile.jet(z / l)?;
        let a = Ivl::from(self.angle);
        Some([
            a * j.v,
            a * j.d1 / l,
            a * j.d2 / (l * l),
            a * j.d3 / (l * l * l),
        ])
    }

    /// The single piece this map is over axial coordinates `z`: its own, or for the whole twist
    /// the one whose closed slab holds `z`; `None` where `z` crosses a plane the rate jumps at.
    fn piece_over(&self, z: Ivl) -> Option<Piece> {
        match self.piece {
            Piece::Whole if z.hi <= 0.0 => Some(Piece::Before),
            Piece::Whole if z.lo >= self.length => Some(Piece::After),
            Piece::Whole if z.lo >= 0.0 && z.hi <= self.length => Some(Piece::Within),
            Piece::Whole => None,
            p => Some(p),
        }
    }

    /// The angle and the rate (`dθ/dz`) over axial coordinates `z`, enclosed: for a box that
    /// crosses a plane the rate jumps at, the hull of the rates on both sides, which still
    /// encloses every difference quotient (the map is continuous and smooth piece by piece).
    /// `None` where the law is not defined.
    fn angle_rate(&self, z: Ivl) -> Option<(Ivl, Ivl)> {
        let zero = Ivl::from(0.0);
        match self.piece_over(z) {
            Some(Piece::Before) => Some((Ivl::from(self.start_angle), zero)),
            Some(Piece::After) => Some((Ivl::from(self.end_angle), zero)),
            Some(Piece::Within) => self.theta_jet(z).map(|[t, t1, ..]| (t, t1)),
            Some(Piece::Whole) | None => {
                let clamped = Ivl::new(z.lo.clamp(0.0, self.length), z.hi.clamp(0.0, self.length));
                let [t, t1, ..] = self.theta_jet(clamped)?;
                Some((t, t1.hull(zero)))
            }
        }
    }

    /// World vector of local components `v` (enclosed).
    fn world(&self, v: [Ivl; 3]) -> [Ivl; 3] {
        self.basis
            .map(|[b0, b1, b2]| v[0] * Ivl::from(b0) + v[1] * Ivl::from(b1) + v[2] * Ivl::from(b2))
    }

    /// Entry `(i, p)` of the frame, as an interval.
    fn b(&self, i: usize, p: usize) -> Ivl {
        Ivl::from(
            self.basis
                .get(i)
                .and_then(|row| row.get(p))
                .copied()
                .unwrap_or(0.0),
        )
    }

    /// `B M Bᵀ`: a local matrix in world coordinates.
    fn in_world(&self, m: &[[Ivl; 3]; 3]) -> [[Ivl; 3]; 3] {
        [0, 1, 2].map(|i| {
            [0, 1, 2].map(|j| {
                let mut acc = Ivl::from(0.0);
                for (p, row) in m.iter().enumerate() {
                    for (q, &v) in row.iter().enumerate() {
                        acc = acc + self.b(i, p) * v * self.b(j, q);
                    }
                }
                acc
            })
        })
    }

    /// `(sin θ, cos θ, [θ′, θ″, θ‴])` over the local box `x` of a single piece (`None` where
    /// it crosses a plane the rate jumps at, or the law is not defined).
    fn smooth_parts(&self, x: &[Ivl; 3]) -> Option<(Ivl, Ivl, [Ivl; 3])> {
        let zero = Ivl::from(0.0);
        let (theta, rates) = match self.piece_over(x[2])? {
            Piece::Before => (Ivl::from(self.start_angle), [zero; 3]),
            Piece::After => (Ivl::from(self.end_angle), [zero; 3]),
            Piece::Within | Piece::Whole => {
                let [t, t1, t2, t3] = self.theta_jet(x[2])?;
                (t, [t1, t2, t3])
            }
        };
        let (s, c) = sin_cos_certified(theta);
        Some((s, c, rates))
    }

    /// The world vector `v` turned about the axis by `theta`.
    fn turn_vector(&self, theta: f64, v: [f64; 3]) -> [f64; 3] {
        let (e1, e2, a) = (self.col(0), self.col(1), self.col(2));
        let (x, y, z) = (dot(v, e1), dot(v, e2), dot(v, a));
        let (s, c) = (det::sin(theta), det::cos(theta));
        combine(&[(x * c - y * s, e1), (x * s + y * c, e2), (z, a)])
    }

    /// The rigid turn about the axis by `theta`.
    fn turned(&self, theta: f64) -> Affine {
        motion(self.origin, self.origin, |v| self.turn_vector(theta, v))
    }

    /// The twisted point of world point `p`.
    fn twisted(&self, p: [f64; 3]) -> [f64; 3] {
        let [x, y, z] = self.local(p);
        let theta = self.angle_at(z);
        let (s, c) = (det::sin(theta), det::cos(theta));
        combine(&[
            (1.0, self.origin),
            (x * c - y * s, self.col(0)),
            (x * s + y * c, self.col(1)),
            (z, self.col(2)),
        ])
    }
}

impl SpaceMap for TwistMap {
    fn creases(&self, over: Box3) -> Vec<Plane> {
        self.cut_planes(over.map(|(lo, _)| lo), over.map(|(_, hi)| hi))
    }

    fn one_side(&self, points: &[Point3]) -> Option<Box<dyn SpaceMap>> {
        let z = middle(points, |p| self.local([p.x, p.y, p.z])[2])?;
        let piece = self.piece_over(Ivl::from(z))?;
        Some(Box::new(Self {
            piece,
            ..self.clone()
        }))
    }

    fn map_point(&self, p: Point3) -> Result<Point3> {
        let out = self.twisted([p.x, p.y, p.z]);
        if !out.iter().all(|c| c.is_finite()) {
            return Err(MapFault::new(OP, "a point twists to a non-finite one"));
        }
        Ok(Point3::new(out[0], out[1], out[2]))
    }

    fn enclose_box(&self, p_box: Box3) -> Option<Box3> {
        let x = self.local_box(p_box)?;
        let (theta, _) = self.angle_rate(x[2])?;
        let (s, c) = sin_cos_certified(theta);
        let v = self.world([c * x[0] - s * x[1], s * x[0] + c * x[1], x[2]]);
        let [o0, o1, o2] = self.origin;
        let out = [
            pair(Ivl::from(o0) + v[0]),
            pair(Ivl::from(o1) + v[1]),
            pair(Ivl::from(o2) + v[2]),
        ];
        all_finite(&out).then_some(out)
    }

    fn enclose_jet(&self, p_box: Box3) -> Option<JetEnclosure> {
        let x = self.local_box(p_box)?;
        let (theta, k) = self.angle_rate(x[2])?;
        let (s, c) = sin_cos_certified(theta);
        let (z, one) = (Ivl::from(0.0), Ivl::from(1.0));
        // Rows: the image's `e1`, `e2`, `a` components; columns: `x`, `y`, `z`.
        let local = [
            [c, z - s, z - k * (s * x[0] + c * x[1])],
            [s, c, k * (c * x[0] - s * x[1])],
            [z, z, one],
        ];
        let j = self.in_world(&local).map(|row| row.map(pair));
        if !all_finite(j.iter().flatten()) {
            return None;
        }
        // The Jacobian is enclosed over the whole box, so the mean value theorem needs no slack.
        Some((j, [(0.0, 0.0); 3]))
    }

    fn enclose_second_jet(&self, p_box: Box3) -> Option<SecondJetEnclosure> {
        let (j, _) = self.enclose_jet(p_box)?;
        let x = self.local_box(p_box)?;
        let (s, c, [k1, k2, _]) = self.smooth_parts(&x)?;
        let z = Ivl::from(0.0);
        let k1sq = k1 * k1;
        let (sx_cy, cx_sy) = (s * x[0] + c * x[1], c * x[0] - s * x[1]);
        // Local second derivatives of the image's `e1` and `e2` components (the `a` component's
        // are zero), with `θ′ = k1`, `θ″ = k2`; only their `xz`, `yz` and `zz` entries are not
        // zero: `x'_xz = -k1 s`, `x'_yz = -k1 c`, `x'_zz = -k2 (sx + cy) - k1² (cx - sy)`,
        // `y'_xz = k1 c`, `y'_yz = -k1 s`, `y'_zz = k2 (cx - sy) - k1² (sx + cy)`.
        let local = [
            (z - k1 * s, z - k1 * c, z - k2 * sx_cy - k1sq * cx_sy),
            (k1 * c, z - k1 * s, k2 * cx_sy - k1sq * sx_cy),
        ];
        // World `H_ijl = Σ_p b_ip (xz_p (b_j0 b_l2 + b_j2 b_l0) + yz_p (b_j1 b_l2 + b_j2 b_l1)
        //   + zz_p b_j2 b_l2)`.
        let mut h: Hessian3 = [[[(0.0, 0.0); 3]; 3]; 3];
        for (i, hi) in h.iter_mut().enumerate() {
            for (jj, hij) in hi.iter_mut().enumerate() {
                for (ll, out) in hij.iter_mut().enumerate() {
                    let xz = self.b(jj, 0) * self.b(ll, 2) + self.b(jj, 2) * self.b(ll, 0);
                    let yz = self.b(jj, 1) * self.b(ll, 2) + self.b(jj, 2) * self.b(ll, 1);
                    let zz = self.b(jj, 2) * self.b(ll, 2);
                    let mut acc = Ivl::from(0.0);
                    for (p, &(hxz, hyz, hzz)) in local.iter().enumerate() {
                        acc = acc + self.b(i, p) * (hxz * xz + hyz * yz + hzz * zz);
                    }
                    *out = pair(acc);
                }
            }
        }
        if !all_finite(h.iter().flatten().flatten()) {
            return None;
        }
        Some((j, h))
    }

    fn similarity_over(&self, over: Box3) -> Option<Affine> {
        let [_, _, z] = self.local_box(over)?;
        let theta = match self.piece {
            Piece::Before => self.start_angle,
            Piece::After => self.end_angle,
            Piece::Whole if z.hi <= SLACK => self.start_angle,
            Piece::Whole if z.lo >= self.length - SLACK => self.end_angle,
            Piece::Within | Piece::Whole => return None,
        };
        Some(self.turned(theta))
    }

    /// A plane square to the axis turns by the angle there.
    fn affine_on(&self, plane: &Plane) -> Option<Affine> {
        let z = square_at(plane, self.origin, self.col(2))?;
        let theta = self.angle_at(z);
        theta.is_finite().then(|| self.turned(theta))
    }

    /// Between the start and the end of an even twist, the kernel's twist: the same turn about
    /// the same axis, `A (z / L + c)` at `z` along it, so one turn per `2 pi L / A`, and none
    /// at `z = -c L`. The law is `u`, or `u + c` for a steady twist, which turns by nothing at
    /// its zero rather than at its start. A face there with no exact image is then fitted to
    /// its image under that map by the kernel's certified fit ([`scx_surface::InVolume`]).
    /// `None` for any other law, where the turn is rigid, or for a box that runs past either
    /// end.
    fn volume_over(&self, over: Box3) -> Option<VolumeMap> {
        let shift = match &*self.profile {
            Law::Var => 0.0,
            Law::Add(a, b) => match (&**a, &**b) {
                (Law::Var, Law::Const(c)) | (Law::Const(c), Law::Var) => *c,
                _ => return None,
            },
            _ => return None,
        };
        if !shift.is_finite() {
            return None;
        }
        let [_, _, z] = self.local_box(over)?;
        let within = match self.piece {
            Piece::Within => true,
            Piece::Whole => z.lo >= -SLACK && z.hi <= self.length + SLACK,
            Piece::Before | Piece::After => false,
        };
        if !within {
            return None;
        }
        let pitch = 2.0 * core::f64::consts::PI * self.length / self.angle;
        // Where the twist turns by nothing, on its axis.
        let zero = combine(&[(1.0, self.origin), (-shift * self.length, self.col(2))]);
        let frame = Frame::new(
            Vec3::from_array(zero).to_point(),
            Vec3::from_array(self.col(2)),
            Vec3::from_array(self.col(0)),
        )?;
        let twist = scx_surface::Twist::new(frame, Length::from_mm(pitch)).ok()?;
        Some(VolumeMap::Twist(twist))
    }

    /// A cylinder about the twist's own axis is its own image: each slice turns about the axis,
    /// so every point of the cylinder stays on it, only at another angle. Its faces' edges move
    /// round it and are fitted; the face keeps the cylinder and its pcurves are derived again.
    fn exact_surface(
        &self,
        surface: &Surface,
        _near: Point3,
        _over: Box3,
    ) -> Option<(Surface, Uv)> {
        let Surface::Cylinder(cylinder) = surface else {
            return None;
        };
        let frame = cylinder.frame();
        let (o, z) = (frame.origin(), frame.z());
        let (o, z) = ([o.x, o.y, o.z], [z.x, z.y, z.z]);
        let a = self.col(2);
        let [x, y, _] = self.local(o);
        let reach = 1.0 + norm(combine(&[(1.0, o), (-1.0, self.origin)]));
        let along = norm(cross(z, a)) <= PARALLEL_TO_ROUNDING;
        let on_axis = det::hypot(x, y) <= 1e-9 * reach;
        (along && on_axis).then(|| (surface.clone(), Uv::Moved))
    }
}
