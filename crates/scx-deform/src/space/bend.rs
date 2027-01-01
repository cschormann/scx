// Written for solidcorex. Apache-2.0.
//! The bend of a body round an axis ([`BendMap`]): lengths on a neutral plane are kept, material
//! on the far side of it from the axis stretches and material on the near side shrinks.
//!
//! The frame: a point `o` on the neutral plane, the plane's unit normal `n` (pointing towards the
//! bend axis), the axis direction `a` (in the plane) and `t = n x a` (along the part). A point
//! `p` with local coordinates `s = t.(p - o)`, `d = n.(p - o)`, `w = a.(p - o)` goes to
//!
//! ```text
//! p' = o + (rho sin phi) t + (R - rho cos phi) n + w a,   phi = s / R,   rho = R - d
//! ```
//!
//! so the line through `o` along `a` stays put (with its neighbourhood unturned), the neutral
//! plane (`d = 0`) wraps onto the cylinder of radius `R` about the axis `o + R n + w a`, and
//! the plane at depth `d` onto the cylinder of radius `R - d`. The map is smooth, and
//! orientation-preserving where `rho > 0` (its Jacobian determinant is `rho / R`).
//!
//! A bend may be limited ([`BendMap::limited`]) to the slab of `s` between a start and an end
//! (`start <= 0 <= end`, either open). Past the end the part runs on straight, tangent to the
//! bend: it moves rigidly as the slice at the end does,
//!
//! ```text
//! p' = o + (rho sin phi + u cos phi) t + (R - rho cos phi + u sin phi) n + w a,
//!      phi = end / R,   u = s - end
//! ```
//!
//! and before the start likewise. The map is continuous, and on the neutral plane so is its
//! slope along the part: the straight runs leave the bend tangent to it. Off the neutral plane
//! that slope keeps its direction across a limit but not its length (the bend stretches the
//! part by `rho / R` there, the straight run not at all), so a face crossing a limit slantwise
//! to the part meets its own image at a slight crease, and the curvature jumps at the two
//! planes on every face. A face that crosses one has an image no smooth fit follows; the caller
//! splits the body's faces at the planes first ([`BendMap::cut_planes`]).
//! Each face then lies in one of three pieces, before, within or after the bend, and is mapped
//! by that piece's own smooth map, as a twist's faces are.

use crate::space::{Box3, Hessian3, JetEnclosure, SecondJetEnclosure};
use crate::space::{MapFault, SpaceMap};
use scx_num::fmath;
use scx_num::frame::Frame;
use scx_num::interval::Ivl;
use scx_num::math::Affine;
use scx_num::units::Length;
use scx_num::vector3d::{Point3, Vec3};
use scx_surface::{Bend, Plane, Surface, Uv, VolumeMap};

use crate::space::sin_cos_over as sin_cos_certified;
use crate::space::{Result, SLACK, middle, motion, plain_image, square_at, square_plane};

const OP: &str = "deform::bend";

/// Largest radius or coordinate the bend takes (mm).
const MAX_EXTENT: f64 = 1e7;

/// A [`Bend`] that may start and end at planes square to the part (module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BendMap {
    /// The bend without its limits: `a` is its frame's z, `n` runs against its x and `t` is its y.
    bend: Bend,
    /// Where the bend starts along the part (`s`, at most 0); `None`: it bends all the way.
    start: Option<f64>,
    /// Where the bend ends along the part (`s`, at least 0); `None`: it bends all the way.
    end: Option<f64>,
    piece: Piece,
}

/// Which part of a limited bend a map is ([`BendMap`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece {
    /// The whole bend: straight before the start, bending between start and end, straight
    /// after the end.
    Whole,
    /// Before the start: moved rigidly as the slice at the start.
    Before,
    /// The bend unlimited (it is the bend between start and end).
    Within,
    /// After the end: moved rigidly as the slice at the end.
    After,
}

/// Where a limited bend starts or ends ([`BendMap::limited`]): a plane square to the
/// direction the part runs round the bend (`t`), given by a plane, a line in such a plane, or a
/// point it goes through.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Limit {
    /// The plane through `origin` square to `normal`, which must run along `t`.
    Plane {
        /// A point on the plane.
        origin: [f64; 3],
        /// The plane's normal.
        normal: [f64; 3],
    },
    /// The line through `origin` along `dir`, which must lie square to `t`: the limit is the
    /// plane square to `t` that holds it.
    Line {
        /// A point on the line.
        origin: [f64; 3],
        /// The line's direction.
        dir: [f64; 3],
    },
    /// The plane square to `t` through `at`.
    Point {
        /// The point.
        at: [f64; 3],
    },
}

fn finite3(v: [f64; 3]) -> bool {
    v.iter().all(|c| c.is_finite() && c.abs() < MAX_EXTENT)
}

fn unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (l.is_finite() && l > 1e-12).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn pair(i: Ivl) -> (f64, f64) {
    (i.lo, i.hi)
}

/// The surface whose lengths a bend keeps, as [`BendMap::round_axis`] takes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Neutral {
    /// The plane through `origin` square to `normal` (either sense). It must be parallel to the
    /// bend axis.
    Plane {
        /// A point on the plane.
        origin: [f64; 3],
        /// The plane's normal.
        normal: [f64; 3],
    },
    /// The plane through the line through `origin` along `dir` that is parallel to the bend
    /// axis: a line drawn across the axis, seen end on in a sketch square to it. The line must
    /// not run along the axis.
    Line {
        /// A point on the line.
        origin: [f64; 3],
        /// The line's direction.
        dir: [f64; 3],
    },
}

/// How far from parallel (the sine of the angle) [`BendMap::round_axis`] lets a neutral plane
/// and the bend axis be: rounding only, so a plane parallel by construction passes and one tilted
/// by any angle a design could mean is refused.
pub const PARALLEL_TO_ROUNDING: f64 = 1e-12;

/// The nearest the bend axis may come to the neutral plane (mm) in [`BendMap::round_axis`].
const LEAST_RADIUS: f64 = 1e-9;

impl From<Bend> for BendMap {
    /// `bend` with no limits.
    fn from(bend: Bend) -> Self {
        Self {
            bend,
            start: None,
            end: None,
            piece: Piece::Whole,
        }
    }
}

impl BendMap {
    /// The bend round the axis line through `axis_origin` along `axis_dir` that keeps lengths on
    /// `neutral`. The neutral radius is the axis's distance from the neutral plane, the bend goes
    /// towards the axis, and the line of the plane nearest the axis (the foot of the
    /// perpendicular from the axis) stays put.
    ///
    /// # Errors
    ///
    /// [`MapFault`] for a non-finite input, an axis or line with no direction, a
    /// neutral plane not parallel to the axis ([`PARALLEL_TO_ROUNDING`]), a neutral line along
    /// the axis, or an axis in the neutral plane.
    pub fn round_axis(axis_origin: [f64; 3], axis_dir: [f64; 3], neutral: Neutral) -> Result<Self> {
        let (p, q) = match neutral {
            Neutral::Plane { origin, normal } => (origin, normal),
            Neutral::Line { origin, dir } => (origin, dir),
        };
        if !finite3(axis_origin) || !finite3(axis_dir) || !finite3(p) || !finite3(q) {
            return Err(MapFault::new(
                OP,
                "the bend's axis or neutral plane is not finite",
            ));
        }
        let a =
            unit(axis_dir).ok_or_else(|| MapFault::new(OP, "the bend axis has no direction"))?;
        let n = match neutral {
            Neutral::Plane { normal, .. } => {
                let n = unit(normal)
                    .ok_or_else(|| MapFault::new(OP, "the neutral plane has no normal"))?;
                if dot(n, a).abs() > PARALLEL_TO_ROUNDING {
                    return Err(MapFault::new(
                        OP,
                        "the neutral plane is not parallel to the bend axis",
                    ));
                }
                n
            }
            Neutral::Line { dir, .. } => {
                let l =
                    unit(dir).ok_or_else(|| MapFault::new(OP, "the neutral line has no length"))?;
                let across = cross(l, a);
                if dot(across, across) <= PARALLEL_TO_ROUNDING * PARALLEL_TO_ROUNDING {
                    return Err(MapFault::new(
                        OP,
                        "the neutral line runs along the bend axis: it gives no plane",
                    ));
                }
                unit(across).ok_or_else(|| {
                    MapFault::new(
                        OP,
                        "the neutral line runs along the bend axis: it gives no plane",
                    )
                })?
            }
        };
        let d = dot(
            n,
            [
                axis_origin[0] - p[0],
                axis_origin[1] - p[1],
                axis_origin[2] - p[2],
            ],
        );
        if d.is_nan() || d.abs() <= LEAST_RADIUS {
            return Err(MapFault::new(
                OP,
                "the bend axis lies in the neutral plane: the plane must be away from the axis",
            ));
        }
        let towards = if d > 0.0 { n } else { [-n[0], -n[1], -n[2]] };
        let foot = [
            axis_origin[0] - d * n[0],
            axis_origin[1] - d * n[1],
            axis_origin[2] - d * n[2],
        ];
        Self::new(foot, towards, a, d.abs())
    }

    /// A point of the line that stays put, on the neutral plane.
    #[must_use]
    pub fn origin(&self) -> [f64; 3] {
        let (f, r) = (self.bend.frame(), self.radius());
        let p = f.origin() + f.x().as_vec() * r;
        [p.x, p.y, p.z]
    }

    /// The neutral plane's unit normal, pointing towards the bend axis.
    #[must_use]
    pub fn normal(&self) -> [f64; 3] {
        self.col(1)
    }

    /// The bend axis's unit direction.
    #[must_use]
    pub fn axis(&self) -> [f64; 3] {
        self.col(2)
    }
}

impl BendMap {
    /// The bend whose neutral plane goes through `origin` with unit normal along `normal` (the
    /// side the axis is on), whose axis runs along `axis` (projected into the plane), at neutral
    /// radius `radius`. The line through `origin` along the axis stays put.
    ///
    /// # Errors
    ///
    /// [`MapFault`] for a non-finite or out-of-range input, a zero normal, an
    /// axis along the normal, or a radius not above zero.
    pub fn new(origin: [f64; 3], normal: [f64; 3], axis: [f64; 3], radius: f64) -> Result<Self> {
        if !finite3(origin) || !finite3(normal) || !finite3(axis) {
            return Err(MapFault::new(OP, "the bend's plane or axis is not finite"));
        }
        if !(radius.is_finite() && radius > 0.0 && radius < MAX_EXTENT) {
            return Err(MapFault::new(OP, "the bend radius must be above zero"));
        }
        let n = unit(normal).ok_or_else(|| MapFault::new(OP, "the neutral plane has no normal"))?;
        let along = dot(axis, n);
        let a = unit([
            axis[0] - along * n[0],
            axis[1] - along * n[1],
            axis[2] - along * n[2],
        ])
        .ok_or_else(|| {
            MapFault::new(
                OP,
                "the bend axis is square to the neutral plane: it must lie along the plane",
            )
        })?;
        let v = |[x, y, z]: [f64; 3]| Vec3::new(x, y, z);
        let axis = combine(&[(1.0, origin), (radius, n)]);
        // z the axis, x from it to the neutral plane, so y is the way along the part.
        Frame::new(v(axis).to_point(), v(a), -v(n))
            .and_then(|f| Bend::new(f, Length::from_mm(radius)).ok())
            .map(Self::from)
            .ok_or(MapFault::new(OP, "the bend's plane and axis give no frame"))
    }

    /// This bend limited to the slab between `limits` (none, one or two; [`Limit`]), each
    /// found at its place `s` along the part:
    ///
    /// - none: the bend unchanged;
    /// - one: it bends from the limit towards the line that stays put and on past it, and the
    ///   part beyond the limit, further from that line, runs on straight;
    /// - two: it bends between them, which must hold the line that stays put (or have it at
    ///   one end), so the bend always sits on the axis it was given.
    ///
    /// # Errors
    ///
    /// [`MapFault`] for more than two limits, a non-finite one, a plane not
    /// square to the part's direction or a line not in such a plane (to rounding,
    /// [`PARALLEL_TO_ROUNDING`]), a single limit on the line that stays put, two at one place,
    /// or two both on one side of the line that stays put.
    pub fn limited(self, limits: &[Limit]) -> Result<Self> {
        if limits.len() > 2 {
            return Err(MapFault::new(
                OP,
                "a bend takes at most two limits, one at each end",
            ));
        }
        let t = self.col(0);
        let mut places = Vec::with_capacity(limits.len());
        for limit in limits {
            let at = match *limit {
                Limit::Plane { origin, normal } => {
                    if !finite3(origin) || !finite3(normal) {
                        return Err(MapFault::new(OP, "a limit is not finite"));
                    }
                    let n = unit(normal)
                        .ok_or_else(|| MapFault::new(OP, "a limit plane has no normal"))?;
                    let across = cross(n, t);
                    if dot(across, across) > PARALLEL_TO_ROUNDING * PARALLEL_TO_ROUNDING {
                        return Err(MapFault::new(
                            OP,
                            "a limit plane must be square to the way the part runs round the \
                             bend: a slanted or curved limit is not taken",
                        ));
                    }
                    origin
                }
                Limit::Line { origin, dir } => {
                    if !finite3(origin) || !finite3(dir) {
                        return Err(MapFault::new(OP, "a limit is not finite"));
                    }
                    let l =
                        unit(dir).ok_or_else(|| MapFault::new(OP, "a limit line has no length"))?;
                    if dot(l, t).abs() > PARALLEL_TO_ROUNDING {
                        return Err(MapFault::new(
                            OP,
                            "a limit line must lie square to the way the part runs round the \
                             bend",
                        ));
                    }
                    origin
                }
                Limit::Point { at } => {
                    if !finite3(at) {
                        return Err(MapFault::new(OP, "a limit is not finite"));
                    }
                    at
                }
            };
            places.push(self.local(at)[0]);
        }
        let reach = places.iter().fold(self.radius(), |m, s| m.max(s.abs()));
        let floor = 1e-9 * (1.0 + reach);
        let (start, end) = match places[..] {
            [] => return Ok(self),
            [s] if s.abs() <= floor => {
                return Err(MapFault::new(
                    OP,
                    "a single limit through the bend axis doesn't say which side bends: add a \
                     second limit on the side that should bend (its end face will do)",
                ));
            }
            [s] if s < 0.0 => (Some(s), None),
            [s] => (None, Some(s)),
            [a, b] => {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                if hi - lo <= floor {
                    return Err(MapFault::new(
                        OP,
                        "the two limits are at the same place along the part: nothing is left to \
                         bend between them",
                    ));
                }
                if hi < -floor || lo > floor {
                    return Err(MapFault::new(
                        OP,
                        "both limits are on the same side of the bend axis: the axis must lie \
                         between them. Move a limit or the axis, or remove one limit",
                    ));
                }
                (Some(lo.min(0.0)), Some(hi.max(0.0)))
            }
            _ => return Err(MapFault::new(OP, "too many limits")),
        };
        Ok(Self { start, end, ..self })
    }

    /// Where a limited bend starts and ends along the part (`s`; `None` where it is open).
    #[must_use]
    pub fn span(&self) -> (Option<f64>, Option<f64>) {
        (self.start, self.end)
    }

    /// The planes square to the part's direction where a limited bend starts and ends that cut
    /// a body inside the box `lo`..`hi`: those the box reaches past on both sides by more than
    /// rounding.
    #[must_use]
    pub fn cut_planes(&self, lo: [f64; 3], hi: [f64; 3]) -> Vec<Plane> {
        let (mut s_lo, mut s_hi, mut reach) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64);
        for corner in 0..8_u32 {
            let pick = |d: u32, l: f64, h: f64| if corner >> d & 1 == 0 { l } else { h };
            let c = [
                pick(0, lo[0], hi[0]),
                pick(1, lo[1], hi[1]),
                pick(2, lo[2], hi[2]),
            ];
            let s = self.local(c)[0];
            s_lo = s_lo.min(s);
            s_hi = s_hi.max(s);
            reach = reach.max(norm(combine(&[(1.0, c), (-1.0, self.origin())])));
        }
        if !(s_lo.is_finite() && s_hi.is_finite() && reach.is_finite()) {
            return Vec::new();
        }
        let gap = 1e-9 * (1.0 + reach);
        let t = self.col(0);
        [self.start, self.end]
            .into_iter()
            .flatten()
            .filter(|&s| s_lo < s - gap && s_hi > s + gap)
            .filter_map(|s| {
                square_plane(
                    combine(&[(1.0, self.origin()), (s, t)]),
                    self.col(1),
                    self.col(2),
                )
            })
            .collect()
    }

    /// The slab `s` from `lo` to `hi` that the bend bends (open ends infinite).
    fn slab(&self) -> (f64, f64) {
        (
            self.start.unwrap_or(f64::NEG_INFINITY),
            self.end.unwrap_or(f64::INFINITY),
        )
    }

    /// The piece that maps the slice at `s`: its own, or for the whole bend the one whose slab
    /// holds `s`.
    fn piece_at(&self, s: f64) -> Piece {
        let (lo, hi) = self.slab();
        match self.piece {
            Piece::Whole if s < lo => Piece::Before,
            Piece::Whole if s > hi => Piece::After,
            Piece::Whole => Piece::Within,
            p => p,
        }
    }

    /// Where the rigid piece `piece` leaves the bend: the start before it, the end after it;
    /// `None` for the bend itself, or an open side.
    fn rigid_at(&self, piece: Piece) -> Option<f64> {
        match piece {
            Piece::Before => self.start,
            Piece::After => self.end,
            Piece::Within | Piece::Whole => None,
        }
    }

    /// The bent point of local coordinates `l`, by the piece that maps its slice.
    fn mapped(&self, l: [f64; 3]) -> [f64; 3] {
        let [s, d, w] = l;
        match self.rigid_at(self.piece_at(s)) {
            Some(at) => {
                let along = self.turn_vector(at / self.radius(), self.col(0));
                combine(&[(1.0, self.bend_local([at, d, w])), (s - at, along)])
            }
            None => self.bend_local(l),
        }
    }

    /// The parts of the local `s` interval in each piece's slab, with the piece: one for a
    /// piece of its own, up to three for the whole bend.
    fn slabs(&self, s: Ivl) -> Vec<(Piece, Ivl)> {
        if self.piece != Piece::Whole {
            return vec![(self.piece, s)];
        }
        let (lo, hi) = self.slab();
        let mut out = Vec::with_capacity(3);
        if s.lo < lo {
            out.push((Piece::Before, Ivl::new(s.lo, s.hi.min(lo))));
        }
        if s.hi >= lo && s.lo <= hi {
            out.push((Piece::Within, Ivl::new(s.lo.max(lo), s.hi.min(hi))));
        }
        if s.hi > hi {
            out.push((Piece::After, Ivl::new(s.lo.max(hi), s.hi)));
        }
        out
    }

    /// The image of the local box `x` of one piece's slab, as local components about the
    /// origin, enclosed.
    fn piece_image(&self, piece: Piece, x: &[Ivl; 3]) -> [Ivl; 3] {
        let r = Ivl::from(self.radius());
        if let Some(at) = self.rigid_at(piece) {
            let (sn, cs) = sin_cos_certified(Ivl::from(at) / r);
            let u = x[0] - Ivl::from(at);
            return [
                r * sn + u * cs - x[1] * sn,
                r - r * cs + u * sn + x[1] * cs,
                x[2],
            ];
        }
        let (sn, cs, rho) = self.parts(x);
        [rho * sn, r - rho * cs, x[2]]
    }

    /// The local Jacobian of one piece over the local box `x` of its slab.
    fn piece_jacobian(&self, piece: Piece, x: &[Ivl; 3]) -> [[Ivl; 3]; 3] {
        if let Some(at) = self.rigid_at(piece) {
            let (sn, cs) = sin_cos_certified(Ivl::from(at) / Ivl::from(self.radius()));
            let (z, one) = (Ivl::from(0.0), Ivl::from(1.0));
            return [[cs, z - sn, z], [sn, cs, z], [z, z, one]];
        }
        let (sn, cs, rho) = self.parts(x);
        self.local_jacobian(sn, cs, rho)
    }

    /// The one piece the local box `x` lies in, `None` where it crosses a plane the bend
    /// starts or ends at.
    fn single_piece(&self, x: &[Ivl; 3]) -> Option<Piece> {
        match self.slabs(x[0])[..] {
            [(piece, _)] => Some(piece),
            _ => None,
        }
    }

    /// The neutral radius.
    #[must_use]
    pub fn radius(&self) -> f64 {
        self.bend.neutral().mm()
    }

    /// Column `c` of the frame (0 `t`, 1 `n`, 2 `a`).
    fn col(&self, c: usize) -> [f64; 3] {
        let f = self.bend.frame();
        let v = match c {
            0 => f.y().as_vec(),
            1 => -f.x().as_vec(),
            _ => f.z().as_vec(),
        };
        [v.x, v.y, v.z]
    }

    /// The frame by rows: `t`, `n` and `a` are its columns.
    fn basis(&self) -> [[f64; 3]; 3] {
        let (t, n, a) = (self.col(0), self.col(1), self.col(2));
        [0, 1, 2].map(|i| [t, n, a].map(|v| v.get(i).copied().unwrap_or(0.0)))
    }

    /// The local coordinates `(s, d, w)` of `p`.
    #[must_use]
    pub fn local(&self, p: [f64; 3]) -> [f64; 3] {
        let q = [
            p[0] - self.origin()[0],
            p[1] - self.origin()[1],
            p[2] - self.origin()[2],
        ];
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
        let [ox, oy, oz] = self.origin();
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

    /// `(sin phi, cos phi, rho)` over local coordinates `x`.
    fn parts(&self, x: &[Ivl; 3]) -> (Ivl, Ivl, Ivl) {
        let r = Ivl::from(self.radius());
        let (s, c) = sin_cos_certified(x[0] / r);
        (s, c, r - x[1])
    }

    /// World vector of local components `v` (enclosed).
    fn world(&self, v: [Ivl; 3]) -> [Ivl; 3] {
        self.basis()
            .map(|[b0, b1, b2]| v[0] * Ivl::from(b0) + v[1] * Ivl::from(b1) + v[2] * Ivl::from(b2))
    }

    /// The local Jacobian (rows: the image's `t`, `n`, `a` components; columns: `s`, `d`, `w`).
    fn local_jacobian(&self, s: Ivl, c: Ivl, rho: Ivl) -> [[Ivl; 3]; 3] {
        let r = Ivl::from(self.radius());
        let (z, one) = (Ivl::from(0.0), Ivl::from(1.0));
        [[rho * c / r, z - s, z], [rho * s / r, c, z], [z, z, one]]
    }

    /// `B M Bᵀ`: a local matrix in world coordinates.
    fn in_world(&self, m: &[[Ivl; 3]; 3]) -> [[Ivl; 3]; 3] {
        let b = |i: usize, p: usize| {
            Ivl::from(
                self.basis()
                    .get(i)
                    .and_then(|row| row.get(p))
                    .copied()
                    .unwrap_or(0.0),
            )
        };
        [0, 1, 2].map(|i| {
            [0, 1, 2].map(|j| {
                let mut acc = Ivl::from(0.0);
                for (p, row) in m.iter().enumerate() {
                    for (q, &v) in row.iter().enumerate() {
                        acc = acc + b(i, p) * v * b(j, q);
                    }
                }
                acc
            })
        })
    }
}

impl SpaceMap for BendMap {
    fn creases(&self, over: Box3) -> Vec<Plane> {
        self.cut_planes(over.map(|(lo, _)| lo), over.map(|(_, hi)| hi))
    }

    fn closed_form(&self) -> Option<VolumeMap> {
        (!self.is_limited()).then_some(VolumeMap::Bend(self.bend))
    }

    fn check(&self, points: &[Point3]) -> Result<()> {
        check_turn(self, points.iter().map(|p| [p.x, p.y, p.z]))
    }

    fn one_side(&self, points: &[Point3]) -> Option<Box<dyn SpaceMap>> {
        if self.start.is_none() && self.end.is_none() {
            return None;
        }
        let s = middle(points, |p| self.local([p.x, p.y, p.z])[0])?;
        let piece = self.piece_at(s);
        Some(Box::new(Self { piece, ..*self }))
    }

    fn map_point(&self, p: Point3) -> Result<Point3> {
        let l = self.local([p.x, p.y, p.z]);
        // Only the bending slab must stay this side of the axis: the rest moves rigidly.
        if self.rigid_at(self.piece_at(l[0])).is_none() {
            let rho = self.radius() - l[1];
            if rho.is_nan() || rho <= 0.0 {
                return Err(MapFault::new(
                    OP,
                    "the bend is tighter than the part: some of it lies on or past the bend axis; \
                     use a larger radius, or a neutral plane nearer that side of the part",
                ));
            }
        }
        let out = self.mapped(l);
        if !out.iter().all(|c| c.is_finite()) {
            return Err(MapFault::new(OP, "a point bends to a non-finite one"));
        }
        Ok(Point3::new(out[0], out[1], out[2]))
    }

    /// Over a box that crosses a plane the bend starts or ends at, the hull of each piece's
    /// image of its part of the box.
    fn enclose_box(&self, p_box: Box3) -> Option<Box3> {
        let x = self.local_box(p_box)?;
        let mut hull: Option<[Ivl; 3]> = None;
        for (piece, s) in self.slabs(x[0]) {
            let v = self.piece_image(piece, &[s, x[1], x[2]]);
            hull = Some(match hull {
                Some([h0, h1, h2]) => [h0.hull(v[0]), h1.hull(v[1]), h2.hull(v[2])],
                None => v,
            });
        }
        let v = hull?;
        let v = self.world(v);
        let [o0, o1, o2] = self.origin();
        let [v0, v1, v2] = v;
        let out = [
            pair(Ivl::from(o0) + v0),
            pair(Ivl::from(o1) + v1),
            pair(Ivl::from(o2) + v2),
        ];
        out.iter()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
            .then_some(out)
    }

    /// Over a box that crosses a plane the bend starts or ends at, the hull of the pieces'
    /// Jacobians: the map is continuous and smooth piece by piece, so the hull still encloses
    /// every difference quotient.
    fn enclose_jet(&self, p_box: Box3) -> Option<JetEnclosure> {
        let x = self.local_box(p_box)?;
        let mut hull: Option<[[Ivl; 3]; 3]> = None;
        for (piece, s) in self.slabs(x[0]) {
            let m = self.piece_jacobian(piece, &[s, x[1], x[2]]);
            hull = Some(match hull {
                Some(h) => {
                    let mut out = h;
                    for (row, m_row) in out.iter_mut().zip(m) {
                        for (v, w) in row.iter_mut().zip(m_row) {
                            *v = v.hull(w);
                        }
                    }
                    out
                }
                None => m,
            });
        }
        let local = hull?;
        let j = self.in_world(&local).map(|row| row.map(pair));
        if !j
            .iter()
            .flatten()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
        {
            return None;
        }
        // The Jacobian is enclosed over the whole box, so the mean value theorem needs no slack.
        Some((j, [(0.0, 0.0); 3]))
    }

    fn enclose_second_jet(&self, p_box: Box3) -> Option<SecondJetEnclosure> {
        let (j, _) = self.enclose_jet(p_box)?;
        let x = self.local_box(p_box)?;
        // Across a plane the bend starts or ends at, the curvature jumps: no second jet. A
        // rigid piece has none but zero.
        match self.single_piece(&x) {
            None => return None,
            Some(piece) if self.rigid_at(piece).is_some() => {
                return Some((j, [[[(0.0, 0.0); 3]; 3]; 3]));
            }
            Some(_) => {}
        }
        let (s, c, rho) = self.parts(&x);
        let r = Ivl::from(self.radius());
        let r2 = r * r;
        let z = Ivl::from(0.0);
        // Local Hessians of the image's `t` and `n` components over (s, d, w); `a`'s is zero.
        // Only their `ss` and `sd` (= `ds`) entries are not zero:
        // `t_ss = -ρs/R²`, `t_sd = -c/R`, `n_ss = ρc/R²`, `n_sd = -s/R`.
        let local = [(z - rho * s / r2, z - c / r), (rho * c / r2, z - s / r)];
        let b = |i: usize, p: usize| {
            Ivl::from(
                self.basis()
                    .get(i)
                    .and_then(|row| row.get(p))
                    .copied()
                    .unwrap_or(0.0),
            )
        };
        // World Hessian `H_ijk = Σ_p b_ip (ss_p b_j0 b_k0 + sd_p (b_j0 b_k1 + b_j1 b_k0))`.
        let mut h: Hessian3 = [[[(0.0, 0.0); 3]; 3]; 3];
        for (i, hi) in h.iter_mut().enumerate() {
            for (jj, hij) in hi.iter_mut().enumerate() {
                for (kk, hijk) in hij.iter_mut().enumerate() {
                    let along = b(jj, 0) * b(kk, 0);
                    let across = b(jj, 0) * b(kk, 1) + b(jj, 1) * b(kk, 0);
                    let mut acc = Ivl::from(0.0);
                    for (p, &(ss, sd)) in local.iter().enumerate() {
                        acc = acc + b(i, p) * (ss * along + sd * across);
                    }
                    *hijk = pair(acc);
                }
            }
        }
        if !h
            .iter()
            .flatten()
            .flatten()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
        {
            return None;
        }
        Some((j, h))
    }

    fn similarity_over(&self, over: Box3) -> Option<Affine> {
        let [s, _, _] = self.local_box(over)?;
        let (lo, hi) = self.slab();
        let at = match self.piece {
            Piece::Whole if s.hi <= lo + SLACK => lo,
            Piece::Whole if s.lo >= hi - SLACK => hi,
            piece => self.rigid_at(piece)?,
        };
        Some(self.slice(at))
    }

    /// A plane square to the part's length turns with its slice.
    fn affine_on(&self, plane: &Plane) -> Option<Affine> {
        let s = square_at(plane, self.origin(), self.col(0))?;
        Some(self.slice(self.held(s)))
    }

    /// Between the limits: the image scx's own bend gives by rule.
    fn exact_surface(&self, surface: &Surface, near: Point3, over: Box3) -> Option<(Surface, Uv)> {
        let bend = self.volume_over(over)?;
        plain_image(&bend, surface, near)
    }

    fn volume_over(&self, over: Box3) -> Option<VolumeMap> {
        let [s, d, _] = self.local_box(over)?;
        let bent = s.lo >= self.start.unwrap_or(f64::NEG_INFINITY) - SLACK
            && s.hi <= self.end.unwrap_or(f64::INFINITY) + SLACK
            && d.hi < self.radius();
        bent.then_some(VolumeMap::Bend(self.bend))
    }
}

impl BendMap {
    /// The world vector `v` turned about the axis by `phi` (from `n` towards `-t`, as a slice
    /// turns: `t` goes to `sin phi n + cos phi t`).
    fn turn_vector(&self, phi: f64, v: [f64; 3]) -> [f64; 3] {
        let (t, n, a) = (self.col(0), self.col(1), self.col(2));
        let [vs, vd, vw] = self.local_vector(v);
        let (sn, cs) = (fmath::sin(phi), fmath::cos(phi));
        combine(&[(vs * cs - vd * sn, t), (vs * sn + vd * cs, n), (vw, a)])
    }

    /// The bent point of local coordinates `l`.
    fn bend_local(&self, [s, d, w]: [f64; 3]) -> [f64; 3] {
        let (t, n, a) = (self.col(0), self.col(1), self.col(2));
        let rho = self.radius() - d;
        let phi = s / self.radius();
        combine(&[
            (1.0, self.origin()),
            (rho * fmath::sin(phi), t),
            (self.radius() - rho * fmath::cos(phi), n),
            (w, a),
        ])
    }

    /// The local components `(t, n, a)` of the world vector `v`.
    fn local_vector(&self, v: [f64; 3]) -> [f64; 3] {
        [
            dot(v, self.col(0)),
            dot(v, self.col(1)),
            dot(v, self.col(2)),
        ]
    }

    /// The place along the part, held at the limits.
    fn held(&self, s: f64) -> f64 {
        let s = self.start.map_or(s, |a| s.max(a));
        self.end.map_or(s, |b| s.min(b))
    }

    /// The motion of the slice square to the part at `s`.
    fn slice(&self, s: f64) -> Affine {
        let (t, n, a) = (self.col(0), self.col(1), self.col(2));
        let (sin, cos) = fmath::sin_cos(s / self.radius());
        let from = combine(&[(1.0, self.origin()), (s, t)]);
        motion(from, self.mapped([s, 0.0, 0.0]), |v| {
            let (x, y, z) = (dot(v, t), dot(v, n), dot(v, a));
            combine(&[(x * cos - y * sin, t), (x * sin + y * cos, n), (z, a)])
        })
    }

    /// The bend without its limits.
    #[must_use]
    pub const fn steady(&self) -> &Bend {
        &self.bend
    }

    /// Whether the bend has a limit.
    #[must_use]
    pub fn is_limited(&self) -> bool {
        self.start.is_some() || self.end.is_some()
    }
}

fn norm(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}

/// The sum of the scaled vectors `terms`.
fn combine(terms: &[(f64, [f64; 3])]) -> [f64; 3] {
    terms.iter().fold([0.0; 3], |acc, (f, v)| {
        [acc[0] + f * v[0], acc[1] + f * v[1], acc[2] + f * v[2]]
    })
}

/// Refuses a part that would wrap onto itself: one whose `points` (its vertices) span a full turn
/// or more along the bend.
///
/// # Errors
///
/// [`MapFault`] when it does.
pub fn check_turn(map: &BendMap, points: impl IntoIterator<Item = [f64; 3]>) -> Result<()> {
    // Only the slab a limited bend bends turns: the rest runs on straight.
    let (start, end) = map.slab();
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in points {
        let s = map.local(p)[0].max(start).min(end);
        lo = lo.min(s);
        hi = hi.max(s);
    }
    let turn = std::f64::consts::TAU * map.radius();
    if hi - lo >= turn {
        return Err(MapFault::new(
            OP,
            "the part spans a full turn or more along the bend at this radius, so it would \
             wrap onto itself; use a larger radius",
        ));
    }
    Ok(())
}
