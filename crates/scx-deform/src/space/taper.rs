// Written for solidcorex. Apache-2.0.
//! The taper of a body along an axis ([`TaperMap`]): each slice square to the axis is scaled
//! about the axis, by a factor that follows a smooth law along the taper: evenly from 1 at the
//! start to the end's scale `K` ([`Law::even`]), eased at either end ([`Law::eased`]), or any
//! smooth formula. Material before the start is scaled by the law's factor at the start (1, for
//! the even and eased laws), and material past the end by its factor at the end. Positions
//! along the axis do not move.
//!
//! The frame: a point `o` on the axis where the taper starts, the axis' unit direction `a`, and
//! two unit vectors `e1`, `e2` square to it with `e1 x e2 = a`; for a taper in one direction
//! only, `e1` is that direction. A point `p` with local coordinates `x = e1.(p - o)`,
//! `y = e2.(p - o)`, `z = a.(p - o)` goes to
//!
//! ```text
//! p' = o + s(z) x e1 + t(z) y e2 + z a,   s(z) = 1 + (K - 1) f(clamp(z, 0, L) / L)
//! ```
//!
//! with `L` the taper's length, `f` its law, and `t = s` for a taper both ways across the axis,
//! `t = 1` for one in the direction `e1` only (a wedge), or `t = 1 + (K2 - 1) f` with an end's
//! scale `K2` of its own along `e2` ([`TaperMap::scaled_across`]). The Jacobian determinant is
//! `s t`, so the map is one to one while both scales stay above zero, which
//! [`TaperMap::with_law`] checks along the whole taper. It does not keep volumes.
//!
//! As for a twist ([`crate::space::twist::TwistMap`]), the clamp creases the image at the planes
//! `z = 0` and `z = L` where the law's slope is not zero; the caller splits the body's faces
//! there first (`solidcore_ops::taper`), and each face is mapped by its piece's smooth map
//!.

use std::sync::Arc;

use crate::space::{Box3, Hessian3, JetEnclosure, SecondJetEnclosure};
use crate::space::{MapFault, SpaceMap};
use scx_num::interval::Ivl;
use scx_num::math::Affine;
use scx_num::vector3d::Point3;
use scx_surface::Plane;

use crate::space::bend::PARALLEL_TO_ROUNDING;
use crate::space::law::Law;
use crate::space::{Result, SLACK, middle, motion, square_at, square_plane};

const OP: &str = "deform::taper";

/// Largest length or coordinate the taper takes (mm).
const MAX_EXTENT: f64 = 1e7;

/// Largest scale, and the inverse of the smallest, a taper may reach anywhere along it.
const MAX_SCALE: f64 = 1e3;

/// Which part of the taper a map is ([`TaperMap`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece {
    /// The whole taper: as at the start before it, tapering between start and end, scaled by
    /// the end's factor after it.
    Whole,
    /// Before the start: scaled by the law's factor at the start.
    Before,
    /// The taper `s = 1 + (K - 1) f(z / L)` unclamped, wherever the law is defined (it is the
    /// taper between start and end).
    Within,
    /// After the end: scaled by the law's factor at the end.
    After,
}

/// The taper of space along an axis (module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct TaperMap {
    origin: [f64; 3],
    /// Columns of the frame: `e1`, `e2`, `a` (the axis).
    basis: [[f64; 3]; 3],
    length: f64,
    /// The end's scale along `e1` (`K`) and along `e2`: the same for a taper both ways, 1 for
    /// one along `e1` only.
    scales: [f64; 2],
    /// The law `f`, over `u = z / L`.
    profile: Arc<Law>,
    /// `s` and `t` before the start and past the end.
    start_scales: [f64; 2],
    end_scales: [f64; 2],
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

/// How far, along each way across the axis, a slice is scaled where the law's value is `f`.
fn scaled_by(scales: [f64; 2], f: f64) -> [f64; 2] {
    scales.map(|k| 1.0 + (k - 1.0) * f)
}

fn all_finite<'a>(it: impl IntoIterator<Item = &'a (f64, f64)>) -> bool {
    it.into_iter()
        .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
}

/// Refuses an end's `scale` that is not above zero or past [`MAX_SCALE`], or with which `profile`
/// takes a slice there somewhere along the taper.
fn check_scale(profile: &Law, scale: f64) -> Result<()> {
    if !(scale.is_finite() && scale > 1.0 / MAX_SCALE && scale < MAX_SCALE) {
        return Err(MapFault::new(
            OP,
            "the taper's scale must be above zero and not too large",
        ));
    }
    // The scale over each of 64 stretches of `u`, enclosed: above zero and below the cap.
    let grow = Ivl::from(scale - 1.0);
    let in_range = (0..64_u32).all(|i| {
        let u = Ivl::new(f64::from(i) / 64.0, f64::from(i + 1) / 64.0);
        profile.jet(u).is_some_and(|j| {
            let s = Ivl::from(1.0) + grow * j.v;
            s.lo > 1.0 / MAX_SCALE && s.hi < MAX_SCALE
        })
    });
    if in_range {
        Ok(())
    } else {
        Err(MapFault::new(
            OP,
            "the taper shrinks a slice to nothing, or grows it too far, somewhere along it",
        ))
    }
}

impl TaperMap {
    /// The even taper along the axis through `origin` along `axis`, starting at `origin`,
    /// scaling each slice both ways across the axis from 1 there to `scale` at `length` along
    /// it.
    ///
    /// # Errors
    ///
    /// As [`TaperMap::with_law`].
    pub fn new(origin: [f64; 3], axis: [f64; 3], length: f64, scale: f64) -> Result<Self> {
        Self::with_law(origin, axis, None, length, scale, Law::even())
    }

    /// The taper along the axis through `origin` along `axis`, starting at `origin`, whose
    /// scale at `z` along it is `1 + (scale - 1) f(z / length)` with `f` the law `profile`,
    /// held at its ends' values before the start and past the end. With a `direction` (square
    /// to the axis) only that way across the axis is scaled; without, both ways are.
    ///
    /// # Errors
    ///
    /// [`MapFault`] for a non-finite or out-of-range input, a zero axis, a
    /// direction that is zero or not square to the axis, a length not above zero, a scale not
    /// above zero or past [`MAX_SCALE`], and for a law that is not defined or not smooth
    /// somewhere from `u = 0` to `u = 1`, nested too deeply, or whose scale reaches zero or
    /// past [`MAX_SCALE`] somewhere along the taper.
    pub fn with_law(
        origin: [f64; 3],
        axis: [f64; 3],
        direction: Option<[f64; 3]>,
        length: f64,
        scale: f64,
        profile: Law,
    ) -> Result<Self> {
        if !finite3(origin) || !finite3(axis) || !direction.is_none_or(finite3) {
            return Err(MapFault::new(
                OP,
                "the taper axis or direction is not finite",
            ));
        }
        if !(length.is_finite() && length > 0.0 && length < MAX_EXTENT) {
            return Err(MapFault::new(OP, "the taper's length must be above zero"));
        }
        let a = unit(axis).ok_or_else(|| MapFault::new(OP, "the taper axis is zero"))?;
        let e1 = if let Some(d) = direction {
            let d = unit(d).ok_or_else(|| MapFault::new(OP, "the taper's direction is zero"))?;
            if dot(d, a).abs() > PARALLEL_TO_ROUNDING {
                return Err(MapFault::new(
                    OP,
                    "the taper's direction must be square to its axis",
                ));
            }
            unit(combine(&[(1.0, d), (-dot(d, a), a)]))
                .ok_or_else(|| MapFault::new(OP, "the taper's direction is zero"))?
        } else {
            // Square to `a`, from the world axis least along it.
            let least = if a[0].abs() <= a[1].abs() && a[0].abs() <= a[2].abs() {
                [1.0, 0.0, 0.0]
            } else if a[1].abs() <= a[2].abs() {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            };
            unit(cross(least, a)).ok_or_else(|| MapFault::new(OP, "the taper axis is zero"))?
        };
        let e2 = cross(a, e1);
        let basis = [
            [e1[0], e2[0], a[0]],
            [e1[1], e2[1], a[1]],
            [e1[2], e2[2], a[2]],
        ];
        if !profile.is_shallow() {
            return Err(MapFault::new(
                OP,
                "the taper's formula is nested too deeply",
            ));
        }
        if profile.first_rough(0.0, 1.0).is_some() {
            return Err(MapFault::new(
                OP,
                "the taper's formula is not defined, or not smooth, somewhere from u = 0 to 1",
            ));
        }
        check_scale(&profile, scale)?;
        let (Some(f0), Some(f1)) = (profile.value(0.0), profile.value(1.0)) else {
            return Err(MapFault::new(
                OP,
                "the taper's formula is not defined at its ends",
            ));
        };
        let scales = [scale, if direction.is_none() { scale } else { 1.0 }];
        Ok(Self {
            origin,
            basis,
            length,
            scales,
            profile: Arc::new(profile),
            start_scales: scaled_by(scales, f0),
            end_scales: scaled_by(scales, f1),
            piece: Piece::Whole,
        })
    }

    /// This taper with its end scaled by `scale` along the direction across the axis that is
    /// square to its own `direction`, instead of not at all: each slice then changes by its own
    /// factor each way.
    ///
    /// # Errors
    ///
    /// [`MapFault`] for a scale [`TaperMap::with_law`] refuses.
    pub fn scaled_across(self, scale: f64) -> Result<Self> {
        check_scale(&self.profile, scale)?;
        let ends = [self.profile.value(0.0), self.profile.value(1.0)];
        let [Some(f0), Some(f1)] = ends else {
            return Err(MapFault::new(
                OP,
                "the taper's formula is not defined at its ends",
            ));
        };
        let scales = [self.scales[0], scale];
        Ok(Self {
            scales,
            start_scales: scaled_by(scales, f0),
            end_scales: scaled_by(scales, f1),
            ..self
        })
    }

    /// The planes square to the axis where the taper's rate jumps (its start and its end) that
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

    /// The taper's length along the axis.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.length
    }

    /// The end's scale: along the taper's one direction where it has one, else both ways.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scales[0]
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

    /// Each way's scale and its rate along the axis over `z`, the law carried on past its ends.
    pub(super) fn scales_near(&self, z: Ivl) -> Option<[[Ivl; 2]; 2]> {
        self.scale_jets(z).map(|w| w.map(|[s, s1, ..]| [s, s1]))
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

    /// The scales `(s, t)` at axial coordinate `z` (not numbers where the law is not defined).
    fn scale_at(&self, z: f64) -> [f64; 2] {
        let within = |z: f64| {
            self.profile
                .value(z / self.length)
                .map_or([f64::NAN; 2], |f| scaled_by(self.scales, f))
        };
        match self.piece {
            Piece::Before => self.start_scales,
            Piece::Within => within(z),
            Piece::After => self.end_scales,
            Piece::Whole => {
                if z <= 0.0 {
                    self.start_scales
                } else if z >= self.length {
                    self.end_scales
                } else {
                    within(z)
                }
            }
        }
    }

    /// The scales `s = 1 + (K - 1) f(z / L)` and `t` and their first three derivatives along the
    /// axis over `z`, enclosed (the law unclamped); `None` where the law is not defined. A way
    /// that is not scaled is exactly 1.
    fn scale_jets(&self, z: Ivl) -> Option<[[Ivl; 4]; 2]> {
        let l = Ivl::from(self.length);
        let j = self.profile.jet(z / l)?;
        Some(self.scales.map(|k| {
            let (one, zero) = (Ivl::from(1.0), Ivl::from(0.0));
            if k == 1.0 {
                return [one, zero, zero, zero];
            }
            let g = Ivl::from(k - 1.0);
            [
                one + g * j.v,
                g * j.d1 / l,
                g * j.d2 / (l * l),
                g * j.d3 / (l * l * l),
            ]
        }))
    }

    /// The single piece this map is over axial coordinates `z`: its own, or for the whole taper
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

    /// Each way's scale and its rate (`ds/dz`) over axial coordinates `z`, enclosed: for a box
    /// that crosses a plane the rate jumps at, the hull of the rates on both sides, which still
    /// encloses every difference quotient (the map is continuous and smooth piece by piece).
    /// `None` where the law is not defined.
    fn scale_rates(&self, z: Ivl) -> Option<[(Ivl, Ivl); 2]> {
        let zero = Ivl::from(0.0);
        match self.piece_over(z) {
            Some(Piece::Before) => Some(self.start_scales.map(|s| (Ivl::from(s), zero))),
            Some(Piece::After) => Some(self.end_scales.map(|s| (Ivl::from(s), zero))),
            Some(Piece::Within) => Some(self.scale_jets(z)?.map(|[s, s1, ..]| (s, s1))),
            Some(Piece::Whole) | None => {
                let clamped = Ivl::new(z.lo.clamp(0.0, self.length), z.hi.clamp(0.0, self.length));
                Some(
                    self.scale_jets(clamped)?
                        .map(|[s, s1, ..]| (s, s1.hull(zero))),
                )
            }
        }
    }

    /// Each way's `[s′, s″, s‴]` over the local box `x` of a single piece (`None` where it crosses
    /// a plane the rate jumps at, or the law is not defined).
    fn smooth_parts(&self, x: &[Ivl; 3]) -> Option<[[Ivl; 3]; 2]> {
        match self.piece_over(x[2])? {
            Piece::Before | Piece::After => Some([[Ivl::from(0.0); 3]; 2]),
            Piece::Within | Piece::Whole => {
                Some(self.scale_jets(x[2])?.map(|[_, s1, s2, s3]| [s1, s2, s3]))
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

    /// The tapered point of world point `p`.
    fn tapered(&self, p: [f64; 3]) -> [f64; 3] {
        let [x, y, z] = self.local(p);
        let [s, t] = self.scale_at(z);
        combine(&[
            (1.0, self.origin),
            (s * x, self.col(0)),
            (t * y, self.col(1)),
            (z, self.col(2)),
        ])
    }
}

impl SpaceMap for TaperMap {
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
        let out = self.tapered([p.x, p.y, p.z]);
        if !out.iter().all(|c| c.is_finite()) {
            return Err(MapFault::new(OP, "a point tapers to a non-finite one"));
        }
        Ok(Point3::new(out[0], out[1], out[2]))
    }

    fn enclose_box(&self, p_box: Box3) -> Option<Box3> {
        let x = self.local_box(p_box)?;
        let [(s, _), (t, _)] = self.scale_rates(x[2])?;
        let v = self.world([s * x[0], t * x[1], x[2]]);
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
        let [(s, k), (t, kt)] = self.scale_rates(x[2])?;
        let (z, one) = (Ivl::from(0.0), Ivl::from(1.0));
        // Rows: the image's `e1`, `e2`, `a` components; columns: `x`, `y`, `z`.
        let local = [[s, z, k * x[0]], [z, t, kt * x[1]], [z, z, one]];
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
        let [[k1, k2, _], [t1, t2, _]] = self.smooth_parts(&x)?;
        let z = Ivl::from(0.0);
        // Local second derivatives of the image's `e1` and `e2` components (the `a`
        // component's are zero): only their `xz`, `yz` and `zz` entries are not zero:
        // `x'_xz = s′`, `x'_zz = s″ x`, `y'_yz = t′`, `y'_zz = t″ y`.
        let local = [(k1, z, k2 * x[0]), (z, t1, t2 * x[1])];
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
        let scales = match self.piece {
            Piece::Before => self.start_scales,
            Piece::After => self.end_scales,
            Piece::Whole if z.hi <= SLACK => self.start_scales,
            Piece::Whole if z.lo >= self.length - SLACK => self.end_scales,
            Piece::Within | Piece::Whole => return None,
        };
        (scales == [1.0; 2]).then_some(Affine::IDENTITY)
    }

    /// A plane square to the axis scales about the axis within itself.
    fn affine_on(&self, plane: &Plane) -> Option<Affine> {
        let z = square_at(plane, self.origin, self.col(2))?;
        let [s, t] = self.scale_at(z);
        if !(s.is_finite() && t.is_finite() && s > 0.0 && t > 0.0) {
            return None;
        }
        let centre = combine(&[(1.0, self.origin), (z, self.col(2))]);
        // Along the axis nothing on the plane tells how it scales: as `s`, a similarity where it
        // is one.
        Some(motion(centre, centre, |v| {
            combine(&[
                (s * dot(v, self.col(0)), self.col(0)),
                (t * dot(v, self.col(1)), self.col(1)),
                (s * dot(v, self.col(2)), self.col(2)),
            ])
        }))
    }
}
