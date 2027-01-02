// Written for solidcorex. Apache-2.0.
//! A body moved by a surface-to-surface morph (the pin's #22231 `deform::surface_map` and
//! `deform::brep`): space is carried from a base surface onto a control surface, and the
//! body's faces and edges are fitted again to the moved points.
//!
//! **The map** ([`SurfaceMorph`]). A point `P` goes to its base parameter `uv_b`, by the
//! base surface's nearest point ([`Projection::Normal`], the certified global inversion,
//! clamped into the base domain) or along a direction ([`Projection::Along`], the pin's grid
//! seed and Newton steps, refused where the line misses). `uv_b`, normalised over the base
//! domain, is swapped and flipped by the [`UvMatch`] and read on the control domain as
//! `uv_c`. With `B = S_b(uv_b)`, `C = S_c(uv_c)` and the reference faces' outward normals
//! `n_b`, `n_c`, [`Carry::NormalToNormal`] sends `P` to `C + n_c h + r`, where `w` is `n_b`
//! (or the direction), `h = (P - B) . w` and `r = (P - B) - w h` (the part a clamp leaves);
//! [`Carry::Translate`] sends it to `C + (P - B)`. The result is `P + scale (M - P)`.
//!
//! **The body** ([`morph`]). The topology and ids are kept. A zero scale is the body itself.
//! Where the map is one rigid motion over the body's box (an identical base and control,
//! under a direction only for [`Carry::Translate`] and where the map over the whole box is
//! enclosed, or plane to plane inside the domain with matching frames) the body moves by that
//! [`Affine`] and keeps its exact kinds, as the pin's `exact_rigid_matrix`. Otherwise, as
//! the pin's `deform_brep`:
//!
//! - **Vertices** are mapped.
//! - **Faces.** Each chosen face's surface is the cubic interpolant of the moved points of
//!   a uniform grid over the face's uv box, `5 x 5` refined `n -> 2n - 1` to 65 in the
//!   directions whose midpoints miss, until every cell's midpoints lie within a quarter of
//!   the aim. The uv is kept, so `S'(p(t))` stays on `M(S(p(t))) = M(C(t))`: the pcurves
//!   are kept.
//! - **Edges.** Each moved edge's curve is the cubic interpolant at the same parameter of
//!   9 to 65 moved points, its ends the moved vertices, checked at every span's midpoint
//!   the same way.
//! - **Partial selection.** Only the chosen faces move. An edge they share with a face not
//!   chosen must stay within the aim at samples (else [`MorphRefusal::Tears`]) and is
//!   kept, as is every vertex on an edge of a face not chosen.
//! - **Certificates.** Once a grid passes at its midpoints, the fit is proved as the pin's
//!   `certify_surface_fit` and `certify_curve_fit`: over each cell (span) the map's
//!   Jacobian is enclosed and the mean-value form `|M(m) - S'(m)| + |(S'_u - J S_u) du| +
//!   |(S'_v - J S_v) dv|` bounds the miss; a cell that fails is cut in four (two), at most
//!   10 deep and 65 536 cells (4 096 spans), breadth first. A cell whose midpoint misses
//!   grows the grid; a fit the caps cannot prove keeps its sampled miss. The map's foot is
//!   proved by Krawczyk over the base (or by interval frame dots along a direction) and
//!   proved the only one: every other piece of the base domain is ruled out by distance,
//!   by the sign of the gradient where no minimum can lie, or by a Krawczyk step whose
//!   zeros lie in the proved box. A foot on or past the rim of a curved base is not proved.
//!   A kept edge is proved within the aim the same way, its tear refused where proved.
//! - **Accuracy.** Each kept pcurve's gap on the new surface is bracketed by
//!   [`pcurve_edge_gap`] against the larger of its sampled gap and the sum of the face's
//!   and edge's fit misses and the use's old bound, then against the aim; the use's bound
//!   is the first allowance it is proved within (past the first, the bracket's upper end),
//!   the edge's accuracy the largest over its uses. Where the fits, the edge and the gap are all
//!   proved the bound is [`Basis::Certified`] (an interval [`Claim::PcurveOnSurface`],
//!   joined with the old bound's basis); otherwise it is the sampled gap,
//!   [`Basis::Sampled`] owing [`Owed::MorphFit`]. A gap proved past the aim, or sampled
//!   past it, is refused, as the pin's.
//! - **Orientation.** A closed shell that turns inside out or collapses is refused by
//!   [`Draft::finish`](scx_brep::Draft)'s orientation check ([`MorphRefusal::Inverted`]),
//!   the pin's volume sign.

use core::fmt;
use std::collections::VecDeque;
use std::sync::Arc;

use scx_brep::op::{Cx, Done, Report};
use scx_brep::{
    Brep, EdgeId, EdgeShape, FaceId, FaceSide, FinishCause, ShellId, UseGeom, VertexId,
};
use scx_curve::{Curve, Curve2};
use scx_num::budget::{Budget, Exhausted, Stop, Stopped};
use scx_num::cert::{Basis, Cert, Claim, Method, Owed, Reads, Recorded};
use scx_num::error::ErrorKind;
use scx_num::extent1d::Extent1d;
use scx_num::extent2d::Extent2d;
use scx_num::extent3d::Extent3d;
use scx_num::fmath::hypot;
use scx_num::interval::Ivl;
use scx_num::math::Affine;
use scx_num::units::{Accuracy, Length};
use scx_num::vector2d::Point2;
use scx_num::vector3d::{Point3, UnitVec3, Vec3};
use scx_nurbs::Approach;
use scx_nurbs::fit::End;
use scx_nurbs_surface::Net;
use scx_surface::patch::Jet;
use scx_surface::{
    Aim, GapError, Inversion, Plane, Short, Surface, SurfaceError, Uv, UvMap, pcurve_edge_gap,
};

use crate::NoItems;
use crate::space::MapFault;

pub(crate) mod enclose;

use enclose::{Jacobian, Lack, Sole, V, jet1_at, lift};

/// The largest grid side and curve sample count (the pin's `MAX_SAMPLES`).
const MAX_SAMPLES: usize = 65;
/// Samples per use when reading a pcurve's gap, and per edge when checking it stays.
const GAP_SAMPLES: usize = 17;
/// The grid side of the directional projection's seed (the pin's `N + 1`).
const ALONG_SEED: usize = 10;
/// The directional projection's Newton steps.
const ALONG_STEPS: usize = 24;
/// The most cells a surface fit's certificate inspects (the pin's 65 536).
const CERT_CELLS: usize = 65_536;
/// The most spans a curve's certificate inspects (the pin's 4 096).
const CERT_SPANS: usize = 4_096;
/// How many times a certificate's cell or span is cut in two (the pin's 10).
const CERT_DEPTH: usize = 10;

/// How a point finds its parameter on the base surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Projection {
    /// The base surface's nearest point, clamped into the base domain.
    Normal,
    /// Along `direction`: the point of the base surface on the line through the point,
    /// found within `within` of the line, else refused ([`MorphRefusal::Miss`]).
    Along {
        /// The direction.
        direction: UnitVec3,
        /// How near the line the found point must be.
        within: Length,
    },
}

/// How the offset from the base surface is carried to the control surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Carry {
    /// The signed distance along the base normal (or the direction) goes along the control
    /// surface's normal.
    NormalToNormal,
    /// The offset `P - B` is kept as a vector.
    Translate,
}

/// How the normalised base parameter is read on the control: swapped first, then each
/// coordinate flipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UvMatch {
    /// Swap `u` and `v`.
    pub swap: bool,
    /// Reverse `u`.
    pub flip_u: bool,
    /// Reverse `v`.
    pub flip_v: bool,
}

impl UvMatch {
    /// The parameters as they are.
    pub const SAME: Self = Self {
        swap: false,
        flip_u: false,
        flip_v: false,
    };
}

/// The unit vector along `d`, scaled first so that a tiny or huge finite vector has one
/// (the pin's `normalize_direction`); `None` for a zero or not finite vector.
#[must_use]
pub fn direction(d: Vec3) -> Option<UnitVec3> {
    if !(d.x.is_finite() && d.y.is_finite() && d.z.is_finite()) {
        return None;
    }
    let m = d.x.abs().max(d.y.abs()).max(d.z.abs());
    if m == 0.0 {
        return None;
    }
    Vec3::new(d.x / m, d.y / m, d.z / m).normalized()
}

/// A reference surface: the surface, the uv domain the morph normalises over, and whether
/// its outward side is its natural normal's.
#[derive(Debug, Clone, PartialEq)]
pub struct Reference {
    surface: Surface,
    domain: Extent2d,
    forward: bool,
}

impl Reference {
    /// `surface` over `domain`, its outward normal the natural one when `forward`.
    ///
    /// # Errors
    ///
    /// [`MorphRefusal::DegenerateDomain`] for a domain not finite or thinner than `1e-12`.
    pub fn new(surface: Surface, domain: Extent2d, forward: bool) -> Result<Self, MorphRefusal> {
        let s = domain.size();
        if !(s.x.is_finite() && s.y.is_finite() && s.x > 1e-12 && s.y > 1e-12) {
            return Err(MorphRefusal::DegenerateDomain);
        }
        Ok(Self {
            surface,
            domain,
            forward,
        })
    }

    /// The face `face` of `body`: its surface over its uv box, forward unless its front is
    /// material and its back is not (the pin's face use orientation).
    ///
    /// # Errors
    ///
    /// [`MorphRefusal::NoFace`], [`MorphRefusal::NoDomain`] where the uv box is unbounded
    /// or cannot be enclosed, and as [`Reference::new`].
    pub fn of_face(body: &Brep, face: FaceId) -> Result<Self, MorphRefusal> {
        let f = body.face(face).ok_or(MorphRefusal::NoFace { face })?;
        let domain = f.uv_box().ok_or(MorphRefusal::NoDomain { face })?;
        let solid = |side| f.shell(side).region().is_solid();
        let forward = !solid(FaceSide::Front) || solid(FaceSide::Back);
        Self::new(f.surface().clone(), domain, forward)
    }

    /// The surface.
    #[must_use]
    pub const fn surface(&self) -> &Surface {
        &self.surface
    }

    /// The uv domain.
    #[must_use]
    pub const fn domain(&self) -> Extent2d {
        self.domain
    }

    /// The outward unit normal at `uv`.
    fn normal(&self, uv: Point2) -> Result<Vec3, MorphError> {
        let n = self
            .surface
            .normal(uv, [Approach::Above; 2])
            .ok_or(MorphError::Refused(MorphRefusal::NoNormal))?
            .as_vec();
        Ok(if self.forward { n } else { -n })
    }
}

/// The surface-to-surface map (module docs).
#[derive(Debug, Clone)]
pub struct SurfaceMorph {
    base: Reference,
    control: Reference,
    projection: Projection,
    carry: Carry,
    uv: UvMatch,
    scale: f64,
}

impl SurfaceMorph {
    /// The map from `base` to `control`, at `scale` (`1` the whole way, `0` the identity).
    ///
    /// # Errors
    ///
    /// [`MorphRefusal::Scale`] for a scale not finite, [`MorphRefusal::Within`] for a
    /// directional projection's `within` not positive and finite.
    pub fn new(
        base: Reference,
        control: Reference,
        projection: Projection,
        carry: Carry,
        uv: UvMatch,
        scale: f64,
    ) -> Result<Self, MorphRefusal> {
        if !scale.is_finite() {
            return Err(MorphRefusal::Scale);
        }
        if let Projection::Along { within, .. } = projection
            && !(within.mm() > 0.0 && within.mm().is_finite())
        {
            return Err(MorphRefusal::Within);
        }
        Ok(Self {
            base,
            control,
            projection,
            carry,
            uv,
            scale,
        })
    }

    /// The scale.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// The image of `p`.
    ///
    /// # Errors
    ///
    /// [`MorphRefusal::NotFinite`] for a point or image not finite, [`MorphRefusal::Miss`],
    /// [`MorphRefusal::NoNormal`] where a reference has no normal at the parameter, and the
    /// base inversion's budget, stop and defect.
    pub fn map(&self, p: Point3, budget: &mut Budget, stop: &Stop) -> Result<Point3, MorphError> {
        self.map_near(p, &mut None, budget, stop)
    }

    /// [`Self::map`], the base inversion warm-started at `near` and `near` left at its foot.
    fn map_near(
        &self,
        p: Point3,
        near: &mut Option<Point2>,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Point3, MorphError> {
        if !finite(p) {
            return Err(MorphError::Refused(MorphRefusal::NotFinite));
        }
        if self.scale == 0.0 {
            return Ok(p);
        }
        budget.charge(1)?;
        let ub = self.base_uv(p, near, budget, stop)?;
        let uc = self.control_uv(ub);
        let b = self.base.surface.point(ub);
        let c = self.control.surface.point(uc);
        let mapped = match self.carry {
            Carry::Translate => c + (p - b),
            Carry::NormalToNormal => {
                let nb = self.base.normal(ub)?;
                let nc = self.control.normal(uc)?;
                let w = match self.projection {
                    Projection::Normal => nb,
                    Projection::Along { direction, .. } => direction.as_vec(),
                };
                let r = p - b;
                let h = r.dot(w);
                c + nc * h + (r - w * h)
            }
        };
        let out = p + (mapped - p) * self.scale;
        if finite(out) {
            Ok(out)
        } else {
            Err(MorphError::Refused(MorphRefusal::NotFinite))
        }
    }

    fn base_uv(
        &self,
        p: Point3,
        near: &mut Option<Point2>,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Point2, MorphError> {
        match self.projection {
            Projection::Normal => {
                let dom = &self.base.domain;
                let inv = self
                    .base
                    .surface
                    .invert(p, *near, Some(dom), budget, stop)
                    .map_err(searched)?;
                let (Inversion::Inside(f) | Inversion::Outside(f)) = inv;
                *near = Some(f.at);
                Ok(into_domain(f.at, &self.base.surface, dom))
            }
            Projection::Along { direction, within } => self.along(p, direction, within),
        }
    }

    /// The pin's `project_direction`: the best of a `10 x 10` grid over the base domain by
    /// distance from the line, then Newton steps on the two across-line components, clamped
    /// to the domain; refused unless the end is proved within `within` of the line (an
    /// interval enclosure of its point; the pin's reads it in floating point).
    fn along(&self, p: Point3, d: UnitVec3, within: Length) -> Result<Point2, MorphError> {
        let (e1, e2) = across(d.as_vec());
        let s = &self.base.surface;
        let dom = &self.base.domain;
        let (lo, size) = (dom.min(), dom.size());
        let off = |q: Point3| {
            let r = q - p;
            (r.dot(e1), r.dot(e2))
        };
        let steps = (ALONG_SEED - 1) as f64;
        let mut best = dom.mid();
        let mut best_e = f64::INFINITY;
        for iu in 0..ALONG_SEED {
            let u = lo.x + size.x * (iu as f64 / steps);
            for iv in 0..ALONG_SEED {
                let v = lo.y + size.y * (iv as f64 / steps);
                let (a, b) = off(s.point(Point2::new(u, v)));
                let e = a * a + b * b;
                if e < best_e {
                    best_e = e;
                    best = Point2::new(u, v);
                }
            }
        }
        let mut uv = best;
        for _ in 0..ALONG_STEPS {
            let j = s.jet::<1>(uv, [Approach::Above; 2]);
            let (Some(su), Some(sv)) = (j.get(1, 0), j.get(0, 1)) else {
                break;
            };
            let (f1, f2) = off(s.point(uv));
            if hypot(f1, f2) <= within.mm() * 1e-3 {
                break;
            }
            let (j11, j12, j21, j22) = (su.dot(e1), sv.dot(e1), su.dot(e2), sv.dot(e2));
            let det = j11 * j22 - j12 * j21;
            if !det.is_finite() || det.abs() <= 1e-24 {
                break;
            }
            let du = -(j22 * f1 - j12 * f2) / det;
            let dv = -(-j21 * f1 + j11 * f2) / det;
            let next = dom.clamp_point(Point2::new(uv.x + du, uv.y + dv));
            let moved = (next.x - uv.x).abs() + (next.y - uv.y).abs();
            uv = next;
            if moved <= 1e-12 * (size.x.abs() + size.y.abs() + 1.0) {
                break;
            }
        }
        // The end, certified: the enclosed point's distance from the line `|(S - P) x d|`.
        let dl = d.as_vec().map(Ivl::from);
        let miss = jet1_at(s, uv.x, uv.y).map(|j| (j.p - lift(p)).cross(dl).norm() / dl.norm());
        if miss.is_some_and(|m| m.is_finite() && m.hi <= within.mm()) {
            Ok(uv)
        } else {
            Err(MorphError::Refused(MorphRefusal::Miss))
        }
    }

    /// The pin's `map_uv`: normalise over the base domain (clamped to `[0, 1]`), swap,
    /// flip, and read on the control domain.
    fn control_uv(&self, uv: Point2) -> Point2 {
        let (b0, bs) = (self.base.domain.min(), self.base.domain.size());
        let mut nu = ((uv.x - b0.x) / bs.x).clamp(0.0, 1.0);
        let mut nv = ((uv.y - b0.y) / bs.y).clamp(0.0, 1.0);
        if self.uv.swap {
            core::mem::swap(&mut nu, &mut nv);
        }
        if self.uv.flip_u {
            nu = 1.0 - nu;
        }
        if self.uv.flip_v {
            nv = 1.0 - nv;
        }
        let (c0, cs) = (self.control.domain.min(), self.control.domain.size());
        Point2::new(c0.x + nu * cs.x, c0.y + nv * cs.y)
    }

    /// The rigid motion the map is over `body` (the pin's `exact_rigid_matrix`): the
    /// identity at zero scale, or for an identical base and control read the same way,
    /// under the nearest-point projection or under a direction whose projection of every
    /// point of `body` is proved (an enclosure of the map over the whole box, the pin's
    /// `enclose_box`); and for two planes whose projection of `body` stays inside the base
    /// domain, a translation where the frames' tangents and the carried normal agree, or at
    /// full scale with the nearest point and the normal carry a rotation taking the base's
    /// frame to the control's where their sizes agree. `None` otherwise.
    ///
    /// Under the nearest point the identity needs no proof of the base's normal over its
    /// domain (the pin asks for one): with the base and control the same, every image is
    /// the point itself wherever the map is defined.
    ///
    /// # Errors
    ///
    /// The directional enclosure's budget and stop.
    pub fn rigid(
        &self,
        body: &Extent3d,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Option<Affine>, MorphError> {
        if self.scale == 0.0 {
            return Ok(Some(Affine::IDENTITY));
        }
        let normal = self.projection == Projection::Normal;
        let same_uv = self.base.domain.min() == self.control.domain.min()
            && self.base.domain.max() == self.control.domain.max()
            && self.uv == UvMatch::SAME
            && self.base.forward == self.control.forward;
        if same_uv && self.base.surface == self.control.surface {
            // Along a direction only Translate is the identity on one surface: NormalToNormal
            // turns the height along the direction onto the normal (`P + (n - d) h`), the
            // pin's #27527.
            let proved = normal
                || (self.carry == Carry::Translate && {
                    let (lo, hi) = (body.min(), body.max());
                    let x = Vec3::new(
                        Ivl::new(lo.x, hi.x),
                        Ivl::new(lo.y, hi.y),
                        Ivl::new(lo.z, hi.z),
                    );
                    self.enclose_point(x, None, budget, stop)?.is_some()
                });
            if proved {
                return Ok(Some(Affine::IDENTITY));
            }
        }
        Ok(self.plane_motion(body))
    }

    /// [`Self::rigid`] between two planes.
    fn plane_motion(&self, body: &Extent3d) -> Option<Affine> {
        let normal = self.projection == Projection::Normal;
        let (Surface::Plane(pb), Surface::Plane(pc)) = (&self.base.surface, &self.control.surface)
        else {
            return None;
        };
        let fb = pb.frame();
        let (o, x, y, z) = (
            fb.origin(),
            fb.x().as_vec(),
            fb.y().as_vec(),
            fb.z().as_vec(),
        );
        let dom = &self.base.domain;
        let (lo, hi) = (dom.min(), dom.max());
        for corner in body.corners() {
            let q = match self.projection {
                Projection::Normal => corner,
                Projection::Along { direction, .. } => {
                    let d = direction.as_vec();
                    let dn = d.dot(z);
                    if dn == 0.0 {
                        return None;
                    }
                    corner - d * ((corner - o).dot(z) / dn)
                }
            };
            let r = q - o;
            let (u, v) = (r.dot(x), r.dot(y));
            if !(u >= lo.x && u <= hi.x && v >= lo.y && v <= hi.y) {
                return None;
            }
        }
        let at = |s: &Surface, uv: Point2| s.point(uv);
        let (b00, b10, b01) = (
            at(&self.base.surface, lo),
            at(&self.base.surface, Point2::new(hi.x, lo.y)),
            at(&self.base.surface, Point2::new(lo.x, hi.y)),
        );
        let ctl = |uv: Point2| at(&self.control.surface, self.control_uv(uv));
        let (c00, c10, c01) = (
            ctl(lo),
            ctl(Point2::new(hi.x, lo.y)),
            ctl(Point2::new(lo.x, hi.y)),
        );
        let (du_b, dv_b, du_c, dv_c) = (b10 - b00, b01 - b00, c10 - c00, c01 - c00);
        let sign = |f: bool| if f { 1.0 } else { -1.0 };
        let nb = z * sign(self.base.forward);
        let nc = pc.frame().z().as_vec() * sign(self.control.forward);
        let w = match self.projection {
            Projection::Normal => nb,
            Projection::Along { direction, .. } => direction.as_vec(),
        };
        let size = 1.0 + du_b.length() + dv_b.length();
        let same_tangents =
            (du_c - du_b).length() <= 1e-13 * size && (dv_c - dv_b).length() <= 1e-13 * size;
        let same_normal = match self.carry {
            Carry::Translate => true,
            Carry::NormalToNormal => (nc - w).length() <= 1e-13,
        };
        if same_tangents && same_normal {
            let t = (c00 - b00) * self.scale;
            return t.is_finite().then(|| Affine::translation(t));
        }
        let congruent = (du_c.length() - du_b.length()).abs() <= 1e-13 * size
            && (dv_c.length() - dv_b.length()).abs() <= 1e-13 * size
            && (du_c.dot(dv_c) - du_b.dot(dv_b)).abs() <= 1e-13 * size * size;
        if (self.scale - 1.0).abs() > 1e-15
            || !normal
            || self.carry != Carry::NormalToNormal
            || !congruent
        {
            return None;
        }
        let (eu_b, eu_c) = (du_b.normalized()?.as_vec(), du_c.normalized()?.as_vec());
        let (ev_b, ev_c) = (nb.cross(eu_b), nc.cross(eu_c));
        if (dv_b.dot(ev_b) - dv_c.dot(ev_c)).abs() > 1e-13 * size {
            return None;
        }
        // The axes' images: X = eu_c eu_b.x + ev_c ev_b.x + nc nb.x, and so on.
        let image = |a: f64, b: f64, c: f64| eu_c * a + ev_c * b + nc * c;
        let ax = image(eu_b.x, ev_b.x, nb.x);
        let ay = image(eu_b.y, ev_b.y, nb.y);
        let az = image(eu_b.z, ev_b.z, nb.z);
        let moved = ax * b00.x + ay * b00.y + az * b00.z;
        let t = c00 - moved.to_point();
        let a = Affine::from_axes(ax, ay, az, t.to_point());
        a.is_finite().then_some(a)
    }
}

/// What the refit asks of a map of space.
pub(crate) trait Moves {
    /// The image of `p`, a search warm-started at `near`.
    fn map_near(
        &self,
        p: Point3,
        near: &mut Option<Point2>,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Point3, MorphError>;
    /// The image of every point of `x`, enclosed.
    fn enclose_point(
        &self,
        x: V,
        sole: Option<Sole>,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Option<V>, MorphError>;
    /// The map's Jacobian over `x`.
    fn enclose_jet(
        &self,
        x: V,
        sole: &mut Option<Sole>,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Result<Jacobian, Lack>, MorphError>;
    /// The first and second derivatives over `x`, where the map gives them: `J`'s rows, and for
    /// each coordinate of the image its Hessian's rows.
    fn second(&self, x: V) -> Option<([V; 3], [[V; 3]; 3])> {
        let _ = x;
        None
    }
    /// Whether the map is the identity.
    fn still(&self) -> bool;
    /// The one motion the map is over the whole body's box.
    fn rigid(
        &self,
        body: &Extent3d,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Option<Affine>, MorphError>;
    /// The similarity the map is over `over`.
    fn similarity_over(&self, over: &Extent3d) -> Option<Affine> {
        let _ = over;
        None
    }
    /// The affine map the map is all over `plane`.
    fn affine_on(&self, plane: &Plane) -> Option<Affine> {
        let _ = plane;
        None
    }
    /// The exact image of a face's surface.
    fn exact_surface(
        &self,
        surface: &Surface,
        near: Point3,
        over: &Extent3d,
    ) -> Option<(Surface, Uv)> {
        let _ = (surface, near, over);
        None
    }
    /// The closed-form map this is all over `over`
    /// ([`crate::space::SpaceMap::volume_over`]).
    fn volume_over(&self, over: &Extent3d) -> Option<scx_surface::VolumeMap> {
        let _ = over;
        None
    }
    /// The smooth map this is over `face`, where it is smooth only piece by piece
    /// ([`crate::space::SpaceMap::one_side`]).
    fn one_side(&self, face: scx_brep::Face<'_>) -> Option<Box<dyn crate::space::SpaceMap>> {
        let _ = face;
        None
    }
    /// Whether the image of a surface or curve that closes smoothly closes smoothly too, so that
    /// its fit is made to.
    fn keeps_closure(&self) -> bool {
        false
    }
    /// The largest grid side and curve sample count of a fit.
    fn most_samples(&self) -> usize {
        MAX_SAMPLES
    }
}

impl Moves for SurfaceMorph {
    fn map_near(
        &self,
        p: Point3,
        near: &mut Option<Point2>,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Point3, MorphError> {
        Self::map_near(self, p, near, budget, stop)
    }
    fn enclose_point(
        &self,
        x: V,
        sole: Option<Sole>,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Option<V>, MorphError> {
        Self::enclose_point(self, x, sole, budget, stop)
    }
    fn enclose_jet(
        &self,
        x: V,
        sole: &mut Option<Sole>,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Result<Jacobian, Lack>, MorphError> {
        Self::enclose_jet(self, x, sole, budget, stop)
    }
    fn still(&self) -> bool {
        self.scale == 0.0
    }
    fn rigid(
        &self,
        body: &Extent3d,
        budget: &mut Budget,
        stop: &Stop,
    ) -> Result<Option<Affine>, MorphError> {
        Self::rigid(self, body, budget, stop)
    }
}

/// Which faces of the body move.
#[derive(Debug, Clone, Copy)]
pub enum Faces<'a> {
    /// All of them.
    All,
    /// These (an empty list is all of them, as the pin's).
    Only(&'a [FaceId]),
}

/// Why [`morph`] or [`SurfaceMorph::map`] did not finish.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MorphError {
    /// The input or the result is refused.
    Refused(MorphRefusal),
    /// The budget ran out.
    Exhausted {
        /// The budget's limit.
        limit: u64,
    },
    /// The stop flag was set.
    Cancelled,
    /// The method failed on a valid input: a bug.
    Defect(MorphDefect),
}

/// What the morph refuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MorphRefusal {
    /// A reference domain is not finite or has no width.
    DegenerateDomain,
    /// A reference face is not in its body.
    NoFace {
        /// The face.
        face: FaceId,
    },
    /// A face's uv box is unbounded or cannot be enclosed.
    NoDomain {
        /// The face.
        face: FaceId,
    },
    /// The scale is not finite.
    Scale,
    /// The directional projection's `within` is not positive and finite.
    Within,
    /// The aim is not positive and finite.
    Aim,
    /// The body has no faces.
    NoFaces,
    /// A chosen face is not in the body.
    NotOnBody {
        /// The face.
        face: FaceId,
    },
    /// The map has no image of a point of the body.
    Map(MapFault),
    /// A face lies across a plane the map's rate jumps at: it is to be split there first.
    Creased {
        /// The face.
        face: FaceId,
    },
    /// A point or its image is not finite.
    NotFinite,
    /// A reference surface has no normal at the parameter a point reads.
    NoNormal,
    /// A directional projection misses the base surface.
    Miss,
    /// An edge between a chosen face and one not chosen moves more than the aim.
    Tears {
        /// The edge.
        edge: EdgeId,
    },
    /// A face's surface fit does not come within a quarter of the aim on a `65 x 65` grid.
    FaceFit {
        /// The face.
        face: FaceId,
    },
    /// An edge's curve fit does not come within a quarter of the aim at 65 samples.
    EdgeFit {
        /// The edge.
        edge: EdgeId,
    },
    /// A kept pcurve stands farther than the aim from its edge on the new surface.
    Gap {
        /// The face.
        face: FaceId,
        /// The edge.
        edge: EdgeId,
    },
    /// A closed shell turned inside out or collapsed.
    Inverted {
        /// The shell.
        shell: ShellId,
    },
}

impl fmt::Display for MorphRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::DegenerateDomain => "a reference domain is not finite or has no width",
            Self::NoFace { .. } => "a reference face is not in its body",
            Self::NoDomain { .. } => "a face's uv box is unbounded or cannot be enclosed",
            Self::Scale => "the scale is not finite",
            Self::Within => "the directional projection's reach is not positive and finite",
            Self::Aim => "the aim is not positive and finite",
            Self::NoFaces => "the body has no faces",
            Self::NotOnBody { .. } => "a chosen face is not in the body",
            Self::Map(e) => return e.fmt(f),
            Self::Creased { .. } => {
                "a face lies across a plane where the deformation starts or ends: split it there first"
            }
            Self::NotFinite => "a point or its image is not finite",
            Self::NoNormal => "a reference surface has no normal where a point reads it",
            Self::Miss => "a directional projection misses the base surface",
            Self::Tears { .. } => {
                "an edge between a chosen face and one not chosen moves more than the aim"
            }
            Self::FaceFit { .. } => {
                "a face's surface fit does not come within a quarter of the aim"
            }
            Self::EdgeFit { .. } => "an edge's curve fit does not come within a quarter of the aim",
            Self::Gap { .. } => {
                "a kept pcurve stands farther than the aim from its edge on the new surface"
            }
            Self::Inverted { .. } => "a closed shell turned inside out or collapsed",
        })
    }
}

/// A failure inside the method.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MorphDefect {
    /// The base inversion failed inside.
    Search {
        /// What went wrong.
        reason: &'static str,
    },
    /// An interpolation of finite points failed.
    Fit,
    /// The rigid motion was refused by the draft.
    Transform,
    /// A face with an exact image was refused its pcurves.
    Pcurve {
        /// The face.
        face: FaceId,
    },
    /// The draft did not finish.
    Finish(Box<FinishCause>),
}

impl fmt::Display for MorphDefect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Search { reason } => write!(f, "the base inversion failed inside: {reason}"),
            Self::Fit => f.write_str("an interpolation of finite points failed"),
            Self::Transform => f.write_str("the draft refused the rigid motion"),
            Self::Pcurve { face } => write!(f, "{face}: no pcurves on its exact image"),
            Self::Finish(cause) => write!(f, "the draft did not finish: {cause}"),
        }
    }
}

impl MorphError {
    /// The error's kind.
    #[must_use]
    pub const fn kind(&self) -> ErrorKind {
        match self {
            Self::Refused(_) => ErrorKind::Refused,
            Self::Exhausted { .. } => ErrorKind::Exhausted,
            Self::Cancelled => ErrorKind::Cancelled,
            Self::Defect(_) => ErrorKind::Defect,
        }
    }
}

impl From<Exhausted> for MorphError {
    fn from(e: Exhausted) -> Self {
        Self::Exhausted { limit: e.limit }
    }
}

impl From<Stopped> for MorphError {
    fn from(_: Stopped) -> Self {
        Self::Cancelled
    }
}

impl fmt::Display for MorphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(r) => write!(f, "morph refused: {r}"),
            Self::Exhausted { limit } => write!(f, "morph ran out of budget ({limit})"),
            Self::Cancelled => f.write_str("morph cancelled"),
            Self::Defect(d) => write!(f, "morph defect: {d}"),
        }
    }
}

impl std::error::Error for MorphError {}

fn searched(e: SurfaceError) -> MorphError {
    match e {
        SurfaceError::Exhausted(x) => x.into(),
        SurfaceError::Stopped => MorphError::Cancelled,
        SurfaceError::Defect { reason } => MorphError::Defect(MorphDefect::Search { reason }),
        _ => MorphError::Defect(MorphDefect::Search {
            reason: "inversion failed",
        }),
    }
}

fn finite(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

/// `uv` moved by whole periods of `surface` toward `d` (into it where it fits), then
/// clamped into it: a periodic surface's foot may be read in another period than the
/// domain's.
fn into_domain(uv: Point2, surface: &Surface, d: &Extent2d) -> Point2 {
    let sd = surface.domain();
    let (lo, hi) = (d.min(), d.max());
    let shift = |x: f64, period: Option<f64>, lo: f64, hi: f64| {
        let Some(t) = period.filter(|t| *t > 0.0) else {
            return x;
        };
        let up = x + ((lo - x) / t).ceil() * t;
        if up <= hi {
            return up;
        }
        let (a, b) = (up - t, up);
        if (lo - a).abs() <= (b - hi).abs() {
            a
        } else {
            b
        }
    };
    d.clamp_point(Point2::new(
        shift(uv.x, sd.u.period(), lo.x, hi.x),
        shift(uv.y, sd.v.period(), lo.y, hi.y),
    ))
}

/// Two unit vectors across `d` (the pin's `orthonormal_basis`).
fn across(d: Vec3) -> (Vec3, Vec3) {
    let e1 = d.any_perp().as_vec();
    (e1, d.cross(e1))
}

/// `count` parameters evenly over `[a, b]`, the ends exact.
fn uniform(a: f64, b: f64, count: usize) -> Vec<f64> {
    let steps = count.saturating_sub(1).max(1);
    (0..=steps)
        .map(|i| match i {
            0 => a,
            _ if i == steps => b,
            _ => a + (b - a) * (i as f64 / steps as f64),
        })
        .collect()
}

/// [`uniform`] with a place on each of `breaks`, where the source's second derivative jumps (a
/// round surface's quarter arcs meet), and halved towards each, once more for each doubling of
/// `count`: a smooth fit's error falls with the fourth power of the step, but across a break only
/// with the square. `ends`: the ends are breaks too.
fn towards(a: f64, b: f64, count: usize, breaks: &[f64], ends: bool) -> Vec<f64> {
    if breaks.is_empty() && !ends {
        return uniform(a, b, count);
    }
    let steps = count.saturating_sub(1).max(1);
    let halvings = (steps / 4).max(1).ilog2();
    let mut marks = vec![a];
    // One at an end, but for rounding, is the end.
    let edge = CLOSED * (b - a);
    marks.extend(
        breaks
            .iter()
            .copied()
            .filter(|t| *t - a > edge && b - *t > edge),
    );
    marks.push(b);
    let last = marks.len() - 2;
    let mut out = vec![a];
    for (i, w) in marks.windows(2).enumerate() {
        let &[lo, hi] = w else { continue };
        let n = ((steps as f64 * (hi - lo) / (b - a)).round() as usize).max(1);
        let h = (hi - lo) / n as f64;
        let near = |k: u32| h / f64::from(2u32.pow(k));
        let (from, to) = (i > 0 || ends, i < last || ends);
        // One step between two breaks is halved from its middle.
        let first = if n == 1 && from && to { 2 } else { 1 };
        if from {
            out.extend((first..=halvings).rev().map(|k| lo + near(k)));
        }
        if first == 2 && halvings > 0 {
            out.push(f64::midpoint(lo, hi));
        }
        out.extend((1..n).map(|j| lo + h * j as f64));
        if to {
            out.extend((first..=halvings).map(|k| hi - near(k)));
        }
        out.push(hi);
    }
    out
}

/// The midpoints of consecutive parameters.
fn mids(t: &[f64]) -> Vec<f64> {
    t.windows(2)
        .filter_map(|w| Some((*w.first()? + *w.get(1)?) / 2.0))
        .collect()
}

/// A fit, its largest miss at the checks, and whether it is proved within the aim
/// everywhere ([`Fit::Proved`]).
struct Refit<T> {
    fit: T,
    miss: f64,
    proved: bool,
}

/// A fit certificate's answer (the pin's `CertOutcome`).
enum Fit {
    /// Within the aim over every cell or span.
    Proved,
    /// A midpoint is proved past the aim, or a cell is not proved within it at the most
    /// cuts: a finer fit is asked for.
    Refine,
    /// The map or a piece cannot be enclosed.
    Unknown,
}

/// Whether `src` closes on itself smoothly over `dom` along u and along v, read at a few places
/// across: a bore's wall, a ring.
fn closes(src: &Surface, dom: Extent2d) -> [bool; 2] {
    let (lo, hi) = (dom.min(), dom.max());
    let one = |a: Point2, b: Point2, axis: usize| {
        let ([p, q], slopes) = (
            [a, b].map(|uv| src.point(uv)),
            [a, b].map(|uv| {
                let jet = jet1_at(src, uv.x, uv.y)?;
                let d = if axis == 0 { jet.su } else { jet.sv };
                Some(Vec3::new(d.x.mid(), d.y.mid(), d.z.mid()))
            }),
        );
        let [Some(dp), Some(dq)] = slopes else {
            return false;
        };
        let (lp, lq) = (dp.length(), dq.length());
        p.distance(q) <= CLOSED * (1.0 + p.to_vec().length())
            && lp > 0.0
            && (dp - dq).length() <= CLOSED * (lp + lq)
    };
    let across = [0.0, 0.31, 0.5, 0.77, 1.0];
    [
        across.iter().all(|r| {
            let v = lo.y + r * (hi.y - lo.y);
            one(Point2::new(lo.x, v), Point2::new(hi.x, v), 0)
        }),
        across.iter().all(|r| {
            let u = lo.x + r * (hi.x - lo.x);
            one(Point2::new(u, lo.y), Point2::new(u, hi.y), 1)
        }),
    ]
}

/// How near (relative) a surface's or a curve's ends and slopes there are for it to be closed.
const CLOSED: f64 = 1e-9;

/// Steps a closed direction's data runs on past each end: an end condition's trace falls by 0.27 a
/// step, so none is left at the ends themselves and the fit meets itself smoothly.
const RUN_ON: usize = 14;

/// The parameters `ts` run on by [`RUN_ON`] past each end, round the closed direction, with the
/// index of each one's data; `ts` itself where it is not closed.
fn run_on(ts: &[f64], closed: bool) -> (Vec<f64>, Vec<usize>) {
    let n = ts.len();
    let (Some(&a), Some(&b)) = (ts.first(), ts.last()) else {
        return (Vec::new(), Vec::new());
    };
    if !closed || n < 2 {
        return (ts.to_vec(), (0..n).collect());
    }
    let turn = n - 1;
    // Whole turns before the first place, so that the count stays above zero.
    let ahead = RUN_ON.div_ceil(turn);
    (ahead * turn - RUN_ON..=ahead * turn + turn + RUN_ON)
        .map(|i| {
            let (turns, at) = (i / turn, i % turn);
            let past = if i == ahead * turn + turn {
                b
            } else {
                ts.get(at).copied().unwrap_or(a) + (turns as f64 - ahead as f64) * (b - a)
            };
            (past, at)
        })
        .unzip()
}

/// The bicubic net through the points `pts` (by `u`, then `v`) at `ts`, smooth across the ends of
/// each direction that is `closed`; `even`: the parameters are uniform.
fn closed_net(
    pts: &[[f64; 3]],
    ts: [&[f64]; 2],
    closed: [bool; 2],
    even: bool,
) -> Option<scx_nurbs_surface::NurbsSurface<3>> {
    let [(us, iu), (vs, iv)] = [run_on(ts[0], closed[0]), run_on(ts[1], closed[1])];
    let wide = ts[1].len();
    let data = iu
        .iter()
        .flat_map(|i| iv.iter().map(move |j| pts.get(i * wide + j).copied()))
        .collect::<Option<Vec<_>>>()?;
    let net = Net::new(us.len(), vs.len(), data).ok()?;
    if closed == [false; 2] && even {
        return scx_nurbs_surface::fit::interpolate(&net, &us, &vs, (3, 3)).ok();
    }
    // The parameters themselves for knots, all but the second and the last but one: the domain's
    // ends are knots, and cutting there leaves no sliver.
    let knots = |t: &[f64]| {
        let n = t.len();
        let mut k = vec![*t.first()?; 4];
        k.extend_from_slice(t.get(2..n - 2)?);
        k.extend([*t.last()?; 4]);
        scx_nurbs::KnotVector::new(3, k).ok()
    };
    let fit =
        scx_nurbs_surface::fit::interpolate_on(&net, &knots(&us)?, &knots(&vs)?, &us, &vs).ok()?;
    if closed == [false; 2] {
        return Some(fit);
    }
    let ends = |t: &[f64]| Some((*t.first()?, *t.last()?));
    let ((u0, u1), (v0, v1)) = (ends(ts[0])?, ends(ts[1])?);
    let over = Extent2d::from_corners(Point2::new(u0, v0), Point2::new(u1, v1))?;
    fit.restrict(&over).ok()
}

/// The pin's `refit_surface`, checked at the grid's midpoints, then certified
/// ([`certify_surface`], refined both ways while it asks and the grid can grow): the
/// surface, or `None` where 65 samples a side do not come within `aim` at the checks. A
/// fit the certificate cannot prove is the last one the checks passed, unproved.
fn refit_surface(
    src: &Surface,
    dom: Extent2d,
    map: &impl Moves,
    aim: f64,
    budget: &mut Budget,
    stop: &Stop,
) -> Result<Option<Refit<Surface>>, MorphError> {
    let (lo, hi) = (dom.min(), dom.max());
    let (mut nu, mut nv) = (5, 5);
    let closed = if map.keeps_closure() {
        closes(src, dom)
    } else {
        [false; 2]
    };
    let breaks = [
        (scx_nurbs_surface::ParamAxis::U, lo.x, hi.x),
        (scx_nurbs_surface::ParamAxis::V, lo.y, hi.y),
    ]
    .map(|(axis, a, b)| {
        if map.keeps_closure() && !matches!(src, Surface::Nurbs(_)) {
            src.piece_breaks(axis, a, b).unwrap_or_default()
        } else {
            Vec::new()
        }
    });
    let even = breaks.iter().all(Vec::is_empty);
    let mut near = None;
    let mut passed = None;
    let grow = |n: usize, r: bool| {
        if r {
            ((n - 1) * 2 + 1).min(map.most_samples())
        } else {
            n
        }
    };
    loop {
        stop.check()?;
        let places = |a, b, n, breaks: &[f64], closed: bool| {
            towards(a, b, n, breaks, closed && !breaks.is_empty())
        };
        let us = places(lo.x, hi.x, nu, &breaks[0], closed[0]);
        let vs = places(lo.y, hi.y, nv, &breaks[1], closed[1]);
        let mut pts = Vec::with_capacity(us.len() * vs.len());
        // A closed direction's last points are its first ones, so the net closes exactly.
        let around = |i: usize, n: usize, closed: bool| if closed && i + 1 == n { 0 } else { i };
        for i in 0..us.len() {
            for j in 0..vs.len() {
                let (Some(&u), Some(&v)) = (
                    us.get(around(i, us.len(), closed[0])),
                    vs.get(around(j, vs.len(), closed[1])),
                ) else {
                    return Err(MorphError::Defect(MorphDefect::Fit));
                };
                let p = src.point(Point2::new(u, v));
                pts.push(
                    map.map_near(p, &mut near, budget, stop)?
                        .to_vec()
                        .to_array(),
                );
            }
        }
        let fit = closed_net(&pts, [&us, &vs], closed, even)
            .ok_or(MorphError::Defect(MorphDefect::Fit))?;
        let fit = Surface::Nurbs(Arc::new(fit).with_smooth_periods());
        let mut miss = |u: f64, v: f64, worst: &mut f64| -> Result<bool, MorphError> {
            let uv = Point2::new(u, v);
            let want = map.map_near(src.point(uv), &mut near, budget, stop)?;
            let e = fit.point(uv).distance(want);
            *worst = worst.max(e);
            Ok(e > aim)
        };
        let (mu, mv) = (mids(&us), mids(&vs));
        let (mut ru, mut rv, mut worst) = (false, false, 0.0f64);
        for &u in &mu {
            for &v in &vs {
                ru |= miss(u, v, &mut worst)?;
            }
            for &v in &mv {
                if miss(u, v, &mut worst)? {
                    ru = true;
                    rv = true;
                }
            }
        }
        for &u in &us {
            for &v in &mv {
                rv |= miss(u, v, &mut worst)?;
            }
        }
        if !ru && !rv {
            let (gu, gv) = (grow(nu, true), grow(nv, true));
            match certify_surface(src, &fit, (&us, &vs), map, aim, budget, stop)? {
                Fit::Proved => {
                    return Ok(Some(Refit {
                        fit,
                        miss: worst,
                        proved: true,
                    }));
                }
                Fit::Refine if (gu, gv) != (nu, nv) => {
                    passed = Some((fit, worst));
                    (nu, nv) = (gu, gv);
                    continue;
                }
                Fit::Refine | Fit::Unknown => {
                    return Ok(Some(Refit {
                        fit,
                        miss: worst,
                        proved: false,
                    }));
                }
            }
        }
        let (gu, gv) = (grow(nu, ru), grow(nv, rv));
        if (gu, gv) == (nu, nv) {
            return Ok(passed.map(|(fit, miss)| Refit {
                fit,
                miss,
                proved: false,
            }));
        }
        (nu, nv) = (gu, gv);
    }
}

/// The pin's `certify_surface_fit`: `|fit(u, v) - M(src(u, v))|` within `aim` over every
/// cell of the grid `us x vs`, in mean-value form about each cell's middle,
///
/// `fit - M(src) ∈ e_m + (fit_u - J src_u) du + (fit_v - J src_v) dv + slack`,
///
/// `e_m` the error at the middle (the map enclosed there), `J` and the slack the map's
/// Jacobian over the cell's box of points; a cell not proved is cut in four, at most
/// [`CERT_DEPTH`] times and [`CERT_CELLS`] cells. Where the map cannot be enclosed at a
/// middle the fit is [`Fit::Unknown`] at once (the pin cuts the cell and tries its
/// quarters' middles, whose feet then lie on the same unproved boundary). A cell whose
/// Jacobian is still not proved at the depth cap is [`Fit::Unknown`] too, where the pin
/// refines the grid: the grids double, so that cell is a cell of every finer grid at one
/// depth less, and its box and enclosure are the same.
fn certify_surface(
    src: &Surface,
    fit: &Surface,
    (us, vs): (&[f64], &[f64]),
    map: &impl Moves,
    aim: f64,
    budget: &mut Budget,
    stop: &Stop,
) -> Result<Fit, MorphError> {
    let smooth = once_smooth(src);
    let mut work = VecDeque::new();
    for u in us.windows(2) {
        for v in vs.windows(2) {
            if let ([a, b], [c, d]) = (u, v) {
                work.push_back(([*a, *b, *c, *d], 0, None::<Sole>));
            }
        }
    }
    let mut seen = 0;
    while let Some(([ua, ub, va, vb], depth, mut sole)) = work.pop_front() {
        seen += 1;
        if seen > CERT_CELLS {
            return Ok(Fit::Refine);
        }
        let (um, vm) = ((ua + ub) / 2.0, (va + vb) / 2.0);
        let (Some(o), Some(f)) = (jet1_at(src, um, vm), jet1_at(fit, um, vm)) else {
            return Ok(Fit::Unknown);
        };
        let Some(m) = map.enclose_point(o.p, sole, budget, stop)? else {
            return Ok(Fit::Unknown);
        };
        let err = f.p - m;
        if err.norm().lo > aim {
            return Ok(Fit::Refine);
        }
        let cell = Extent2d::from_corners(Point2::new(ua, va), Point2::new(ub, vb));
        if smooth
            && let Some(cell) = cell
            && taylor_bound(
                src,
                fit,
                map,
                cell,
                (um, vm),
                (err, o.p, o.su, o.sv, f.su, f.sv),
            )
            .is_some_and(|b| b <= aim)
        {
            continue;
        }
        let (Some(oc), Some(fc)) = (
            cell.and_then(|c| src.jet1_over(c)),
            cell.and_then(|c| fit.jet1_over(c)),
        ) else {
            return Ok(Fit::Unknown);
        };
        let Some(bound) = mean_value(map.enclose_jet(oc.p, &mut sole, budget, stop)?, |j| {
            let du = Ivl::new(ua, ub) - Ivl::from(um);
            let dv = Ivl::new(va, vb) - Ivl::from(vm);
            let e = err + (fc.su - j.times(oc.su)) * du + (fc.sv - j.times(oc.sv)) * dv + j.slack;
            e.norm().hi
        }) else {
            return Ok(Fit::Unknown);
        };
        if bound <= aim {
            continue;
        }
        let unproved = bound == f64::INFINITY;
        if depth >= CERT_DEPTH {
            return Ok(if unproved { Fit::Unknown } else { Fit::Refine });
        }
        for (a, b) in [(ua, um), (um, ub)] {
            for (c, d) in [(va, vm), (vm, vb)] {
                cut(&mut work, ([a, b, c, d], depth + 1, sole), unproved);
            }
        }
    }
    Ok(Fit::Proved)
}

/// Whether `s` is once continuously differentiable all over: every kind but a NURBS surface with
/// a knot as often as its degree, and a procedural surface, which does not say.
fn once_smooth(s: &Surface) -> bool {
    match s {
        Surface::Nurbs(n) => [
            scx_nurbs_surface::ParamAxis::U,
            scx_nurbs_surface::ParamAxis::V,
        ]
        .into_iter()
        .all(|axis| {
            let (knots, degree) = (n.knots(axis), n.degree(axis));
            let (Some(&lo), Some(&hi)) = (knots.first(), knots.last()) else {
                return false;
            };
            // No interior knot fills a window of `degree`.
            knots
                .windows(degree.max(1))
                .all(|w| match (w.first(), w.last()) {
                    (Some(&a), Some(&b)) => a < b || a <= lo || b >= hi,
                    _ => false,
                })
                && degree > 1
        }),
        Surface::Procedural(_) => false,
        _ => true,
    }
}

/// The second-order bound of a cell's fit error, where the map gives second derivatives over it:
///
/// `e(m) + e_u(m) du + e_v(m) dv + (e_uu du^2 + 2 e_uv du dv + e_vv dv^2) / 2`
///
/// with the second partials of `e = fit - M(src)` enclosed over the cell. Its excess shrinks with
/// the cube of the cell where [`certify_surface`]'s first-order bound shrinks with the square.
#[allow(clippy::many_single_char_names)]
fn taylor_bound(
    src: &Surface,
    fit: &Surface,
    map: &impl Moves,
    cell: Extent2d,
    (um, vm): (f64, f64),
    (err, at, ou, ov, fu, fv): (V, V, V, V, V, V),
) -> Option<f64> {
    let (jm, _) = map.second(at)?;
    let (oc, fc): (Jet, Jet) = (src.jet_over(cell)?, fit.jet_over(cell)?);
    let (j, h) = map.second(oc.p)?;
    let times = |[a, b, c]: &[V; 3], w: V| Vec3::new(a.dot(w), b.dot(w), c.dot(w));
    let bend = |a: V, b: V| {
        let [x, y, z] = h.each_ref().map(|m| a.dot(times(m, b)));
        Vec3::new(x, y, z)
    };
    let uu = fc.suu - (bend(oc.su, oc.su) + times(&j, oc.suu));
    let uv = fc.suv - (bend(oc.su, oc.sv) + times(&j, oc.suv));
    let vv = fc.svv - (bend(oc.sv, oc.sv) + times(&j, oc.svv));
    let (lo, hi) = (cell.min(), cell.max());
    let du = Ivl::new(lo.x, hi.x) - Ivl::from(um);
    let dv = Ivl::new(lo.y, hi.y) - Ivl::from(vm);
    let half = Ivl::from(0.5);
    let e = err
        + (fu - times(&jm, ou)) * du
        + (fv - times(&jm, ov)) * dv
        + uu * (half * du.square())
        + uv * (du * dv)
        + vv * (half * dv.square());
    let bound = e.norm().hi;
    bound.is_finite().then_some(bound)
}

/// The pin's `certify_curve_fit`: [`certify_surface`] over the spans of `ts`, each cut in
/// two where not proved, at most [`CERT_SPANS`] spans.
fn certify_curve(
    src: &Curve,
    fit: &Curve,
    ts: &[f64],
    map: &impl Moves,
    aim: f64,
    budget: &mut Budget,
    stop: &Stop,
) -> Result<Fit, MorphError> {
    let mut work: VecDeque<_> = ts
        .windows(2)
        .filter_map(|w| match w {
            [a, b] => Some((*a, *b, 0, None::<Sole>)),
            _ => None,
        })
        .collect();
    let mut seen = 0;
    while let Some((a, b, depth, mut sole)) = work.pop_front() {
        seen += 1;
        if seen > CERT_SPANS {
            return Ok(Fit::Refine);
        }
        let m = (a + b) / 2.0;
        let at = |c: &Curve| c.point_over(Ivl::from(m)).to_vec();
        let Some(phi) = map.enclose_point(at(src), sole, budget, stop)? else {
            return Ok(Fit::Unknown);
        };
        let err = at(fit) - phi;
        if err.norm().lo > aim {
            return Ok(Fit::Refine);
        }
        let (o, f) = (src.enclose_jet_over(a, b), fit.enclose_jet_over(a, b));
        let Some(bound) = mean_value(
            map.enclose_jet(o.point.to_vec(), &mut sole, budget, stop)?,
            |j| {
                let [od] = o.d;
                let [fd] = f.d;
                let e = err + (fd - j.times(od)) * (Ivl::new(a, b) - Ivl::from(m)) + j.slack;
                e.norm().hi
            },
        ) else {
            return Ok(Fit::Unknown);
        };
        if bound <= aim {
            continue;
        }
        let unproved = bound == f64::INFINITY;
        if depth >= CERT_DEPTH {
            return Ok(if unproved { Fit::Unknown } else { Fit::Refine });
        }
        cut(&mut work, (a, m, depth + 1, sole), unproved);
        cut(&mut work, (m, b, depth + 1, sole), unproved);
    }
    Ok(Fit::Proved)
}

/// Queues a piece of a cell or span not proved: breadth first where its bound was finite (a
/// midpoint that misses, which refines the grid, is met early), depth first where the map's
/// Jacobian was not proved over it, so a box that no cut proves reaches the depth cap after
/// a few pieces instead of after every shallower one.
fn cut<T>(work: &mut VecDeque<T>, piece: T, unproved: bool) {
    if unproved {
        work.push_front(piece);
    } else {
        work.push_back(piece);
    }
}

/// A mean-value bound from the map's Jacobian over a box, by `bound`: infinite where the
/// Jacobian is not proved over the box (a smaller one may be), `None` where no cut will
/// prove it ([`Lack::Rim`]).
fn mean_value(j: Result<Jacobian, Lack>, bound: impl FnOnce(&Jacobian) -> f64) -> Option<f64> {
    match j {
        Ok(j) => Some(bound(&j)),
        Err(Lack::Unproved) => Some(f64::INFINITY),
        Err(Lack::Rim) => None,
    }
}

/// The pin's `check_boundary_edge_fixed`: whether `|M(C(t)) - C(t)|` is proved within
/// `aim` over `over` (the same mean-value form, `J - I` for `J`), `Some(false)` where it is
/// proved past it at a span's middle, `None` where it is not decided.
fn certify_kept(
    curve: &Curve,
    over: Extent1d,
    map: &impl Moves,
    aim: f64,
    budget: &mut Budget,
    stop: &Stop,
) -> Result<Option<bool>, MorphError> {
    let mut work = VecDeque::from([(over.min(), over.max(), 0, None::<Sole>)]);
    let mut seen = 0;
    while let Some((a, b, depth, mut sole)) = work.pop_front() {
        seen += 1;
        if seen > CERT_SPANS {
            return Ok(None);
        }
        let m = (a + b) / 2.0;
        let pm = curve.point_over(Ivl::from(m)).to_vec();
        let Some(q) = map.enclose_point(pm, sole, budget, stop)? else {
            return Ok(None);
        };
        let moved = q - pm;
        if moved.norm().lo > aim {
            return Ok(Some(false));
        }
        let c = curve.enclose_jet_over(a, b);
        let Some(bound) = mean_value(
            map.enclose_jet(c.point.to_vec(), &mut sole, budget, stop)?,
            |j| {
                let [cd] = c.d;
                let e = moved + (j.times(cd) - cd) * (Ivl::new(a, b) - Ivl::from(m)) + j.slack;
                e.norm().hi
            },
        ) else {
            return Ok(None);
        };
        if bound <= aim {
            continue;
        }
        if depth >= CERT_DEPTH {
            return Ok(None);
        }
        let unproved = bound == f64::INFINITY;
        cut(&mut work, (a, m, depth + 1, sole), unproved);
        cut(&mut work, (m, b, depth + 1, sole), unproved);
    }
    Ok(Some(true))
}

/// The pin's `refit_curve`, its ends `ends`, checked at the spans' midpoints, then
/// certified ([`certify_curve`]) as [`refit_surface`]: the curve, or `None` where 65
/// samples do not come within `aim` at the checks.
fn refit_curve(
    src: &Curve,
    over: Extent1d,
    ends: [Point3; 2],
    map: &impl Moves,
    aim: f64,
    budget: &mut Budget,
    stop: &Stop,
) -> Result<Option<Refit<Curve>>, MorphError> {
    let mut n = 9;
    // A ring's image is a ring: its end meets its start smoothly.
    let closed = map.keeps_closure()
        && ends[0] == ends[1]
        && src
            .tangent_dir(over.min(), Approach::Above)
            .zip(src.tangent_dir(over.max(), Approach::Below))
            .is_some_and(|(a, b)| (a.as_vec() - b.as_vec()).length() <= CLOSED);
    let breaks = if map.keeps_closure() && !matches!(src, Curve::Nurbs(_)) {
        src.hull_breaks(over.min(), over.max()).unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut near = None;
    let mut passed = None;
    loop {
        stop.check()?;
        let ts = towards(
            over.min(),
            over.max(),
            n,
            &breaks,
            closed && !breaks.is_empty(),
        );
        let mut pts = Vec::with_capacity(ts.len());
        for (i, &t) in ts.iter().enumerate() {
            let p = match i {
                0 => ends[0],
                _ if i + 1 == ts.len() => ends[1],
                _ => map.map_near(src.point(t), &mut near, budget, stop)?,
            };
            pts.push(p.to_vec().to_array());
        }
        let fit = if closed {
            scx_nurbs::fit::interpolate_closed(&pts, &ts, 3, None, 2)
        } else {
            scx_nurbs::fit::interpolate(&pts, &ts, 3, &End::Point, &End::Point)
        };
        let fit = fit
            .ok()
            .and_then(|s| s.into_curve().ok())
            .ok_or(MorphError::Defect(MorphDefect::Fit))?;
        let fit = Curve::Nurbs(Arc::new(fit));
        let mut worst = 0.0f64;
        let mut refine = false;
        for t in mids(&ts) {
            let want = map.map_near(src.point(t), &mut near, budget, stop)?;
            let e = fit.point(t).distance(want);
            worst = worst.max(e);
            refine |= e > aim;
        }
        if !refine {
            match certify_curve(src, &fit, &ts, map, aim, budget, stop)? {
                Fit::Proved => {
                    return Ok(Some(Refit {
                        fit,
                        miss: worst,
                        proved: true,
                    }));
                }
                Fit::Refine if n < map.most_samples() => passed = Some((fit, worst)),
                Fit::Refine | Fit::Unknown => {
                    return Ok(Some(Refit {
                        fit,
                        miss: worst,
                        proved: false,
                    }));
                }
            }
        } else if n >= map.most_samples() {
            return Ok(passed.map(|(fit, miss)| Refit {
                fit,
                miss,
                proved: false,
            }));
        }
        n = ((n - 1) * 2 + 1).min(map.most_samples());
    }
}

/// By how much `fit`'s miss of `src`'s image passes `known`: read at [`PEAK_STEPS`] places in each
/// knot span and widened by [`PEAK_MARGIN`], as the end spans' error peaks off their middle,
/// where the fit is checked. Sampled, like the miss it corrects.
fn peak_past(
    src: &Curve,
    over: Extent1d,
    (fit, knots): (&Curve, &[f64]),
    known: f64,
    map: &impl Moves,
    budget: &mut Budget,
    stop: &Stop,
) -> Result<f64, MorphError> {
    let mut knots: Vec<f64> = knots
        .iter()
        .copied()
        .filter(|t| over.min() <= *t && *t <= over.max())
        .collect();
    knots.dedup();
    let (mut near, mut worst) = (None, 0.0f64);
    for w in knots.windows(2) {
        let [a, b] = w else { continue };
        stop.check()?;
        for k in 1..PEAK_STEPS {
            let t = a + (b - a) * f64::from(k) / f64::from(PEAK_STEPS);
            let want = map.map_near(src.point(t), &mut near, budget, stop)?;
            worst = worst.max(fit.point(t).distance(want));
        }
    }
    Ok((worst * PEAK_MARGIN - known).max(0.0))
}

/// Steps [`peak_past`] reads a knot span in. The first and last spans take in two of the fit's
/// points' steps, so their error may peak twice: between two of 32 places such a peak falls by 0.5%
/// at most, well inside [`PEAK_MARGIN`].
const PEAK_STEPS: u32 = 32;
/// What [`peak_past`] widens a read peak by.
const PEAK_MARGIN: f64 = 1.05;

/// A record of `mm` certified by interval enclosure (the pcurve gap proved within it on a
/// fit proved within its aim), joined with the basis of the bound it grew from.
fn certified(mm: f64, from: Option<Basis>) -> Result<Arc<Recorded>, MorphError> {
    let bound = Length::from_mm(mm);
    let acc = Accuracy::new(bound).ok_or(MorphError::Refused(MorphRefusal::NotFinite))?;
    let basis = Basis::Certified(Cert {
        claim: Claim::PcurveOnSurface,
        bound,
        method: Method::Interval,
        reads: Reads::NONE,
    });
    Ok(Arc::new(Recorded {
        acc,
        basis: from.map_or(basis, |b| basis.join(b)),
    }))
}

/// What [`gap_within`] proved of a pcurve's gap.
enum Gap {
    /// Within this many millimetres.
    Within(f64),
    /// Past the last allowance.
    Past,
    /// Neither.
    Undecided,
}

/// The gap of `pc` lifted onto `s` from `c` over `over`, proved by [`pcurve_edge_gap`]
/// against each allowance in turn: [`Gap::Within`] where proved within one (the first
/// allowance itself, else the bracket's upper end).
fn gap_within(
    s: &Surface,
    pc: &Curve2,
    c: &Curve,
    over: Extent1d,
    allowances: &[f64],
    budget: &mut Budget,
    stop: &Stop,
) -> Result<Gap, MorphError> {
    let mut past = false;
    for (k, &allowance) in allowances.iter().enumerate() {
        match pcurve_edge_gap(s, pc, c, &over, Aim::Against(allowance), budget, stop) {
            Ok(b) => match b.exceeds(allowance) {
                Some(false) => return Ok(Gap::Within(if k == 0 { allowance } else { b.upper() })),
                Some(true) => past = true,
                None => past = false,
            },
            Err(GapError::Undecided {
                why: Short::Exhausted(e),
                ..
            }) => return Err(e.into()),
            Err(GapError::Undecided {
                why: Short::Stopped,
                ..
            }) => return Err(MorphError::Cancelled),
            Err(_) => past = false,
        }
    }
    Ok(if past { Gap::Past } else { Gap::Undecided })
}

/// A Sampled record of `mm` owing [`Owed::MorphFit`].
fn sampled(mm: f64) -> Result<Arc<Recorded>, MorphError> {
    let acc =
        Accuracy::new(Length::from_mm(mm)).ok_or(MorphError::Refused(MorphRefusal::NotFinite))?;
    Ok(Arc::new(Recorded {
        acc,
        basis: Basis::Sampled {
            owed: Owed::MorphFit,
        },
    }))
}

fn finished(draft: scx_brep::Draft, cx: &Cx<'_>, used: u64) -> Result<Done<NoItems>, MorphError> {
    let (out, changes) = draft.finish(cx.doc).map_err(|u| match u.cause {
        FinishCause::Orientation(c) => {
            MorphError::Refused(MorphRefusal::Inverted { shell: c.shell() })
        }
        cause => MorphError::Defect(MorphDefect::Finish(Box::new(cause))),
    })?;
    Ok(Done::new(out, changes, Report::empty(used)))
}

/// `body` moved by `map` (module docs), only `faces` where not all, each fit within a
/// quarter of `aim` at its checks, in `body.edit()`; the topology and ids are kept.
///
/// One unit of `cx`'s budget per mapped point, beside the base inversion's own; the stop
/// flag is polled per fit round.
///
/// # Errors
///
/// [`MorphError::Refused`] for an aim not positive and finite, a body with no faces, a
/// chosen face not in the body, a point the map refuses, a shared edge that tears, a fit
/// not within the aim, a pcurve gap past the aim, or a closed shell turned inside out;
/// [`MorphError::Exhausted`], [`MorphError::Cancelled`]; [`MorphError::Defect`].
pub fn morph(
    body: &Brep,
    map: &SurfaceMorph,
    faces: Faces<'_>,
    aim: Length,
    cx: &mut Cx<'_>,
) -> Result<Done<NoItems>, MorphError> {
    moved(
        body,
        map,
        faces,
        aim,
        false,
        &scx_algo::executor::Serial,
        cx,
    )
}

/// [`morph`] by any map ([`Moves`]); `exact` takes the map's exact images of faces and edges.
/// The chosen faces are fitted by `executor`, each on its own; the body is the same whatever
/// it runs them on.
pub(crate) fn moved(
    body: &Brep,
    map: &(impl Moves + Sync),
    faces: Faces<'_>,
    aim: Length,
    exact: bool,
    executor: &dyn scx_algo::executor::Executor,
    cx: &mut Cx<'_>,
) -> Result<Done<NoItems>, MorphError> {
    let refused = MorphError::Refused;
    let aim = aim.mm();
    if !(aim > 0.0 && aim.is_finite()) {
        return Err(refused(MorphRefusal::Aim));
    }
    let mut budget = cx.budget();
    if body.faces().len() == 0 {
        return Err(refused(MorphRefusal::NoFaces));
    }
    let mut chosen = vec![false; body.face_slots()];
    let list = match faces {
        Faces::Only(list) if !list.is_empty() => list,
        _ => &[][..],
    };
    for &face in list {
        if body.face(face).is_none() {
            return Err(refused(MorphRefusal::NotOnBody { face }));
        }
        if let Some(c) = chosen.get_mut(face.index()) {
            *c = true;
        }
    }
    if list.is_empty() {
        for f in body.faces() {
            if let Some(c) = chosen.get_mut(f.id().index()) {
                *c = true;
            }
        }
    }
    let is_chosen = |f: FaceId| chosen.get(f.index()).copied().unwrap_or(false);
    let partial = body.faces().any(|f| !is_chosen(f.id()));

    if map.still() {
        return finished(body.edit(), cx, budget.used());
    }
    if let Some(b) = body.bounding_box().and_then(|b| unpadded(body, b))
        && let Some(a) = map.rigid(&b, &mut budget, cx.stop)?
        && (!partial || a == Affine::IDENTITY)
    {
        let mut draft = body.edit();
        draft
            .transform(&a, cx.doc)
            .map_err(|_| MorphError::Defect(MorphDefect::Transform))?;
        return finished(draft, cx, budget.used());
    }

    // Edges of chosen faces and of the others; vertices on the others' edges stay.
    let (ne, nv) = (body.edge_slots(), body.vertex_slots());
    let (mut on_chosen, mut on_other) = (vec![false; ne], vec![false; ne]);
    for f in body.faces() {
        let mark = if is_chosen(f.id()) {
            &mut on_chosen
        } else {
            &mut on_other
        };
        for u in f.uses() {
            if let Some(m) = mark.get_mut(u.edge().id().index()) {
                *m = true;
            }
        }
    }
    let at = |v: &[bool], i: usize| v.get(i).copied().unwrap_or(false);
    let mut pinned = vec![false; nv];
    for e in body.edges() {
        if at(&on_other, e.id().index()) {
            for v in e.geometry().ends {
                if let Some(p) = pinned.get_mut(v.index()) {
                    *p = true;
                }
            }
        }
    }

    // A shared edge must stay within the aim; its motion is its miss, proved within the aim
    // where `proved` says so.
    let mut miss = vec![0.0f64; ne];
    let mut proved = vec![false; ne];
    if partial {
        for e in body.edges() {
            let i = e.id().index();
            if !(at(&on_chosen, i) && at(&on_other, i)) {
                continue;
            }
            cx.stop.check()?;
            if let EdgeShape::Curve { curve, interval } = &e.geometry().shape {
                let mut near = None;
                for t in uniform(interval.min(), interval.max(), GAP_SAMPLES) {
                    let p = curve.point(t);
                    let d = map
                        .map_near(p, &mut near, &mut budget, cx.stop)?
                        .distance(p);
                    if d > aim {
                        return Err(refused(MorphRefusal::Tears { edge: e.id() }));
                    }
                    if let Some(m) = miss.get_mut(i) {
                        *m = m.max(d);
                    }
                }
                match certify_kept(curve, *interval, map, aim, &mut budget, cx.stop)? {
                    Some(false) => return Err(refused(MorphRefusal::Tears { edge: e.id() })),
                    Some(true) => {
                        if let Some(p) = proved.get_mut(i) {
                            *p = true;
                        }
                    }
                    None => {}
                }
            }
        }
    }
    let moves = |i: usize| !partial || (at(&on_chosen, i) && !at(&on_other, i));
    let fit_aim = aim / 4.0;

    let zone = cx.doc.resolution().zone().mm();
    let mut points: Vec<Option<Point3>> = vec![None; nv];
    for v in body.vertices() {
        let i = v.id().index();
        if partial && at(&pinned, i) {
            continue;
        }
        let on_moved = !partial
            || body
                .edges()
                .any(|e| moves(e.id().index()) && e.geometry().ends.contains(&v.id()));
        if !on_moved {
            continue;
        }
        let p = map.map_near(v.point(), &mut None, &mut budget, cx.stop)?;
        if let Some(slot) = points.get_mut(i) {
            *slot = Some(p);
        }
    }
    let point_of = |v: VertexId| {
        points
            .get(v.index())
            .copied()
            .flatten()
            .or_else(|| body.vertex(v).map(scx_brep::Vertex::point))
    };

    let mut surfaces: Vec<(FaceId, Refit<Surface>)> = Vec::new();
    // Faces with an exact image in its own uv: their pcurves are written again.
    let mut remade: Vec<(FaceId, Surface)> = Vec::new();
    // The similarity an edge moves by, from a face it bounds.
    let mut motions: Vec<Option<Affine>> = vec![None; ne];
    // Each chosen face is fitted on its own, by the executor, with a budget of what is left;
    // the results are taken in face order, so every executor gives the same body.
    let left = budget.remaining();
    let one = |f: scx_brep::Face<'_>| -> Result<(Image, u64), MorphError> {
        let mut budget = Budget::new(left);
        let image = face_image(f, map, exact, zone, fit_aim, &mut budget, cx.stop)?;
        Ok((image, budget.used()))
    };
    let chosen_faces: Vec<_> = body.faces().filter(|f| is_chosen(f.id())).collect();
    let images = scx_algo::executor::map(executor, chosen_faces.len(), |i| {
        chosen_faces.get(i).map(|&f| one(f))
    })
    .ok_or(MorphError::Defect(MorphDefect::Fit))?;
    for (f, image) in chosen_faces.iter().zip(images) {
        let (image, used) = image.ok_or(MorphError::Defect(MorphDefect::Fit))??;
        budget.charge(used)?;
        let id = f.id();
        match image {
            Image::Fitted(s) => surfaces.push((id, s)),
            Image::Exact {
                surface,
                same_uv,
                motion,
            } => {
                if motion.is_some() {
                    for u in f.uses() {
                        if let Some(m) = motions.get_mut(u.edge().id().index()) {
                            *m = motion;
                        }
                    }
                }
                if same_uv {
                    surfaces.push((
                        id,
                        Refit {
                            fit: surface,
                            miss: 0.0,
                            proved: true,
                        },
                    ));
                } else {
                    remade.push((id, surface));
                }
            }
        }
    }
    let mut curves: Vec<Option<Curve>> = vec![None; ne];
    // Each moved edge is fitted on its own, by the executor, as the faces were.
    let left = budget.remaining();
    let fit_edge = |e: scx_brep::Edge<'_>| -> Result<(Option<EdgeImage>, u64), MorphError> {
        let i = e.id().index();
        if !moves(i) {
            return Ok((None, 0));
        }
        let g = e.geometry();
        let EdgeShape::Curve { curve, interval } = &g.shape else {
            return Ok((None, 0));
        };
        if exact {
            let own = || {
                let margin = g.accuracy.as_ref().map_or(0.0, |r| r.acc.length().mm()) + zone;
                map.similarity_over(&less(e.bounding_box()?, margin))
            };
            if let Some(a) = motions.get(i).copied().flatten().or_else(own)
                && let Ok((c, shift)) = curve.transformed(&a)
                && shift == scx_curve::ParamShift::NONE
            {
                return Ok((Some(EdgeImage::Moved(c)), 0));
            }
        }
        let [a, b] = g.ends;
        let ends = [point_of(a), point_of(b)];
        let [Some(a), Some(b)] = ends else {
            return Err(MorphError::Defect(MorphDefect::Fit));
        };
        let mut budget = Budget::new(left);
        let c = refit_curve(curve, *interval, [a, b], map, fit_aim, &mut budget, cx.stop)?
            .ok_or_else(|| refused(MorphRefusal::EdgeFit { edge: e.id() }))?;
        Ok((Some(EdgeImage::Fitted(c)), budget.used()))
    };
    let all_edges: Vec<_> = body.edges().collect();
    let fitted = scx_algo::executor::map(executor, all_edges.len(), |k| {
        all_edges.get(k).map(|&e| fit_edge(e))
    })
    .ok_or(MorphError::Defect(MorphDefect::Fit))?;
    for (e, fitted) in all_edges.iter().zip(fitted) {
        let (image, used) = fitted.ok_or(MorphError::Defect(MorphDefect::Fit))??;
        budget.charge(used)?;
        let i = e.id().index();
        match image {
            None => {}
            Some(EdgeImage::Moved(c)) => {
                if let (Some(slot), Some(p)) = (curves.get_mut(i), proved.get_mut(i)) {
                    *slot = Some(c);
                    *p = true;
                }
            }
            Some(EdgeImage::Fitted(c)) => {
                if let (Some(slot), Some(mm), Some(p)) =
                    (curves.get_mut(i), miss.get_mut(i), proved.get_mut(i))
                {
                    *slot = Some(c.fit);
                    *mm = c.miss;
                    *p = c.proved;
                }
            }
        }
    }

    // The gaps of the chosen faces' kept pcurves on the new surfaces, each face's read on its
    // own by the executor: its uses' bounds, and for each use its edge, how far the edge may
    // reach and whether that is certified.
    let mut bounds: Vec<(FaceId, Vec<Option<Arc<Recorded>>>)> = Vec::new();
    let mut reach = vec![0.0f64; ne];
    // Whether every use of an edge is certified.
    let mut sure = vec![true; ne];
    let left = budget.remaining();
    #[allow(clippy::type_complexity)]
    let gaps_of =
        |id: &FaceId,
         fit: &Refit<Surface>|
         -> Result<(Vec<Option<Arc<Recorded>>>, Vec<(usize, f64, bool)>, u64), MorphError> {
            let mut budget = Budget::new(left);
            let mut marks = Vec::new();
            let (s, sm) = (&fit.fit, fit.miss);
            let Some(f) = body.face(*id) else {
                return Ok((Vec::new(), Vec::new(), 0));
            };
            let mut b = Vec::new();
            for u in f.uses() {
                let edge = u.edge();
                let i = edge.id().index();
                let old = u
                    .record()
                    .bound
                    .as_ref()
                    .map_or(zone, |r| r.acc.length().mm().max(zone));
                let em = miss.get(i).copied().unwrap_or(0.0);
                let curve = curves.get(i).and_then(Option::as_ref);
                let gap_refused = || {
                    refused(MorphRefusal::Gap {
                        face: *id,
                        edge: edge.id(),
                    })
                };
                let (gap, pcurve) = match (&u.record().geom, &edge.geometry().shape) {
                    (
                        UseGeom::Pcurve {
                            curve: pc,
                            interval,
                        },
                        EdgeShape::Curve { curve: c0, .. },
                    ) => {
                        let c = curve.unwrap_or(c0);
                        (gap(s, pc, c, *interval), Some((pc, c, *interval)))
                    }
                    (UseGeom::Point(uv), _) => (
                        point_of(u.start().id())
                            .map_or(f64::INFINITY, |p| s.point(*uv).distance(p)),
                        None,
                    ),
                    _ => (0.0, None),
                };
                if gap.is_nan() || gap > aim {
                    return Err(gap_refused());
                }
                let cur = gap.max(sm + em + old);
                let edge_sure = proved.get(i).copied().unwrap_or(false);
                // A bound that is not certified needs only the aim's verdict (a gap proved past
                // the aim is refused); `cur` is tried first only where the bound can be.
                let allowances = [cur, aim];
                let allowances = if fit.proved && edge_sure {
                    &allowances[..]
                } else {
                    &allowances[1..]
                };
                // The bound proved: `cur`, or past it within the aim; `None` where undecided.
                let shown = match (&u.record().geom, pcurve) {
                    (_, Some((pc, c, over))) => {
                        match gap_within(s, pc, c, over, allowances, &mut budget, cx.stop)? {
                            Gap::Within(mm) => Some(mm),
                            Gap::Past => return Err(gap_refused()),
                            Gap::Undecided => None,
                        }
                    }
                    (UseGeom::Point(uv), None) => point_of(u.start().id()).and_then(|p| {
                        let d = jet1_at(s, uv.x, uv.y)?.p - lift(p);
                        let d = d.norm();
                        (d.is_finite() && d.hi <= cur).then_some(cur)
                    }),
                    _ => Some(cur),
                };
                let bound = match shown {
                    Some(mm) if fit.proved && edge_sure => {
                        marks.push((i, mm, true));
                        certified(mm, u.record().bound.as_ref().map(|r| r.basis))?
                    }
                    _ => {
                        // A gap only read at samples may peak between them.
                        let cur = cur.max(gap * PEAK_MARGIN);
                        marks.push((i, cur, false));
                        sampled(cur)?
                    }
                };
                b.push(Some(bound));
            }
            Ok((b, marks, budget.used()))
        };
    let read = scx_algo::executor::map(executor, surfaces.len(), |k| {
        surfaces.get(k).map(|(id, fit)| gaps_of(id, fit))
    })
    .ok_or(MorphError::Defect(MorphDefect::Fit))?;
    for ((id, _), read) in surfaces.iter().zip(read) {
        let (b, marks, used) = read.ok_or(MorphError::Defect(MorphDefect::Fit))??;
        budget.charge(used)?;
        for (i, r, certain) in marks {
            if let Some(most) = reach.get_mut(i) {
                *most = most.max(r);
            }
            if !certain && let Some(c) = sure.get_mut(i) {
                *c = false;
            }
        }
        bounds.push((*id, b));
    }
    // An edge of a face with an exact image stands within its fit's miss and its old reach of it.
    let mut rewrites = Vec::with_capacity(remade.len());
    for (id, s) in remade {
        let Some(f) = body.face(id) else { continue };
        let mut within = zone;
        let mut fitted = Vec::new();
        for u in f.uses() {
            let eid = u.edge().id();
            let i = eid.index();
            let old = u.edge().accuracy().map_or(zone, |r| r.acc.length().mm());
            let mut r = miss.get(i).copied().unwrap_or(0.0) + old.max(zone);
            if let (Some(Some(fit @ Curve::Nurbs(net))), EdgeShape::Curve { curve, interval }) =
                (curves.get(i), &u.edge().geometry().shape)
                && miss.get(i).is_some_and(|m| *m > 0.0)
            {
                r += peak_past(
                    curve,
                    *interval,
                    (fit, net.knots()),
                    r,
                    map,
                    &mut budget,
                    cx.stop,
                )?;
            }
            within = within.max(r);
            fitted.push(eid);
            if let (Some(most), Some(sure)) = (reach.get_mut(i), sure.get_mut(i)) {
                *most = most.max(r);
                *sure = false;
            }
        }
        rewrites.push((id, s, within, fitted));
    }

    let mut draft = body.edit();
    for v in body.vertices() {
        if let Some(Some(p)) = points.get(v.id().index())
            && let Some(rec) = draft.vertex_mut(v.id())
        {
            rec.point = *p;
        }
    }
    for e in body.edges() {
        let i = e.id().index();
        let r = reach.get(i).copied().unwrap_or(0.0);
        let curve = curves.get_mut(i).and_then(Option::take);
        if curve.is_none() && r == 0.0 {
            continue;
        }
        let old = e.accuracy();
        let mm = r.max(old.map_or(0.0, |a| a.acc.length().mm())).max(zone);
        let acc = if at(&sure, i) && r > 0.0 {
            certified(mm, old.map(|a| a.basis))?
        } else {
            sampled(mm)?
        };
        if let Some(g) = draft.edge_mut(e.id()) {
            if let Some(c) = curve
                && let EdgeShape::Curve { curve, .. } = &mut g.shape
            {
                *curve = c;
            }
            scx_brep::op::rewrite(&mut g.accuracy, Some(acc));
        }
    }
    for ((id, s), (_, b)) in surfaces.into_iter().zip(bounds) {
        if let Some(rec) = draft.face_mut(id) {
            rec.surface = s.fit;
            let uses = rec.loops.iter_mut().flat_map(|l| l.uses.iter_mut());
            for (u, b) in uses.zip(b) {
                scx_brep::op::rewrite(&mut u.bound, b);
            }
        }
    }
    for (id, s, within, fitted) in rewrites {
        if let Some(rec) = draft.face_mut(id) {
            rec.surface = s;
        }
        let none = crate::Helices {
            bend: None,
            edges: &[],
        };
        crate::fitted_pcurves(
            &mut draft,
            id,
            &fitted,
            &none,
            *cx.doc,
            within,
            &mut budget,
            cx.stop,
        )
        .map_err(|_| MorphError::Defect(MorphDefect::Pcurve { face: id }))?;
    }
    finished(draft, cx, budget.used())
}

/// A chosen face's new surface in [`moved`]: its exact image where `exact` and the map has
/// one ([`exact_face`]), else the kernel's fit of its image ([`kernel_fit`]), else fitted
/// through the map's smooth piece over the face and then through the map
/// ([`refit_surface`]).
enum Image {
    /// The exact image; `same_uv`: in the face's own uv, so its pcurves stand; `motion`: the
    /// similarity its edges move by, where the map is one all over the face.
    Exact {
        surface: Surface,
        same_uv: bool,
        motion: Option<Affine>,
    },
    /// A fit of the image, within the aim.
    Fitted(Refit<Surface>),
}

/// A moved edge's new curve in [`moved`]: moved whole by a similarity, or fitted.
enum EdgeImage {
    /// The curve moved by the similarity its face or the map moves it by: exact.
    Moved(Curve),
    /// A fit within the aim.
    Fitted(Refit<Curve>),
}

/// Face `f`'s [`Image`] under `map`, each fit within `fit_aim`, charged to `budget`.
///
/// # Errors
///
/// As [`moved`]'s fits: [`MorphRefusal::NoDomain`], [`MorphRefusal::FaceFit`], the budget, the
/// stop flag and the fits' defects.
fn face_image(
    f: scx_brep::Face<'_>,
    map: &(impl Moves + Sync),
    exact: bool,
    zone: f64,
    fit_aim: f64,
    budget: &mut Budget,
    stop: &Stop,
) -> Result<Image, MorphError> {
    let refused = MorphError::Refused;
    let id = f.id();
    let side = map.one_side(f);
    let side = side.as_deref().map(crate::space::Space);
    let known = || match &side {
        Some(m) => exact_face(f, m, zone),
        None => exact_face(f, map, zone),
    };
    if exact && let Some((surface, uv, motion)) = known() {
        return Ok(Image::Exact {
            surface,
            same_uv: uv == Uv::Same,
            motion,
        });
    }
    let dom = f
        .uv_box()
        .ok_or_else(|| refused(MorphRefusal::NoDomain { face: id }))?;
    // The kernel's image is a rule too: the fallback that fits every face skips it.
    if exact && let Some(s) = kernel_fit(f, map, zone, dom, fit_aim, budget, stop)? {
        return Ok(Image::Fitted(s));
    }
    let ours = match &side {
        Some(m) => match refit_surface(f.surface(), dom, m, fit_aim, budget, stop) {
            // The piece does not run on as far as the rectangle.
            Err(MorphError::Refused(_)) => None,
            done => done?,
        },
        None => None,
    };
    let s = match ours {
        Some(s) => s,
        None => refit_surface(f.surface(), dom, map, fit_aim, budget, stop)?
            .ok_or_else(|| refused(MorphRefusal::FaceFit { face: id }))?,
    };
    Ok(Image::Fitted(s))
}

/// Face `f`'s image under `map`, for a face of a plain kind (no net and no procedural face), as
/// the net of the kernel's certified fit of it
/// ([`scx_surface::InVolume`]: the surface through a closed-form map, in the surface's own uv)
/// over the uv box `dom`, where `map` is that closed form all over the face
/// ([`Moves::volume_over`]); `None` where it is not, where the fit does not come within `aim`,
/// or where a direction the face closes in does not close smoothly, and the face is fitted by
/// [`refit_surface`] as before. The kernel's search places the fewest cells its certificate
/// proves, where sampling through the map and proving each cell of a doubled grid takes many
/// times as long.
///
/// The face keeps a plain net, as [`refit_surface`]'s does, so later features read it as any
/// other NURBS face. In a direction the face closes in, the net's ends are made one row and its
/// partials there one ([`close_net`]), and the net takes its period: a round along a bore's rim
/// reads across the seam. The miss is the fit's certified bound plus the furthest a control
/// point moved in closing it.
///
/// # Errors
///
/// The stop flag.
fn kernel_fit(
    f: scx_brep::Face<'_>,
    map: &impl Moves,
    zone: f64,
    dom: Extent2d,
    aim: f64,
    budget: &mut Budget,
    stop: &Stop,
) -> Result<Option<Refit<Surface>>, MorphError> {
    // Only a face of a plain kind. The kernel fits a net or a procedural face through the map
    // far more slowly than `refit_surface` does, and into a much larger net: a twisted bar's
    // 9 x 9 sides, bent, took a minute and came out up to 331 x 13.
    if matches!(f.surface(), Surface::Nurbs(_) | Surface::Procedural(_)) {
        return Ok(None);
    }
    let margin = f.rim_accuracy().map_or(0.0, |a| a.length().mm()) + zone;
    let Some(over) = f.bounding_box().map(|b| less(b, margin)) else {
        return Ok(None);
    };
    let Some(volume) = map.volume_over(&over) else {
        return Ok(None);
    };
    stop.check()?;
    // Half the aim, so closing the net has room within it.
    let Ok(image) =
        scx_surface::InVolume::new(f.surface().clone(), volume, dom, aim / 2.0, budget, stop)
    else {
        stop.check()?;
        return Ok(None);
    };
    let closed = if map.keeps_closure() {
        closes(f.surface(), dom)
    } else {
        [false; 2]
    };
    let Some((net, moved)) = close_net(image.net(), closed) else {
        return Ok(None);
    };
    let net = Arc::new(net).with_smooth_periods();
    let axes = [
        scx_nurbs_surface::ParamAxis::U,
        scx_nurbs_surface::ParamAxis::V,
    ];
    if axes
        .iter()
        .zip(closed)
        .any(|(&axis, c)| c && net.period(axis).is_none())
    {
        return Ok(None);
    }
    // The moved net is within `moved` of the fitted one: a B-spline point is a convex sum of
    // its control points. The slack covers the rounding of the moves themselves.
    let size = net
        .points()
        .points()
        .iter()
        .flatten()
        .fold(0.0f64, |m, x| m.max(x.abs()));
    let miss = (image.bound() + moved) * (1.0 + 8.0 * f64::EPSILON) + 8.0 * f64::EPSILON * size;
    if miss.is_nan() || miss > aim {
        return Ok(None);
    }
    Ok(Some(Refit {
        fit: Surface::Nurbs(net),
        miss,
        proved: true,
    }))
}

/// The non-rational clamped net `net` made to close smoothly in each direction that is
/// `closed`, and the furthest a control point moved: in such a direction the two end rows
/// become their mean, one row, and the rows beside them are set so the partials at the two
/// ends are one (the mean of the two, each end's span taken into account). The move is
/// measured from `net`'s points to the new ones. `None` for a rational net, or one with too
/// few rows to close.
pub(crate) fn close_net(
    net: &scx_nurbs_surface::NurbsSurface<3>,
    closed: [bool; 2],
) -> Option<(scx_nurbs_surface::NurbsSurface<3>, f64)> {
    use scx_nurbs_surface::ParamAxis;
    if closed == [false; 2] {
        return Some((net.clone(), 0.0));
    }
    if net.weights().is_some() {
        return None;
    }
    let (rows, cols) = (net.points().nrows(), net.points().ncols());
    let mut pts = net.points().points().to_vec();
    let shift = |at: usize, to: [f64; 3], pts: &mut Vec<[f64; 3]>| -> Option<()> {
        *pts.get_mut(at)? = to;
        Some(())
    };
    for (axis, c) in [(ParamAxis::U, closed[0]), (ParamAxis::V, closed[1])] {
        if !c {
            continue;
        }
        let kv = net.knot_vector(axis);
        let (p, k) = (kv.degree(), kv.knots());
        let (n, across) = match axis {
            ParamAxis::U => (rows, cols),
            ParamAxis::V => (cols, rows),
        };
        if p < 1 || n < p + 3 || !kv.is_clamped() {
            return None;
        }
        let m = k.len().checked_sub(1)?;
        // The partial at the start is `p (P1 - P0) / ha`, at the end `p (Pn - Pn-1) / hb`.
        let ha = k.get(p + 1)? - k.get(1)?;
        let hb = k.get(m - 1)? - k.get(m.checked_sub(p + 1)?)?;
        if !(ha > 0.0 && hb > 0.0) {
            return None;
        }
        let at = |i: usize, j: usize| match axis {
            ParamAxis::U => i * cols + j,
            ParamAxis::V => j * cols + i,
        };
        for j in 0..across {
            let get =
                |i: usize, pts: &Vec<[f64; 3]>| pts.get(at(i, j)).map(|&q| Vec3::from_array(q));
            let (p0, p1) = (get(0, &pts)?, get(1, &pts)?);
            let (q1, q0) = (get(n - 2, &pts)?, get(n - 1, &pts)?);
            let mid = (p0 + q0) * 0.5;
            let slope = ((p1 - p0) * (1.0 / ha) + (q0 - q1) * (1.0 / hb)) * 0.5;
            let mid = mid.to_array();
            shift(at(0, j), mid, &mut pts)?;
            shift(at(n - 1, j), mid, &mut pts)?;
            let mid = Vec3::from_array(mid);
            shift(at(1, j), (mid + slope * ha).to_array(), &mut pts)?;
            shift(at(n - 2, j), (mid - slope * hb).to_array(), &mut pts)?;
        }
    }
    // Measured at the end: a point near a corner of a net closed both ways moves once for
    // each direction.
    let moved = net
        .points()
        .points()
        .iter()
        .zip(&pts)
        .map(|(a, b)| (Vec3::from_array(*a) - Vec3::from_array(*b)).length())
        .fold(0.0f64, f64::max);
    let points = Net::new(rows, cols, pts).ok()?;
    let out = scx_nurbs_surface::NurbsSurface::new(
        net.knot_vector(ParamAxis::U).clone(),
        net.knot_vector(ParamAxis::V).clone(),
        points,
        None,
    )
    .ok()?;
    Some((out, moved))
}

/// The exact image of face `f`'s surface under `map`, whether it keeps the uv, and the similarity
/// its edges move by where the map is one all over the face.
fn exact_face(
    f: scx_brep::Face<'_>,
    map: &impl Moves,
    zone: f64,
) -> Option<(Surface, Uv, Option<Affine>)> {
    let margin = f.rim_accuracy().map_or(0.0, |a| a.length().mm()) + zone;
    let over = less(f.bounding_box()?, margin);
    let on_plane = || match f.surface() {
        Surface::Plane(p) => map.affine_on(p),
        _ => None,
    };
    if let Some(a) = map.similarity_over(&over).or_else(on_plane) {
        let (s, uv) = f.surface().transformed(&a).ok()?;
        let uv = if uv == UvMap::IDENTITY {
            Uv::Same
        } else {
            Uv::Moved
        };
        return Some((s, uv, Some(a)));
    }
    let near = f
        .loops()
        .next()?
        .uses()
        .find_map(|u| match u.edge().shape() {
            EdgeShape::Curve { curve, interval } => Some(curve.point(interval.mid())),
            EdgeShape::Collapsed => None,
        })?;
    let (s, uv) = map.exact_surface(f.surface(), near, &over)?;
    Some((s, uv, None))
}

/// A box the body's points stay within: the union of its faces' boxes, each less the margin
/// [`Face::bounding_box`](scx_brep::Face::bounding_box) grows it by (its rim's largest record,
/// [`scx_brep::Face::rim_accuracy`], and the resolution zone), so a body flush with a
/// reference domain's edge reads as inside it. Each face is taken back by its own margin: one
/// body-wide margin left a recorded rim edge's growth in the box where it was the faces'
/// accuracy (PF2329, research 98), and cut a face short where it was larger than that face's.
/// `bx`, the body's box, where a face has no box; a face's own box where its margin would
/// empty it.
fn unpadded(body: &Brep, bx: Extent3d) -> Option<Extent3d> {
    let zone = body.resolution().zone().mm();
    let mut out: Option<Extent3d> = None;
    for f in body.faces() {
        let Some(b) = f.bounding_box() else {
            return Some(bx);
        };
        let m = f.rim_accuracy().map_or(0.0, |a| a.length().mm()) + zone;
        let own = less(b, m);
        out = Some(match out {
            Some(o) => o.union(own),
            None => own,
        });
    }
    out.or(Some(bx))
}

/// `b` less `m` on each side, and the few ulps its growth rounded by; `b` itself where that
/// would empty it.
fn less(b: Extent3d, m: f64) -> Extent3d {
    let (lo, hi) = (b.min(), b.max());
    let shrink = |a: f64, b: f64| {
        let m = m + 8.0 * f64::EPSILON * a.abs().max(b.abs());
        if b - a > 2.0 * m {
            (a + m, b - m)
        } else {
            let c = (a + b) / 2.0;
            (c, c)
        }
    };
    let (x0, x1) = shrink(lo.x, hi.x);
    let (y0, y1) = shrink(lo.y, hi.y);
    let (z0, z1) = shrink(lo.z, hi.z);
    Extent3d::from_corners(Point3::new(x0, y0, z0), Point3::new(x1, y1, z1)).unwrap_or(b)
}

/// The largest distance at samples between `pc` lifted onto `s` and `c`, over `over`.
fn gap(s: &Surface, pc: &Curve2, c: &Curve, over: Extent1d) -> f64 {
    uniform(over.min(), over.max(), GAP_SAMPLES)
        .into_iter()
        .map(|t| s.point(pc.point(t)).distance(c.point(t)))
        .fold(0.0, f64::max)
}

impl scx_brep::Located for MorphDefect {
    fn loci(&self) -> Vec<scx_brep::Locus> {
        match self {
            Self::Finish(c0) => c0.loci(),
            Self::Pcurve { face } => face.loci(),
            Self::Search { .. } | Self::Fit | Self::Transform => Vec::new(),
        }
    }
}

impl scx_brep::Located for MorphError {
    fn loci(&self) -> Vec<scx_brep::Locus> {
        match self {
            Self::Refused(c0) => c0.loci(),
            Self::Defect(c0) => c0.loci(),
            Self::Exhausted { .. } | Self::Cancelled => Vec::new(),
        }
    }
}

impl scx_brep::Located for MorphRefusal {
    fn loci(&self) -> Vec<scx_brep::Locus> {
        match self {
            Self::NoFace { face }
            | Self::NoDomain { face }
            | Self::NotOnBody { face }
            | Self::Creased { face }
            | Self::FaceFit { face } => face.loci(),
            Self::Tears { edge } | Self::EdgeFit { edge } => edge.loci(),
            Self::Gap { face, edge } => [face.loci(), edge.loci()].concat(),
            Self::DegenerateDomain
            | Self::Scale
            | Self::Within
            | Self::Aim
            | Self::NoFaces
            | Self::Map(_)
            | Self::NotFinite
            | Self::NoNormal
            | Self::Miss
            | Self::Inverted { .. } => Vec::new(),
        }
    }
}
