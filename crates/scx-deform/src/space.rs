// Written for solidcorex. Apache-2.0.
//! A body moved by any map of space ([`deform_space`]): the map gives its image of a point and,
//! where it can, enclosures of its image and derivatives over a box ([`SpaceMap`]). Faces and
//! edges are fitted again to the moved points and certified as [`mod@crate::morph`] does; where
//! the map is a similarity over a face or an edge, or knows a face's exact image, that is taken
//! instead of a fit, so a flat face the map keeps flat stays a plane.
//!
//! The maps: a [`Bend`](scx_surface::Bend) that may start and end at planes ([`bend`]), a twist
//! and a taper that follow a law along an axis ([`twist`], [`taper`], [`law`]), a B-spline lattice
//! ([`lattice`]) and the guide curves that move its points ([`guides`]); the rigid motion a map
//! gives a body that rides along ([`carry`]); and a display mesh moved at a drag's pace
//! ([`draw`]), and where on bodies a map's axis or plane is placed ([`place`]).
//!
//! A map smooth only piece by piece (a twist between two limits) creases a face its limits
//! cross. It names those planes ([`SpaceMap::creases`]); the caller splits the faces there first
//! (`scx_boolean::split_faces`), and a face still across one is refused
//! ([`MorphRefusal::Creased`]).

pub mod bend;
pub mod carry;
pub mod draw;
pub mod guides;
pub mod lattice;
pub mod law;
pub mod place;
pub mod taper;
pub mod twist;

use core::fmt;

use scx_brep::op::{Cx, Done};
use scx_brep::{Brep, EdgeShape, FaceId};
use scx_num::budget::{Budget, Stop};
use scx_num::extent3d::Extent3d;
use scx_num::frame::Frame;
use scx_num::interval::Ivl;
use scx_num::math::Affine;
use scx_num::trig::Trig;
use scx_num::units::Length;
use scx_num::vector2d::Point2;
use scx_num::vector3d::{Point3, Vec3};
use scx_surface::{Image, Plane, Surface, Uv, VolumeMap};

use crate::morph::enclose::{Jacobian, Lack, Sole, V};
use crate::morph::{Faces, MorphError, MorphRefusal, Moves, moved};
use crate::{DeformError, NoItems};

/// Why a map has no answer: what it is of, and the reason in plain words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MapFault {
    /// What refused.
    pub what: &'static str,
    /// Why.
    pub reason: &'static str,
}

impl MapFault {
    /// The fault of `what` for `reason`.
    #[must_use]
    pub const fn new(what: &'static str, reason: &'static str) -> Self {
        Self { what, reason }
    }
}

impl fmt::Display for MapFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.what, self.reason)
    }
}

impl std::error::Error for MapFault {}

/// A map's answer, or why it has none.
pub type Result<T, E = MapFault> = core::result::Result<T, E>;

/// A box of points, each coordinate as its least and greatest value.
pub type Box3 = [(f64, f64); 3];
/// The first derivatives over a box: `J[row][col]` encloses `d image_row / d x_col`.
pub type Jacobian3 = [[(f64, f64); 3]; 3];
/// The second derivatives over a box: `H[row][a][b]`.
pub type Hessian3 = [[[(f64, f64); 3]; 3]; 3];
/// `(J, slack)`: over the box about its middle `m`, `image(p) - image(m)` is in
/// `J (p - m) + slack`.
pub type JetEnclosure = (Jacobian3, Box3);
/// First and second derivatives over a box.
pub type SecondJetEnclosure = (Jacobian3, Hessian3);

/// A map of space.
pub trait SpaceMap: Sync {
    /// The image of `p`.
    ///
    /// # Errors
    ///
    /// Where the map has no image of `p`.
    fn map_point(&self, p: Point3) -> Result<Point3, MapFault>;

    /// The image of every point of `over`, enclosed; `None` where the map cannot.
    fn enclose_box(&self, over: Box3) -> Option<Box3> {
        let _ = over;
        None
    }

    /// The first derivatives over `over` ([`JetEnclosure`]); `None` where the map cannot.
    fn enclose_jet(&self, over: Box3) -> Option<JetEnclosure> {
        let _ = over;
        None
    }

    /// First and second derivatives over `over`, where the map is twice differentiable all over
    /// it; `None` elsewhere. They make a fit's proof converge an order faster.
    fn enclose_second_jet(&self, over: Box3) -> Option<SecondJetEnclosure> {
        let _ = over;
        None
    }

    /// The similarity the map is at every point of `over`, where it is one there.
    fn similarity_over(&self, over: Box3) -> Option<Affine> {
        let _ = over;
        None
    }

    /// The affine map the map is at every point of `plane`, where it is one there and takes the
    /// plane onto a plane.
    fn affine_on(&self, plane: &Plane) -> Option<Affine> {
        let _ = plane;
        None
    }

    /// The exact image of `surface`, for a face on it with the point `near` inside `over`, and
    /// whether it keeps the surface's uv; `None` where the map knows none.
    fn exact_surface(&self, surface: &Surface, near: Point3, over: Box3) -> Option<(Surface, Uv)> {
        let _ = (surface, near, over);
        None
    }

    /// The closed-form map this one is all over `over`, where it is one there: a face inside
    /// `over` with no exact image is then fitted to its image under that map by the kernel's
    /// certified fit ([`scx_surface::InVolume`]), not sampled through this one. `None` by
    /// default.
    fn volume_over(&self, over: Box3) -> Option<VolumeMap> {
        let _ = over;
        None
    }

    /// The planes the map's rate jumps at that cross `over`: a face across one is to be split
    /// there before it is moved. None for a smooth map.
    fn creases(&self, over: Box3) -> Vec<Plane> {
        let _ = over;
        Vec::new()
    }

    /// The one smooth map this is on the side of its creases that `points` lie on, carried on past
    /// them; `None` where the map is smooth as it is. A face cut at a slant is fitted over a
    /// rectangle of its uv that reaches past the cut, where the map itself has a kink no fit
    /// follows.
    fn one_side(&self, points: &[Point3]) -> Option<Box<dyn SpaceMap>> {
        let _ = points;
        None
    }

    /// The closed-form map this one is everywhere, where it is one: [`deform`](crate::deform())
    /// then moves a body whose faces all have plain exact images.
    fn closed_form(&self) -> Option<VolumeMap> {
        None
    }

    /// Refuses a map that cannot move a body with `points` on its edges one to one.
    ///
    /// # Errors
    ///
    /// The map's own reason.
    fn check(&self, points: &[Point3]) -> Result<(), MapFault> {
        let _ = points;
        Ok(())
    }
}

/// How far past a plane its rate jumps at a face may reach and still count as on one side (mm):
/// a face cut there has a box that rounds across it.
const SLACK: f64 = 1e-7;

/// The sine and cosine over `angle`, enclosed.
fn sin_cos_over(angle: Ivl) -> (Ivl, Ivl) {
    Trig::sin_cos(angle)
}

/// The affine map `p -> turn (p - from) + to`, `turn` linear.
fn motion(from: [f64; 3], to: [f64; 3], turn: impl Fn([f64; 3]) -> [f64; 3]) -> Affine {
    let v = |[x, y, z]: [f64; 3]| Vec3::new(x, y, z);
    let moved = turn(from);
    Affine::from_axes(
        v(turn([1.0, 0.0, 0.0])),
        v(turn([0.0, 1.0, 0.0])),
        v(turn([0.0, 0.0, 1.0])),
        v([to[0] - moved[0], to[1] - moved[1], to[2] - moved[2]]).to_point(),
    )
}

/// The plane through `origin` spanned by the unit `u` and `v`, square to each other.
fn square_plane(origin: [f64; 3], u: [f64; 3], v: [f64; 3]) -> Option<Plane> {
    let w = |[x, y, z]: [f64; 3]| Vec3::new(x, y, z);
    Frame::new(w(origin).to_point(), w(u).cross(w(v)), w(u)).map(Plane::new)
}

/// Where along the unit `axis` from `origin` a plane square to it lies; `None` for any other.
fn square_at(plane: &Plane, origin: [f64; 3], axis: [f64; 3]) -> Option<f64> {
    let f = plane.frame();
    let (n, o) = (f.z().as_vec(), f.origin());
    let a = Vec3::new(axis[0], axis[1], axis[2]);
    if n.cross(a).length() > 1e-12 {
        return None;
    }
    let from = Vec3::new(o.x - origin[0], o.y - origin[1], o.z - origin[2]);
    Some(from.dot(a))
}

/// The exact image of `surface` by `map` where it is one of the plain kinds: a free-form or
/// procedural one costs more in everything that follows than a fit.
fn plain_image(map: &VolumeMap, surface: &Surface, near: Point3) -> Option<(Surface, Uv)> {
    let plain = |s: &Surface| !matches!(s, Surface::Nurbs(_) | Surface::Procedural(_));
    if !plain(surface) {
        return None;
    }
    match map.image(surface, near) {
        Image::Exact { surface, uv } if plain(&surface) => Some((surface, uv)),
        _ => None,
    }
}

/// Whether `map` takes every face's surface to one of the plain kinds.
fn by_rule(body: &Brep, map: &VolumeMap) -> bool {
    body.faces().all(|f| {
        let near = f.loops().next().and_then(|l| {
            l.uses().find_map(|u| match u.edge().shape() {
                EdgeShape::Curve { curve, interval } => Some(curve.point(interval.mid())),
                EdgeShape::Collapsed => None,
            })
        });
        near.is_some_and(|p| plain_image(map, f.surface(), p).is_some())
    })
}

/// Points along an edge: both ends and three between.
fn along(shape: &EdgeShape) -> Vec<Point3> {
    match shape {
        EdgeShape::Curve { curve, interval } => [0.0, 0.25, 0.5, 0.75, 1.0]
            .map(|r| curve.point(interval.min() + r * (interval.max() - interval.min())))
            .to_vec(),
        EdgeShape::Collapsed => Vec::new(),
    }
}

/// The middle of the stretch `at` takes over `points`, `None` for none.
fn middle(points: &[Point3], at: impl Fn(&Point3) -> f64) -> Option<f64> {
    let (lo, hi) = points
        .iter()
        .map(at)
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| {
            (lo.min(s), hi.max(s))
        });
    (lo <= hi).then(|| f64::midpoint(lo, hi))
}

/// Points along every edge of `face`.
fn around(face: scx_brep::Face<'_>) -> Vec<Point3> {
    face.uses().flat_map(|u| along(u.edge().shape())).collect()
}

/// A face with edges on both sides of one of `planes`, by more than `slack`.
fn across(body: &Brep, planes: &[Plane], slack: f64) -> Option<FaceId> {
    let crosses = |points: &[Point3], plane: &Plane| {
        let f = plane.frame();
        let off = |p: &Point3| (*p - f.origin()).dot(f.z().as_vec());
        points.iter().any(|p| off(p) < -slack) && points.iter().any(|p| off(p) > slack)
    };
    body.faces().find_map(|f| {
        let points = around(f);
        planes
            .iter()
            .any(|plane| crosses(&points, plane))
            .then(|| f.id())
    })
}

/// A [`SpaceMap`] as the refit reads it.
pub(crate) struct Space<'a>(pub(crate) &'a dyn SpaceMap);

fn pairs(x: V) -> Box3 {
    [(x.x.lo, x.x.hi), (x.y.lo, x.y.hi), (x.z.lo, x.z.hi)]
}

pub(crate) fn box_of(b: &Extent3d) -> Box3 {
    let (lo, hi) = (b.min(), b.max());
    [(lo.x, hi.x), (lo.y, hi.y), (lo.z, hi.z)]
}

fn row([a, b, c]: [(f64, f64); 3]) -> V {
    let i = |(lo, hi): (f64, f64)| Ivl::new(lo, hi);
    Vec3::new(i(a), i(b), i(c))
}

impl Moves for Space<'_> {
    fn map_near(
        &self,
        p: Point3,
        _near: &mut Option<Point2>,
        budget: &mut Budget,
        _stop: &Stop,
    ) -> Result<Point3, MorphError> {
        budget.charge(1)?;
        let not_finite = MorphError::Refused(MorphRefusal::NotFinite);
        if !p.is_finite() {
            return Err(not_finite);
        }
        let q = self
            .0
            .map_point(p)
            .map_err(|e| MorphError::Refused(MorphRefusal::Map(e)))?;
        if q.is_finite() {
            Ok(q)
        } else {
            Err(not_finite)
        }
    }

    fn enclose_point(
        &self,
        x: V,
        _sole: Option<Sole>,
        _budget: &mut Budget,
        _stop: &Stop,
    ) -> Result<Option<V>, MorphError> {
        Ok(self.0.enclose_box(pairs(x)).map(row))
    }

    fn enclose_jet(
        &self,
        x: V,
        _sole: &mut Option<Sole>,
        budget: &mut Budget,
        _stop: &Stop,
    ) -> Result<Result<Jacobian, Lack>, MorphError> {
        budget.charge(1)?;
        Ok(self
            .0
            .enclose_jet(pairs(x))
            .map(|(rows, slack)| Jacobian {
                rows: rows.map(row),
                slack: row(slack),
            })
            .ok_or(Lack::Unproved))
    }

    fn second(&self, x: V) -> Option<([V; 3], [[V; 3]; 3])> {
        let (j, h) = self.0.enclose_second_jet(pairs(x))?;
        Some((j.map(row), h.map(|m| m.map(row))))
    }

    fn still(&self) -> bool {
        false
    }

    fn rigid(
        &self,
        body: &Extent3d,
        _budget: &mut Budget,
        _stop: &Stop,
    ) -> Result<Option<Affine>, MorphError> {
        Ok(self.0.similarity_over(box_of(body)))
    }

    fn similarity_over(&self, over: &Extent3d) -> Option<Affine> {
        self.0.similarity_over(box_of(over))
    }

    fn affine_on(&self, plane: &Plane) -> Option<Affine> {
        self.0.affine_on(plane)
    }

    fn exact_surface(
        &self,
        surface: &Surface,
        near: Point3,
        over: &Extent3d,
    ) -> Option<(Surface, Uv)> {
        self.0.exact_surface(surface, near, box_of(over))
    }

    fn volume_over(&self, over: &Extent3d) -> Option<VolumeMap> {
        self.0.volume_over(box_of(over))
    }

    fn one_side(&self, face: scx_brep::Face<'_>) -> Option<Box<dyn SpaceMap>> {
        self.0.one_side(&around(face))
    }

    fn keeps_closure(&self) -> bool {
        true
    }

    fn most_samples(&self) -> usize {
        MOST_SAMPLES
    }
}

/// The largest grid side and curve sample count of a fit: a face or edge many millimetres long
/// under a tight aim needs more than the morph's 65.
const MOST_SAMPLES: usize = 257;

/// `body` moved by `map`; the topology and ids are kept (module docs).
///
/// Where the map has a closed form and every face a plain image by it, this is
/// [`deform`](crate::deform()): planes along a bend become cylinders, not fits. Elsewhere each fit
/// is within a quarter of `aim`; where an exact image is taken and the body then cannot be
/// finished with it, the body is made again with every face fitted, so an exact image never
/// refuses a body that fitting makes.
///
/// # Errors
///
/// As [`morph`](crate::morph()); [`MorphRefusal::Map`] with the map's own fault, and
/// [`MorphRefusal::Creased`] for a face across a plane of [`SpaceMap::creases`].
pub fn deform_space(
    body: &Brep,
    map: &dyn SpaceMap,
    aim: Length,
    cx: &mut Cx<'_>,
) -> Result<Done<NoItems>, MorphError> {
    deform_space_with_executor(body, map, aim, cx, &scx_algo::executor::Serial)
}

/// As [`deform_space`], with the faces fitted by the caller's executor, each on its own with
/// the budget left when the fits start; what they used is then charged in face order. The
/// body is the same whatever the executor runs them on.
///
/// # Errors
///
/// As [`deform_space`].
pub fn deform_space_with_executor(
    body: &Brep,
    map: &dyn SpaceMap,
    aim: Length,
    cx: &mut Cx<'_>,
    executor: &dyn scx_algo::executor::Executor,
) -> Result<Done<NoItems>, MorphError> {
    let points: Vec<Point3> = body.edges().flat_map(|e| along(e.shape())).collect();
    map.check(&points)
        .map_err(|e| MorphError::Refused(MorphRefusal::Map(e)))?;
    if let Some(b) = body.bounding_box()
        && let Some(face) = across(body, &map.creases(box_of(&b)), aim.mm())
    {
        return Err(MorphError::Refused(MorphRefusal::Creased { face }));
    }
    if let Some(exact) = map.closed_form()
        && by_rule(body, &exact)
    {
        match crate::deform(body, &exact, cx) {
            Ok(done) => return Ok(done),
            Err(DeformError::Cancelled) => return Err(MorphError::Cancelled),
            // No rule for some face, or no room left to look: fitted instead.
            Err(_) => {}
        }
    }
    match moved(body, &Space(map), Faces::All, aim, true, executor, cx) {
        Err(MorphError::Refused(MorphRefusal::Map(e))) => {
            Err(MorphError::Refused(MorphRefusal::Map(e)))
        }
        Err(MorphError::Refused(_) | MorphError::Defect(_)) => {
            moved(body, &Space(map), Faces::All, aim, false, executor, cx)
        }
        done => done,
    }
}
