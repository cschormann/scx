// Written for solidcorex. Apache-2.0.
//! A body moved by any map of space ([`deform_space`]): the map gives its image of a point and,
//! where it can, enclosures of its image and derivatives over a box ([`SpaceMap`]). Faces and
//! edges are fitted again to the moved points and certified as [`mod@crate::morph`] does; where
//! the map is a similarity over a face or an edge, or knows a face's exact image, that is taken
//! instead of a fit, so a flat face the map keeps flat stays a plane.
//!
//! A map smooth only piece by piece (a twist between two limits) creases a face its limits
//! cross: the caller splits the faces there first.

use core::fmt;

use scx_brep::Brep;
use scx_brep::op::{Cx, Done};
use scx_num::budget::{Budget, Stop};
use scx_num::extent3d::Extent3d;
use scx_num::interval::Ivl;
use scx_num::math::Affine;
use scx_num::units::Length;
use scx_num::vector2d::Point2;
use scx_num::vector3d::{Point3, Vec3};
use scx_surface::{Plane, Surface, Uv};

use crate::NoItems;
use crate::morph::enclose::{Jacobian, Lack, Sole, V};
use crate::morph::{Faces, MorphError, MorphRefusal, Moves, moved};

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

    fn most_samples(&self) -> usize {
        MOST_SAMPLES
    }
}

/// The largest grid side and curve sample count of a fit: a face or edge many millimetres long
/// under a tight aim needs more than the morph's 65.
const MOST_SAMPLES: usize = 257;

/// `body` moved by `map`, each fit within a quarter of `aim`; the topology and ids are kept
/// (module docs).
///
/// Where an exact image is taken and the body then cannot be finished with it, the body is made
/// again with every face fitted, so an exact image never refuses a body that fitting makes.
///
/// # Errors
///
/// As [`morph`](crate::morph()), and [`MorphRefusal::Map`] with the map's own fault.
pub fn deform_space(
    body: &Brep,
    map: &dyn SpaceMap,
    aim: Length,
    cx: &mut Cx<'_>,
) -> Result<Done<NoItems>, MorphError> {
    match moved(body, &Space(map), Faces::All, aim, true, cx) {
        Err(MorphError::Refused(MorphRefusal::Map(e))) => {
            Err(MorphError::Refused(MorphRefusal::Map(e)))
        }
        Err(MorphError::Refused(_) | MorphError::Defect(_)) => {
            moved(body, &Space(map), Faces::All, aim, false, cx)
        }
        done => done,
    }
}
