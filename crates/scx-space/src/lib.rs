// Written for solidcorex. Apache-2.0.
//! Maps of space for [`scx_deform::deform_space`]: a bend that may start and end at planes
//! ([`bend`]), a twist and a taper that follow a law along an axis ([`twist`], [`taper`]), a
//! B-spline lattice ([`lattice`]) and the guide curves that move its points ([`guides`]); and the
//! rigid motion a map gives a body that rides along ([`carry`]).
//!
//! [`moved`] deforms a body by one of them: it splits the body's faces where the map's rate jumps,
//! then refits them.

#![forbid(unsafe_code)]

pub mod bend;
pub mod carry;
pub mod guides;
pub mod lattice;
pub mod law;
mod run;
pub mod taper;
pub mod twist;

use run::plain_image;
pub use run::{SpaceError, bent, moved};

use scx_deform::MapFault;
use scx_num::interval::Ivl;
use scx_num::math::Affine;
use scx_num::trig::Trig;
use scx_num::vector3d::Vec3;
use scx_surface::Plane;

/// A map's answer, or why it has none.
pub type Result<T> = core::result::Result<T, MapFault>;

/// How far past a plane its rate jumps at a face may reach and still count as on one side (mm):
/// a face cut there has a box that rounds across it.
pub(crate) const SLACK: f64 = 1e-7;

/// The sine and cosine over `angle`, enclosed.
pub(crate) fn sin_cos_over(angle: Ivl) -> (Ivl, Ivl) {
    Trig::sin_cos(angle)
}

/// The affine map `p -> turn (p - from) + to`, `turn` linear.
pub(crate) fn motion(from: [f64; 3], to: [f64; 3], turn: impl Fn([f64; 3]) -> [f64; 3]) -> Affine {
    let v = |[x, y, z]: [f64; 3]| Vec3::new(x, y, z);
    let moved = turn(from);
    Affine::from_axes(
        v(turn([1.0, 0.0, 0.0])),
        v(turn([0.0, 1.0, 0.0])),
        v(turn([0.0, 0.0, 1.0])),
        v([to[0] - moved[0], to[1] - moved[1], to[2] - moved[2]]).to_point(),
    )
}

/// Where along the unit `axis` from `origin` a plane square to it lies; `None` for any other.
pub(crate) fn square_at(plane: &Plane, origin: [f64; 3], axis: [f64; 3]) -> Option<f64> {
    let f = plane.frame();
    let (n, o) = (f.z().as_vec(), f.origin());
    let a = Vec3::new(axis[0], axis[1], axis[2]);
    if n.cross(a).length() > 1e-12 {
        return None;
    }
    let from = Vec3::new(o.x - origin[0], o.y - origin[1], o.z - origin[2]);
    Some(from.dot(a))
}
