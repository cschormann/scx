// Written for solidcorex. Apache-2.0.
//! A body moved by a map that may crease at planes ([`moved`]).

use core::fmt;

use scx_boolean::{BooleanError, Tool};
use scx_brep::op::{Cx, Done};
use scx_brep::{Brep, Changes, EdgeShape, FaceId};
use scx_deform::morph::MorphError;
use scx_deform::{DeformError, MapFault, NoItems, SpaceMap, deform_space};
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_num::vector3d::{Point3, Vec3};
use scx_surface::{Image, Plane, Surface, Uv, VolumeMap};

use crate::bend::BendMap;
use crate::twist::CutPlane;

/// Why [`moved`] did not finish.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum SpaceError {
    /// The map refused.
    Map(MapFault),
    /// The body's faces could not be split where the map's rate jumps.
    Split(BooleanError),
    /// The body could not be refitted.
    Refit(MorphError),
}

impl fmt::Display for SpaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Map(e) => e.fmt(f),
            Self::Split(e) => write!(
                f,
                "splitting the body where the deformation starts or ends: {e}"
            ),
            Self::Refit(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SpaceError {}

impl From<MapFault> for SpaceError {
    fn from(e: MapFault) -> Self {
        Self::Map(e)
    }
}

/// `body` moved by `map`, its faces split at `cuts` first (the planes the map's rate jumps at).
///
/// The second value is what the split changed, to be read before the deformation's own changes;
/// `None` where nothing was cut.
///
/// # Errors
///
/// [`SpaceError`], by stage.
pub fn moved(
    body: &Brep,
    map: &dyn SpaceMap,
    cuts: &[CutPlane],
    aim: Length,
    cx: &mut Cx<'_>,
) -> Result<(Done<NoItems>, Option<Changes>), SpaceError> {
    if cuts.is_empty() {
        return Ok((
            deform_space(body, map, aim, cx).map_err(SpaceError::Refit)?,
            None,
        ));
    }
    let v = |[x, y, z]: [f64; 3]| Vec3::new(x, y, z);
    let tools = cuts
        .iter()
        .map(|c| {
            Frame::new(
                v(c.origin).to_point(),
                v(c.u_axis).cross(v(c.v_axis)),
                v(c.u_axis),
            )
            .map(|f| Surface::Plane(Plane::new(f)))
            .ok_or(MapFault::new("deform", "a cut plane has no frame"))
        })
        .collect::<Result<Vec<Surface>, MapFault>>()?;
    let tools: Vec<Tool<'_>> = tools.iter().map(Tool::Surface).collect();
    let faces: Vec<FaceId> = body.faces().map(scx_brep::Face::id).collect();
    let split = scx_boolean::split_faces(body, &faces, &tools, cx).map_err(SpaceError::Split)?;
    let done = deform_space(&split.body, map, aim, cx).map_err(SpaceError::Refit)?;
    Ok((done, Some(split.changes)))
}

/// `body` bent by `map`, whose limits cut it at `cuts` ([`moved`]). A bend without limits is taken
/// from scx's own exact bend where every face and edge has an image by rule: planes along the
/// bend become cylinders and their edges arcs, not fits.
///
/// # Errors
///
/// As [`moved`].
pub fn bent(
    body: &Brep,
    map: &BendMap,
    cuts: &[CutPlane],
    aim: Length,
    cx: &mut Cx<'_>,
) -> Result<(Done<NoItems>, Option<Changes>), SpaceError> {
    if !map.is_limited()
        && let Some(exact) = map.steady()
        && by_rule(body, &exact)
    {
        match scx_deform::deform(body, &exact, cx) {
            Ok(done) => return Ok((done, None)),
            Err(DeformError::Cancelled) => return Err(SpaceError::Refit(MorphError::Cancelled)),
            // No rule for some face, or no room left to look: fitted instead.
            Err(_) => {}
        }
    }
    moved(body, map, cuts, aim, cx)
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

/// The exact image of `surface` by `map` where it is one of the plain kinds: a free-form or
/// procedural one costs more in everything that follows than a fit.
pub(crate) fn plain_image(
    map: &VolumeMap,
    surface: &Surface,
    near: Point3,
) -> Option<(Surface, Uv)> {
    let plain = |s: &Surface| !matches!(s, Surface::Nurbs(_) | Surface::Procedural(_));
    if !plain(surface) {
        return None;
    }
    match map.image(surface, near) {
        Image::Exact { surface, uv } if plain(&surface) => Some((surface, uv)),
        _ => None,
    }
}
