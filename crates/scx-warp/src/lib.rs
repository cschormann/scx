// Written for solidcorex. Apache-2.0.
//! A body bent, twisted, tapered or moved by a lattice as one feature ([`warp`]).
//!
//! A feature composes core operations into a body and computes no geometry itself (R18): the
//! faces the map would crease ([`SpaceMap::creases`]) are split by [`scx_boolean::split_faces`],
//! the body is moved by [`scx_deform::deform_space`], and the contract proves a solid's result
//! (R19). A sheet bounds no material and has no contract, so it comes back as it was made
//! ([`Warped`]).
//!
//! The crate depends on core crates only, never on another feature crate (research 89).

#![cfg_attr(not(test), deny(clippy::let_underscore_must_use))]

use core::fmt;
use std::borrow::Cow;

use scx_boolean::{BooleanError, Tool, split_faces};
use scx_brep::op::{Cx, Done, Outcome, Report, Warning};
use scx_brep::{Brep, Changes, Face, FaceId, FaceSide};
use scx_check::{Contacts, ContractError};
use scx_deform::{MorphError, NoItems, SpaceMap, deform_space};
use scx_num::error::ErrorKind;
use scx_num::units::Length;
use scx_surface::Surface;

/// What a feature returns: [`scx_check::Featured`].
pub use scx_check::Featured;

/// What [`warp`] returns: what the body was, moved. Which one is read from the body's regions.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Warped {
    /// A solid, proved at the exit.
    Solid(Featured<NoItems>),
    /// A sheet: records consistent, no contract (a sheet bounds no material).
    Sheet(Done<NoItems>),
}

impl Warped {
    /// The proved solid, when the result is one.
    #[must_use]
    pub const fn solid(&self) -> Option<&Featured<NoItems>> {
        match self {
            Self::Solid(f) => Some(f),
            Self::Sheet(_) => None,
        }
    }

    /// The report.
    #[must_use]
    pub const fn report(&self) -> &Report<NoItems> {
        match self {
            Self::Solid(f) => &f.report,
            Self::Sheet(d) => &d.report,
        }
    }
}

impl Outcome for Warped {
    fn body(&self) -> &Brep {
        match self {
            Self::Solid(f) => f.body.body(),
            Self::Sheet(d) => &d.body,
        }
    }

    fn changes(&self) -> Cow<'_, Changes> {
        match self {
            Self::Solid(f) => Cow::Borrowed(&f.changes),
            Self::Sheet(d) => Cow::Borrowed(&d.changes),
        }
    }

    fn warnings(&self) -> Cow<'_, [Warning]> {
        Cow::Borrowed(&self.report().warnings)
    }

    fn into_body(self) -> Brep {
        match self {
            Self::Solid(f) => f.body.into_body(),
            Self::Sheet(d) => d.body,
        }
    }
}

/// Why [`warp`] gave no body, by the step that failed.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum WarpError {
    /// The split of the faces where the map starts or ends.
    Split(BooleanError),
    /// The map, or the body moved by it.
    Deform(MorphError),
    /// The moved body does not keep the contract (R19).
    Contract(ContractError),
}

impl WarpError {
    /// What the caller can do about it, read from the cause.
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Split(e) => e.kind(),
            Self::Deform(e) => e.kind(),
            Self::Contract(e) => e.kind(),
        }
    }
}

impl fmt::Display for WarpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Split(e) => write!(f, "splitting the faces where the deformation ends: {e}"),
            Self::Deform(e) => e.fmt(f),
            Self::Contract(e) => write!(f, "the deformed body is not sound: {e}"),
        }
    }
}

impl std::error::Error for WarpError {}

/// `body` moved by `map`, each fit within a quarter of `aim`.
///
/// Where the map starts or ends inside the body the faces across that plane are split, and the
/// changes say so; every other face, edge and vertex keeps its id and is marked as moved.
/// A solid is proved by the contract; a body whose faces all have no solid on either side is a
/// sheet and comes back as one. A mix of the two is refused by the contract.
///
/// # Errors
///
/// [`WarpError`], by step: the split's own, [`deform_space`]'s, and the contract's.
pub fn warp(
    body: &Brep,
    map: &dyn SpaceMap,
    aim: Length,
    cx: &mut Cx<'_>,
) -> Result<Warped, WarpError> {
    let creases = body.bounding_box().map_or_else(Vec::new, |b| {
        let (lo, hi) = (b.min(), b.max());
        map.creases([(lo.x, hi.x), (lo.y, hi.y), (lo.z, hi.z)])
    });
    let done = if creases.is_empty() {
        deform_space(body, map, aim, cx).map_err(WarpError::Deform)?
    } else {
        let planes: Vec<Surface> = creases.into_iter().map(Surface::Plane).collect();
        let tools: Vec<Tool<'_>> = planes.iter().map(Tool::Surface).collect();
        let faces: Vec<FaceId> = body.faces().map(Face::id).collect();
        let split = split_faces(body, &faces, &tools, cx).map_err(WarpError::Split)?;
        let mut done = deform_space(&split.body, map, aim, cx).map_err(WarpError::Deform)?;
        done.changes = split
            .changes
            .then(done.changes, &done.body, |operand| operand);
        done
    };
    if is_sheet(body) {
        return Ok(Warped::Sheet(done));
    }
    // The body keeps its topology, so it may touch itself along a line only where it did already.
    let contacts = if done.body.edges().any(|e| e.fins().len() > 2) {
        Contacts::Radial
    } else {
        Contacts::Refused
    };
    Featured::prove_since(body, done, cx, contacts)
        .map(Warped::Solid)
        .map_err(WarpError::Contract)
}

/// Whether every face of `body` has no solid on either side.
fn is_sheet(body: &Brep) -> bool {
    let open = |face: Face<'_>| {
        [FaceSide::Front, FaceSide::Back]
            .into_iter()
            .all(|side| !face.shell(side).region().is_solid())
    };
    body.faces().next().is_some() && body.faces().all(open)
}
