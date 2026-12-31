// Written for solidcorex. Apache-2.0.
//! A body bent, twisted, tapered or moved by a lattice as one feature ([`warp`]).
//!
//! A feature composes core operations into a body and computes no geometry itself (R18): the
//! faces the map would crease ([`SpaceMap::creases`]) are split by [`scx_boolean::split_faces`],
//! the body is moved by [`scx_deform::deform_space`], and the contract proves the result (R19).
//!
//! The crate depends on core crates only, never on another feature crate (research 89).

#![cfg_attr(not(test), deny(clippy::let_underscore_must_use))]

use core::fmt;

use scx_boolean::{BooleanError, Tool, split_faces};
use scx_brep::op::Cx;
use scx_brep::{Brep, Face, FaceId};
use scx_check::{Contacts, ContractError};
use scx_deform::{MorphError, NoItems, SpaceMap, deform_space};
use scx_num::error::ErrorKind;
use scx_num::units::Length;
use scx_surface::Surface;

/// What a feature returns: [`scx_check::Featured`].
pub use scx_check::Featured;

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
///
/// # Errors
///
/// [`WarpError`], by step: the split's own, [`deform_space`]'s, and the contract's.
pub fn warp(
    body: &Brep,
    map: &dyn SpaceMap,
    aim: Length,
    cx: &mut Cx<'_>,
) -> Result<Featured<NoItems>, WarpError> {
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
    // The body keeps its topology, so it may touch itself along a line only where it did already.
    let contacts = if done.body.edges().any(|e| e.fins().len() > 2) {
        Contacts::Radial
    } else {
        Contacts::Refused
    };
    Featured::prove_since(body, done, cx, contacts).map_err(WarpError::Contract)
}
