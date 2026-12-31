// Written for solidcorex. Apache-2.0.
//! [`warp`] against closed forms, and what it says changed.

#![allow(clippy::unwrap_used)]

use scx_brep::op::{Cx, NoTrace, Scratch, Settings};
use scx_brep::{Brep, Document};
use scx_deform::space::bend::{BendMap, Limit};
use scx_deform::space::law::{Continuity, Law};
use scx_deform::space::twist::TwistMap;
use scx_deform::{MapFault, MorphError, MorphRefusal, SpaceMap};
use scx_mass::{RelAccuracy, volume};
use scx_num::budget::{Budget, Stop};
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_testkit::bodies::made;
use scx_warp::{WarpError, warp};

const SIZE: [f64; 3] = [60.0, 20.0, 10.0];

/// A block about the world's origin, warped: the block, and what came of it.
fn warped(
    map: &dyn SpaceMap,
) -> (
    Brep,
    Result<scx_warp::Featured<scx_deform::NoItems>, WarpError>,
) {
    let doc = Document::default();
    let block = made::block(&Frame::WORLD, SIZE.map(Length::from_mm), &doc)
        .unwrap()
        .body;
    let (settings, stop, mut scratch) = (Settings::new(), Stop::new(), Scratch::new());
    let mut cx = Cx::new(&doc, &settings, &mut scratch, &stop, &NoTrace);
    let out = warp(&block, map, Length::from_mm(0.01), &mut cx);
    (block, out)
}

fn vol(b: &Brep) -> f64 {
    let acc = RelAccuracy::new(1e-9).unwrap();
    let (mut scratch, mut budget) = (Scratch::new(), Budget::unlimited());
    volume(b, acc, &mut scratch, &mut budget, &Stop::new())
        .unwrap()
        .value
}

/// The middle of the block along x: a limit there is inside it wherever the block starts.
fn middle(block: &Brep) -> [f64; 3] {
    let b = block.bounding_box().unwrap();
    let (lo, hi) = (b.min(), b.max());
    [lo.x, lo.y, lo.z]
        .into_iter()
        .zip([hi.x, hi.y, hi.z])
        .map(|(a, b)| f64::midpoint(a, b))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

#[test]
fn a_twist_that_ends_inside_the_body_splits_its_sides_and_keeps_its_volume() {
    let (block, _) = warped(&TwistMap::new([0.0; 3], [1.0, 0.0, 0.0], 10.0, 0.1).unwrap());
    let c = middle(&block);
    let ease = Law::eased(Continuity::Tangent, Continuity::Tangent);
    let start = [c[0] - 15.0, c[1], c[2]];
    let map = TwistMap::with_law(start, [1.0, 0.0, 0.0], 30.0, 0.6, ease).unwrap();
    let out = warped(&map).1.unwrap();
    let body = out.body.body();
    assert!((vol(body) - vol(&block)).abs() < 1e-3 * vol(&block));
    // Each of the four sides in three; the two ends whole.
    assert_eq!(body.faces().count(), 14);
    assert_eq!(out.changes.faces.split.len(), 4);
    for f in block.faces() {
        assert!(
            !out.changes.faces.kept(f.id()).is_empty(),
            "{:?} is lost",
            f.id()
        );
    }
}

#[test]
fn a_bend_tighter_than_the_part_is_refused_in_the_maps_words() {
    let (block, _) = warped(&TwistMap::new([0.0; 3], [1.0, 0.0, 0.0], 10.0, 0.1).unwrap());
    let c = middle(&block);
    let bend = BendMap::new(c, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 4.0).unwrap();
    let ends = [-3.0, 3.0].map(|x| Limit::Point {
        at: [c[0] + x, c[1], c[2]],
    });
    let got = warped(&bend.limited(&ends).unwrap()).1;
    let Err(WarpError::Deform(MorphError::Refused(MorphRefusal::Map(MapFault { reason, .. })))) =
        got
    else {
        unreachable!("the axis runs through the part")
    };
    assert!(reason.contains("tighter than the part"), "{reason}");
}
