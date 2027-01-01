// Written for solidcorex. Apache-2.0.
//! [`warp`] against closed forms, and what it says changed.

#![allow(clippy::unwrap_used)]

use scx_brep::op::{Cx, NoTrace, Outcome, Scratch, Settings};
use scx_brep::{Brep, Document};
use scx_check::{Class, Scope, check};
use scx_deform::space::bend::{BendMap, Limit};
use scx_deform::space::lattice::LatticeMap;
use scx_deform::space::law::{Continuity, Law};
use scx_deform::space::taper::TaperMap;
use scx_deform::space::twist::TwistMap;
use scx_deform::{MapFault, MorphError, MorphRefusal, SpaceMap};
use scx_make::{Span, extrude_sheet};
use scx_mass::{RelAccuracy, area, volume};
use scx_num::budget::{Budget, Stop};
use scx_num::fmath;
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_num::vector2d::Point2;
use scx_planar::{Polycurve, Segment};
use scx_testkit::bodies::made;
use scx_warp::{WarpError, Warped, warp};

const SIZE: [f64; 3] = [60.0, 20.0, 10.0];

fn with_cx<T>(f: impl FnOnce(&mut Cx<'_>) -> T) -> T {
    let doc = Document::default();
    let (settings, stop, mut scratch) = (Settings::new(), Stop::new(), Scratch::new());
    f(&mut Cx::new(&doc, &settings, &mut scratch, &stop, &NoTrace))
}

fn moved(body: &Brep, map: &dyn SpaceMap) -> Result<Warped, WarpError> {
    with_cx(|cx| warp(body, map, Length::from_mm(0.01), cx))
}

/// A block about the world's origin, warped: the block, and what came of it.
fn warped(map: &dyn SpaceMap) -> (Brep, Result<Warped, WarpError>) {
    let doc = Document::default();
    let block = made::block(&Frame::WORLD, SIZE.map(Length::from_mm), &doc)
        .unwrap()
        .body;
    let out = moved(&block, map);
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
    let (body, changes) = (out.body(), out.changes());
    assert!(out.solid().is_some());
    assert!((vol(body) - vol(&block)).abs() < 1e-3 * vol(&block));
    // Each of the four sides in three; the two ends whole.
    assert_eq!(body.faces().count(), 14);
    assert_eq!(changes.faces.split.len(), 4);
    for f in block.faces() {
        assert!(
            !changes.faces.kept(f.id()).is_empty(),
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

/// The flat sheet 60 long along x and 20 wide along z, about the origin in the plane y = 0.
fn strip() -> Brep {
    let line = Segment::line(Point2::new(-30.0, 0.0), Point2::new(30.0, 0.0));
    let chain = Polycurve::new(vec![line], Document::default().resolution()).unwrap();
    let span = Span::new(Length::from_mm(-10.0), Length::from_mm(10.0));
    with_cx(|cx| extrude_sheet(&chain, &Frame::WORLD, span, cx))
        .unwrap()
        .body
}

/// [`strip`] moved by `map`: a sheet that the full check finds sound, its faces and its area.
fn strip_moved(map: &dyn SpaceMap) -> (usize, f64) {
    let out = moved(&strip(), map).unwrap();
    assert!(matches!(out, Warped::Sheet(_)) && out.solid().is_none());
    let found = with_cx(|cx| check(out.body(), cx, Scope::Full)).unwrap();
    assert_eq!((found.class, found.list), (Class::Sheet, vec![]));
    let acc = RelAccuracy::new(1e-9).unwrap();
    let (mut scratch, mut budget) = (Scratch::new(), Budget::unlimited());
    let area = area(out.body(), acc, &mut scratch, &mut budget, &Stop::new()).unwrap();
    (out.body().faces().count(), area.value)
}

fn near(got: f64, want: f64, rel: f64) {
    assert!((got - want).abs() <= rel * want, "{got} against {want}");
}

#[test]
fn a_sheet_bent_on_its_neutral_plane_keeps_its_area() {
    let bend = BendMap::new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 40.0).unwrap();
    let (faces, area) = strip_moved(&bend);
    assert_eq!(faces, 1);
    near(area, 1200.0, 1e-9);
    let ends = [-15.0, 15.0].map(|x| Limit::Point { at: [x, 0.0, 0.0] });
    let (faces, area) = strip_moved(&bend.limited(&ends).unwrap());
    assert_eq!(faces, 3);
    near(area, 1200.0, 1e-9);
}

/// The middle half becomes a helicoid, `x` and `s` across it: `dA = sqrt(1 + (k s)^2) dx ds`.
#[test]
fn a_sheet_twisted_between_its_ends_has_a_helicoids_area() {
    let (turn, long) = (0.6, 30.0);
    let map = TwistMap::new([-15.0, 0.0, 0.0], [1.0, 0.0, 0.0], long, turn).unwrap();
    let (faces, area) = strip_moved(&map);
    assert_eq!(faces, 3);
    let (k, r): (f64, f64) = (turn / long, 10.0);
    let across = r * fmath::hypot(k * r, 1.0) + fmath::asinh(k * r) / k;
    near(area, 600.0 + long * across, 1e-5);
}

#[test]
fn a_tapered_sheet_is_a_trapezoid_and_a_lattice_bulges_one() {
    let taper = TaperMap::new([-30.0, 0.0, 0.0], [1.0, 0.0, 0.0], 60.0, 0.5).unwrap();
    let (faces, area) = strip_moved(&taper);
    assert_eq!(faces, 1);
    near(area, 900.0, 1e-6);
    let (lo, hi) = ([-30.0, -5.0, -10.0], [30.0, 5.0, 10.0]);
    let mut cage = LatticeMap::new(lo, hi, [3; 3], [4; 3]).unwrap();
    for i in 1..3 {
        for j in 0..4 {
            cage.move_control_point(i, j, 2, [0.0, 4.0, 0.0]);
        }
    }
    let (faces, area) = strip_moved(&cage);
    assert_eq!(faces, 1);
    assert!(area > 1200.0 && area < 1300.0, "{area}");
}
