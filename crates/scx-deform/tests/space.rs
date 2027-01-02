// Written for solidcorex. Apache-2.0.
//! Bodies moved by the maps of this crate against closed forms: a twist keeps the volume; a bend
//! scales it by the mean distance from its axis (Pappus); a taper by the mean square of its
//! scale; a lattice by the integral of its Jacobian determinant. The contract holds on every
//! result, and flat faces the map keeps flat stay planes.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]

use scx_boolean::{BooleanOp, Tool, boolean, split_faces};
use scx_brep::op::{Cx, NoTrace, Scratch, Settings};
use scx_brep::{Brep, Document};
use scx_check::{Contacts, contract};
use scx_deform::space::bend::{BendMap, Limit};
use scx_deform::space::lattice::LatticeMap;
use scx_deform::space::law::{Continuity, Law};
use scx_deform::space::taper::TaperMap;
use scx_deform::space::twist::TwistMap;
use scx_deform::{MorphError, MorphRefusal, SpaceMap, deform_space};
use scx_mass::{RelAccuracy, volume};
use scx_num::budget::{Budget, Stop};
use scx_num::cert::Basis;
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_num::vector3d::Vec3;
use scx_surface::{Plane, Surface};
use scx_testkit::bodies::made;

const X: [f64; 3] = [1.0, 0.0, 0.0];
const Y: [f64; 3] = [0.0, 1.0, 0.0];
const Z: [f64; 3] = [0.0, 0.0, 1.0];
/// The size of the block every test starts from, its low corner at the origin.
const SIZE: [f64; 3] = [60.0, 20.0, 10.0];
/// The bore's radius, through the block's middle along z.
const BORE: f64 = 4.0;
const WHOLE: f64 = SIZE[0] * SIZE[1] * SIZE[2];

fn mm(x: f64) -> Length {
    Length::from_mm(x)
}

fn with<T>(f: impl FnOnce(&mut Cx<'_>) -> T) -> T {
    let doc = Document::default();
    let (settings, stop, mut scratch) = (Settings::new(), Stop::new(), Scratch::new());
    f(&mut Cx::new(&doc, &settings, &mut scratch, &stop, &NoTrace))
}

fn block() -> Brep {
    let b = made::block(&Frame::WORLD, SIZE.map(mm), &Document::default())
        .unwrap()
        .body;
    let lo = b.bounding_box().unwrap().min();
    let to = scx_num::math::Affine::translation(Vec3::new(-lo.x, -lo.y, -lo.z));
    let mut d = b.edit();
    d.transform(&to, &Document::default()).unwrap();
    with(|cx| scx_deform_free(d, cx))
}

fn scx_deform_free(d: scx_brep::Draft, cx: &mut Cx<'_>) -> Brep {
    d.finish(cx.doc).unwrap().0
}

fn bored() -> Brep {
    let at = Frame::new(
        Vec3::new(SIZE[0] / 2.0, SIZE[1] / 2.0, -5.0).to_point(),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 0.0),
    )
    .unwrap();
    let drill = made::cylinder(&at, mm(BORE), mm(SIZE[2] + 10.0), &Document::default())
        .unwrap()
        .body;
    with(|cx| {
        boolean(&block(), &drill, BooleanOp::Subtract, cx)
            .unwrap()
            .body
    })
}

fn vol(b: &Brep) -> f64 {
    let acc = RelAccuracy::new(1e-9).unwrap();
    volume(
        b,
        acc,
        &mut Scratch::new(),
        &mut Budget::unlimited(),
        &Stop::new(),
    )
    .unwrap()
    .value
}

/// `body` moved by `map`, checked, with its time and proofs printed.
fn run(name: &str, body: &Brep, map: &dyn SpaceMap, cuts: &[Plane], aim: f64) -> Brep {
    judged(name, |cx| {
        let body = if cuts.is_empty() {
            body.clone()
        } else {
            let tools: Vec<Surface> = cuts.iter().map(|c| Surface::Plane(*c)).collect();
            let tools: Vec<Tool<'_>> = tools.iter().map(Tool::Surface).collect();
            let faces: Vec<_> = body.faces().map(scx_brep::Face::id).collect();
            split_faces(body, &faces, &tools, cx).unwrap().body
        };
        deform_space(&body, map, mm(aim), cx).map(|d| d.body)
    })
}

fn judged(name: &str, make: impl FnOnce(&mut Cx<'_>) -> Result<Brep, MorphError>) -> Brep {
    let out = with(|cx| make(cx).unwrap_or_else(|e| panic!("{name}: {e}")));
    with(|cx| {
        contract(&out, cx, Contacts::Refused).unwrap_or_else(|e| panic!("{name}: contract {e:?}"))
    });
    let found = with(|cx| scx_check::check(&out, cx, scx_check::Scope::Full).unwrap());
    assert!(found.list.is_empty(), "{name}: {:?}", found.list);
    let (mut yes, mut no, mut worst) = (0, 0, 0.0_f64);
    let uses = out.faces().flat_map(|f| {
        f.uses()
            .filter_map(|u| u.record().bound.as_deref().copied())
            .collect::<Vec<_>>()
    });
    for r in uses.chain(out.edges().filter_map(|e| e.accuracy().copied())) {
        worst = worst.max(r.acc.length().mm());
        if matches!(r.basis, Basis::Certified(_)) {
            yes += 1;
        } else {
            no += 1;
        }
    }
    eprintln!(
        "{name}: {} faces ({} flat), {yes} proved {no} sampled, worst {worst:.2e}",
        out.faces().count(),
        flat(&out)
    );
    out
}

fn flat(b: &Brep) -> usize {
    b.faces()
        .filter(|f| matches!(f.surface(), Surface::Plane(_)))
        .count()
}

/// The share of the volume a fit within a quarter of 0.01 mm all over these bodies' skin may
/// take or add.
const FIT: f64 = 1e-3;

#[track_caller]
fn near(got: f64, want: f64, rel: f64) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "volume {got}, want {want}"
    );
}

fn corners() -> ([f64; 3], [f64; 3]) {
    ([0.0; 3], SIZE)
}

#[test]
fn a_twist_keeps_the_volume_and_its_ends_flat() {
    let map = TwistMap::new([0.0, 10.0, 5.0], X, 60.0, 1.2).unwrap();
    let out = run("twist block", &block(), &map, &[], 0.01);
    near(vol(&out), WHOLE, FIT);
    assert_eq!(flat(&out), 2);
    let (b, v) = (bored(), vol(&bored()));
    near(vol(&run("twist bored", &b, &map, &[], 0.01)), v, FIT);
}

#[test]
fn a_twist_between_limits_splits_the_sides_and_keeps_the_rest_rigid() {
    let ease = Law::eased(Continuity::Tangent, Continuity::Tangent);
    let map = TwistMap::with_law([10.0, 10.0, 5.0], X, 35.0, -0.9, ease).unwrap();
    let (lo, hi) = corners();
    let cuts = map.cut_planes(lo, hi);
    assert_eq!(cuts.len(), 2);
    let (b, v) = (bored(), vol(&bored()));
    let out = run("twist limits", &b, &map, &cuts, 0.01);
    near(vol(&out), v, FIT);
    // Both ends and the four sides of each rigid part.
    assert!(flat(&out) >= 10, "{} flat", flat(&out));
}

#[test]
fn a_bend_scales_the_volume_by_the_mean_distance_from_its_axis() {
    // The neutral plane is the block's underside; the axis lies 40 above it.
    let map = BendMap::new([30.0, 0.0, 0.0], Z, Y, 40.0).unwrap();
    let factor = 1.0 - (SIZE[2] / 2.0) / 40.0;
    near(
        vol(&run("bend block", &block(), &map, &[], 0.01)),
        WHOLE * factor,
        1e-6,
    );
    let v = vol(&bored());
    near(
        vol(&run("bend bored", &bored(), &map, &[], 0.01)),
        v * factor,
        FIT,
    );
}

#[test]
fn a_bend_between_limits_leaves_both_ends_straight() {
    let limits = [
        Limit::Point {
            at: [15.0, 0.0, 0.0],
        },
        Limit::Point {
            at: [45.0, 0.0, 0.0],
        },
    ];
    let map = BendMap::new([30.0, 0.0, 0.0], Z, Y, 25.0)
        .unwrap()
        .limited(&limits)
        .unwrap();
    let (lo, hi) = corners();
    let cuts = map.cut_planes(lo, hi);
    assert_eq!(cuts.len(), 2);
    let factor = 1.0 - (SIZE[2] / 2.0) / 25.0;
    let out = run("bend limits", &block(), &map, &cuts, 0.01);
    near(vol(&out), WHOLE * (0.5 + 0.5 * factor), FIT);
    assert!(flat(&out) >= 10, "{} flat", flat(&out));
    run("bend limits bored", &bored(), &map, &cuts, 0.01);
}

#[test]
fn a_taper_scales_the_volume_by_the_mean_square_of_its_scale() {
    let k = 0.4;
    let map = TaperMap::new([0.0, 10.0, 5.0], X, 60.0, k).unwrap();
    let out = run("taper block", &block(), &map, &[], 0.01);
    near(vol(&out), WHOLE * (1.0 + k + k * k) / 3.0, FIT);
    assert_eq!(flat(&out), 2 + 4 * usize::from(flat(&out) == 6));
    let slope = (k - 1.0) / 60.0;
    let mid = 1.0 + slope * 30.0;
    let hole = std::f64::consts::PI
        * BORE
        * BORE
        * SIZE[2]
        * (mid * mid + slope * slope * BORE * BORE / 4.0);
    let out = run("taper bored", &bored(), &map, &[], 0.01);
    near(vol(&out), WHOLE * (1.0 + k + k * k) / 3.0 - hole, FIT);
}

fn lattice(count: [usize; 3]) -> LatticeMap {
    let (lo, hi) = corners();
    LatticeMap::new(lo, hi, [3; 3], count).unwrap()
}

/// The integral of the lattice's Jacobian determinant over the block (three-point Gauss on
/// cells that end at every knot).
fn swept(map: &LatticeMap) -> f64 {
    const G: [(f64, f64); 3] = [
        (-0.774_596_669_241_483_4, 5.0 / 18.0),
        (0.0, 8.0 / 18.0),
        (0.774_596_669_241_483_4, 5.0 / 18.0),
    ];
    let n = 12_usize;
    let at = |i: usize, g: f64| (i as f64 + 0.5 + 0.5 * g) / n as f64;
    let mut sum = 0.0;
    for i in 0..n * n * n {
        let c = [i / (n * n), i / n % n, i % n];
        for (gx, wx) in G {
            for (gy, wy) in G {
                for (gz, wz) in G {
                    let p = [
                        at(c[0], gx) * SIZE[0],
                        at(c[1], gy) * SIZE[1],
                        at(c[2], gz) * SIZE[2],
                    ];
                    sum += wx * wy * wz * map.det_at(p);
                }
            }
        }
    }
    sum * WHOLE / (n * n * n) as f64
}

#[test]
fn a_lattice_moves_the_volume_its_jacobian_says() {
    let mut map = lattice([5, 4, 4]);
    for j in 0..4 {
        for k in 0..4 {
            map.move_control_point(2, j, k, [0.0, 0.0, 9.0]);
            map.move_control_point(4, j, k, [2.0, 1.5 * j as f64, -4.0]);
        }
    }
    map.move_control_point(1, 1, 3, [0.0, 0.0, 5.0]);
    near(
        vol(&run("lattice block", &block(), &map, &[], 0.01)),
        swept(&map),
        FIT,
    );
    run("lattice bored", &bored(), &map, &[], 0.01);
    let still = run("lattice still", &bored(), &lattice([4, 4, 4]), &[], 0.01);
    near(vol(&still), vol(&bored()), 1e-12);
}

/// The cylinder faces of a body.
fn round(b: &Brep) -> usize {
    b.faces()
        .filter(|f| matches!(f.surface(), Surface::Cylinder(_)))
        .count()
}

/// A rod split along its length into four quarters, its axis along x through (5, 3, 2).
fn quartered_rod(cx: &mut Cx<'_>) -> Brep {
    let rod = made::cylinder(&lying(), mm(2.0), mm(30.0), cx.doc)
        .unwrap()
        .body;
    let o = Vec3::new(5.0, 3.0, 2.0).to_point();
    let across = [Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 0.0)];
    let tools: Vec<Surface> = across
        .iter()
        .map(|n| {
            Surface::Plane(Plane::new(
                Frame::new(o, *n, Vec3::new(1.0, 0.0, 0.0)).unwrap(),
            ))
        })
        .collect();
    let tools: Vec<Tool<'_>> = tools.iter().map(Tool::Surface).collect();
    let faces: Vec<_> = rod.faces().map(scx_brep::Face::id).collect();
    split_faces(&rod, &faces, &tools, cx).unwrap().body
}

#[test]
fn a_twist_keeps_a_cylinder_about_its_own_axis_exact() {
    let rod = with(quartered_rod);
    let quarters = round(&rod);
    assert_eq!(quarters, 4, "the rod's side in four quarters");
    let v = vol(&rod);
    // A whole turn and a half over the rod's length, about its own axis.
    let own = TwistMap::new([5.0, 3.0, 2.0], X, 30.0, 9.0).unwrap();
    let out = run("twisted rod", &rod, &own, &[], 0.01);
    assert_eq!(round(&out), quarters, "each quarter stays a cylinder");
    near(vol(&out), v, 1e-9);
    // About a parallel axis 1 mm off its own, the side is fitted.
    let off = TwistMap::new([5.0, 4.0, 2.0], X, 30.0, 1.0).unwrap();
    let out = run("rod twisted off its axis", &rod, &off, &[], 0.01);
    assert_eq!(round(&out), 0, "fitted");
    near(vol(&out), v, FIT);
}

/// Every map on bodies of each kind of face, and on one a map has already moved.
fn everywhere(name: &str, body: &Brep) {
    let v = vol(body);
    let b = body.bounding_box().unwrap();
    let (lo, hi) = (b.min(), b.max());
    let (lo, hi) = ([lo.x, lo.y, lo.z], [hi.x, hi.y, hi.z]);
    let mid = [0, 1, 2].map(|a| (lo[a] + hi[a]) / 2.0);
    let long = hi[0] - lo[0];
    let twist = TwistMap::new([lo[0], mid[1], mid[2]], X, long, 1.0).unwrap();
    near(
        vol(&run(&format!("{name} twist"), body, &twist, &[], 0.01)),
        v,
        FIT,
    );
    let taper = TaperMap::new([lo[0], mid[1], mid[2]], X, long, 0.6).unwrap();
    run(&format!("{name} taper"), body, &taper, &[], 0.01);
    let bend = BendMap::new([mid[0], mid[1], lo[2]], Z, Y, 2.0 * (hi[2] - lo[2])).unwrap();
    run(&format!("{name} bend"), body, &bend, &[], 0.01);
    let mut cage = LatticeMap::around(lo, hi, 0.02, [3; 3], [5, 4, 4]).unwrap();
    for j in 0..4 {
        cage.move_control_point(2, j, 3, [0.0, 0.0, 0.3 * (hi[2] - lo[2])]);
    }
    run(&format!("{name} lattice"), body, &cage, &[], 0.01);
}

fn lying() -> Frame {
    // The axis along x, so the bend runs along the body.
    Frame::new(
        Vec3::new(5.0, 3.0, 2.0).to_point(),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    )
    .unwrap()
}

#[test]
fn cylinder_and_cone() {
    let doc = Document::default();
    everywhere(
        "cylinder",
        &made::cylinder(&lying(), mm(8.0), mm(50.0), &doc)
            .unwrap()
            .body,
    );
    everywhere(
        "frustum",
        &made::cone(&lying(), [mm(8.0), mm(5.0)], mm(40.0), &doc)
            .unwrap()
            .body,
    );
}

#[test]
fn pointed_cone() {
    everywhere(
        "cone",
        &made::cone(&lying(), [mm(8.0), mm(0.0)], mm(30.0), &Document::default())
            .unwrap()
            .body,
    );
}

#[test]
fn ball() {
    everywhere(
        "sphere",
        &made::sphere(&Frame::WORLD, mm(12.0), &Document::default())
            .unwrap()
            .body,
    );
}

#[test]
fn ring() {
    everywhere(
        "torus",
        &made::torus(&Frame::WORLD, mm(20.0), mm(5.0), &Document::default())
            .unwrap()
            .body,
    );
}

#[test]
fn after_another() {
    let twist = TwistMap::new([0.0, 10.0, 5.0], X, 60.0, 0.6).unwrap();
    everywhere("twisted", &run("first twist", &bored(), &twist, &[], 0.01));
}

#[test]
fn a_face_across_a_limit_is_refused_by_name() {
    let limit = Limit::Point {
        at: [45.0, 0.0, 0.0],
    };
    let bend = BendMap::new([30.0, 0.0, 0.0], Z, Y, 40.0).unwrap();
    let map = bend.limited(&[limit]).unwrap();
    let body = block();
    let got = with(|cx| deform_space(&body, &map, mm(0.01), cx).map(|_| ()));
    let Err(MorphError::Refused(MorphRefusal::Creased { face })) = got else {
        panic!("{got:?}")
    };
    assert!(body.face(face).is_some());
}

/// The maps extend the closed-form ones: with no limits and an even law they are those maps.
#[test]
fn the_unlimited_bend_and_the_even_twist_are_the_closed_form_maps() {
    use scx_num::vector3d::Point3;
    use scx_surface::{Bend, Twist, VolumeMap};
    let bend = Bend::new(
        Frame::new(
            Point3::new(30.0, 0.0, 40.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
        )
        .unwrap(),
        mm(40.0),
    )
    .unwrap();
    let twist = Twist::new(
        Frame::new(
            Point3::new(0.0, 10.0, 5.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap(),
        mm(300.0),
    )
    .unwrap();
    let turn = 60.0 / 300.0 * core::f64::consts::TAU;
    let ours: [(&dyn SpaceMap, VolumeMap); 2] = [
        (&BendMap::from(bend), VolumeMap::Bend(bend)),
        (
            &TwistMap::new([0.0, 10.0, 5.0], X, 60.0, turn).unwrap(),
            VolumeMap::Twist(twist),
        ),
    ];
    for (map, exact) in ours {
        for p in [[1.0, 2.0, 3.0], [30.0, 20.0, 10.0], [59.0, 0.5, 9.0]] {
            let p = Point3::new(p[0], p[1], p[2]);
            let apart = map.map_point(p).unwrap().distance(exact.map(p));
            assert!(apart < 1e-12, "{apart}");
        }
    }
}

/// A bore's wall closes on itself, and says so: a round along its rim reads across the seam.
#[test]
fn a_bores_moved_wall_still_closes_on_itself() {
    use scx_nurbs_surface::ParamAxis;
    let map = BendMap::new([30.0, 0.0, 0.0], Z, Y, 40.0).unwrap();
    let out = run("bend bored", &bored(), &map, &[], 0.01);
    let closed = out.faces().any(|f| {
        matches!(f.surface(), Surface::Nurbs(n)
            if n.period(ParamAxis::U).is_some() || n.period(ParamAxis::V).is_some())
    });
    assert!(closed);
}

/// The wall of a bore bent whole, which has no exact image, as the net of the kernel's
/// certified fit, closed across its seam: one plain net with a period, no procedural face, and
/// its edges' gaps certified within the aim.
fn bent_bore(aim: f64) -> Brep {
    let map = BendMap::new([30.0, 0.0, 0.0], Z, Y, 40.0).unwrap();
    run("bend bored", &bored(), &map, &[], aim)
}

/// The wall of a bore inside a bend is the kernel's fit of its image, kept as a plain net that
/// closes across the seam, and its edges' gaps are certified within the aim.
#[test]
fn a_bore_inside_a_bend_is_a_closed_net_of_the_kernels_fit() {
    use scx_nurbs_surface::ParamAxis;
    let aim = 0.01;
    let out = bent_bore(aim);
    assert!(
        !out.faces()
            .any(|f| matches!(f.surface(), Surface::Procedural(_)))
    );
    let walls: Vec<_> = out
        .faces()
        .filter(|f| {
            matches!(f.surface(), Surface::Nurbs(n)
            if n.period(ParamAxis::U).is_some() || n.period(ParamAxis::V).is_some())
        })
        .collect();
    assert_eq!(walls.len(), 1);
    for u in walls.iter().flat_map(|f| f.uses()) {
        let r = u.record().bound.as_deref().copied().unwrap();
        assert!(matches!(r.basis, Basis::Certified(_)), "{r:?}");
        assert!(r.acc.length().mm() < aim, "{r:?}");
    }
}

/// A whole torus inside a bend closes in both directions: its one face is a plain net with a
/// period each way, and the moved body passes the contract and the checks.
#[test]
fn a_torus_inside_a_bend_closes_both_ways() {
    use scx_nurbs_surface::ParamAxis;
    let torus = made::torus(&Frame::WORLD, mm(20.0), mm(5.0), &Document::default())
        .unwrap()
        .body;
    let map = BendMap::new([0.0, 0.0, 0.0], Z, Y, 60.0).unwrap();
    let out = run("bend torus", &torus, &map, &[], 0.01);
    let nets: Vec<_> = out
        .faces()
        .filter_map(|f| match f.surface() {
            Surface::Nurbs(n) => Some(n.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(nets.len(), 1, "{} faces", out.faces().count());
    assert!(
        nets.iter()
            .all(|n| n.period(ParamAxis::U).is_some() && n.period(ParamAxis::V).is_some())
    );
}

/// Between its ends an even twist is the kernel's twist: the two move every point alike, on
/// an axis at a slant, and a box past an end has no closed form.
#[test]
fn an_even_twist_is_the_kernels_twist_between_its_ends() {
    let (at, axis) = ([3.0, -2.0, 1.0], [0.3, 1.0, -0.4]);
    let twist = TwistMap::new(at, axis, 50.0, 1.3).unwrap();
    let inside: scx_deform::space::Box3 = [(-8.0, 8.0), (4.0, 30.0), (-6.0, 6.0)];
    let Some(kernel) = twist.volume_over(inside) else {
        panic!("no closed form inside the twist");
    };
    for i in 0..5 {
        for j in 0..5 {
            let p = scx_num::vector3d::Point3::new(
                -6.0 + 3.0 * f64::from(i),
                6.0 + 5.0 * f64::from(j),
                -4.0 + 2.0 * f64::from(i + j) / 2.0,
            );
            let (ours, theirs) = (twist.map_point(p).unwrap(), kernel.map(p));
            assert!(
                ours.distance(theirs) < 1e-12,
                "{p:?}: {ours:?} and {theirs:?}"
            );
        }
    }
    let past: scx_deform::space::Box3 = [(-8.0, 8.0), (40.0, 70.0), (-6.0, 6.0)];
    assert!(twist.volume_over(past).is_none());
    let eased = TwistMap::with_law(
        at,
        axis,
        50.0,
        1.3,
        Law::eased(Continuity::Tangent, Continuity::Tangent),
    )
    .unwrap();
    assert!(eased.volume_over(inside).is_none());
    // Eased at neither end, as SolidCraft builds its default twist: the even law.
    let plain = TwistMap::with_law(
        at,
        axis,
        50.0,
        1.3,
        Law::eased(Continuity::Position, Continuity::Position),
    )
    .unwrap();
    assert!(plain.volume_over(inside).is_some());
}

/// A steady twist turns by nothing at its zero, not at its start: it is the kernel's twist
/// about that zero, the same turn at every point.
#[test]
fn a_steady_twist_is_the_kernels_twist_about_its_zero() {
    let (at, axis) = ([3.0, -2.0, 1.0], [0.3, 1.0, -0.4]);
    let len = (0.09_f64 + 1.0 + 0.16).sqrt();
    let zero = Limit::Point {
        at: [
            at[0] + 6.0 * 0.3 / len,
            at[1] + 6.0 / len,
            at[2] - 6.0 * 0.4 / len,
        ],
    };
    let twist = TwistMap::steady(at, axis, &zero, 1.3, 50.0, &[], [-10.0, 60.0]).unwrap();
    let inside: scx_deform::space::Box3 = [(-8.0, 8.0), (4.0, 30.0), (-6.0, 6.0)];
    let Some(kernel) = twist.volume_over(inside) else {
        panic!("no closed form inside the steady twist");
    };
    for i in 0..5 {
        for j in 0..5 {
            let p = scx_num::vector3d::Point3::new(
                -6.0 + 3.0 * f64::from(i),
                6.0 + 5.0 * f64::from(j),
                -4.0 + 2.0 * f64::from(i + j) / 2.0,
            );
            let (ours, theirs) = (twist.map_point(p).unwrap(), kernel.map(p));
            assert!(
                ours.distance(theirs) < 1e-12,
                "{p:?}: {ours:?} and {theirs:?}"
            );
        }
    }
}

/// A bored block twisted whole: the bore's wall is the kernel's fit of its image, a plain net
/// closed across its seam, and the twist keeps the volume.
#[test]
fn a_bore_inside_a_twist_is_a_closed_net_of_the_kernels_fit() {
    use scx_nurbs_surface::ParamAxis;
    let twist = TwistMap::new([0.0, SIZE[1] / 2.0, SIZE[2] / 2.0], X, SIZE[0], 0.8).unwrap();
    let body = bored();
    let out = run("twist bored", &body, &twist, &[], 0.01);
    let walls = out
        .faces()
        .filter(|f| {
            matches!(f.surface(), Surface::Nurbs(n)
            if n.period(ParamAxis::U).is_some() || n.period(ParamAxis::V).is_some())
        })
        .count();
    assert_eq!(walls, 1);
    near(vol(&out), vol(&body), FIT);
}

/// A bar twisted whole, then bent: the twist's nets go through the bend by `refit_surface`, and
/// stay small. Sent to the kernel's fit, the bend took a minute and made nets of up to 331 x 13.
#[test]
fn a_twisted_bars_nets_stay_small_through_a_bend() {
    let bar = made::block(
        &Frame::WORLD,
        [40.0, 10.0, 10.0].map(mm),
        &Document::default(),
    )
    .unwrap()
    .body;
    let b = bar.bounding_box().unwrap();
    let (lo, hi) = (b.min(), b.max());
    let mid = [
        (lo.x + hi.x) / 2.0,
        (lo.y + hi.y) / 2.0,
        (lo.z + hi.z) / 2.0,
    ];
    let twist = TwistMap::new(
        [lo.x, mid[1], mid[2]],
        X,
        40.0,
        core::f64::consts::FRAC_PI_2,
    )
    .unwrap();
    let twisted = run("twist bar", &bar, &twist, &[], 0.01);
    let bend = BendMap::new(mid, Z, Y, 40.0).unwrap();
    let bent = run("bend twisted bar", &twisted, &bend, &[], 0.01);
    let most = bent
        .faces()
        .filter_map(|f| match f.surface() {
            Surface::Nurbs(n) => Some(n.points().nrows() * n.points().ncols()),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    assert!(
        most > 0 && most <= 400,
        "the largest net has {most} control points"
    );
    // The twist keeps each section and its centroid on the bar's axis, so by Pappus the bend
    // gives the twisted bar the volume it gives the straight one.
    let straight = run("bend bar", &bar, &bend, &[], 0.01);
    near(vol(&bent), vol(&straight), FIT);
}

/// Later features on a bent bore's wall: a drill across it, a slot through it, a twist and a
/// second bend. Each was refused, or never ended, while the wall was a procedural face.
#[test]
fn a_bent_bores_wall_takes_later_features() {
    let bent = bent_bore(0.01);
    let wall = bent
        .faces()
        .find(|f| matches!(f.surface(), Surface::Nurbs(_)))
        .and_then(scx_brep::Face::bounding_box)
        .unwrap();
    let (lo, hi) = (wall.min(), wall.max());
    let (cx, cy, half) = (
        (lo.x + hi.x) / 2.0,
        (lo.y + hi.y) / 2.0,
        (hi.x - lo.x) / 2.0,
    );
    let cylinder = |at: [f64; 3], along: [f64; 3], r: f64, h: f64| {
        let x = if along[0].abs() > 0.9 { Y } else { X };
        let frame = Frame::new(
            Vec3::new(at[0], at[1], at[2]).to_point(),
            Vec3::new(along[0], along[1], along[2]),
            Vec3::new(x[0], x[1], x[2]),
        )
        .unwrap();
        made::cylinder(&frame, mm(r), mm(h), &Document::default())
            .unwrap()
            .body
    };
    let before = vol(&bent);
    let cut = |name: &str, tool: &Brep| {
        let out = judged(name, |cx| {
            boolean(&bent, tool, BooleanOp::Subtract, cx)
                .map(|d| d.body)
                .map_err(|e| panic!("{name}: {e:?}"))
        });
        let after = vol(&out);
        assert!(after < before, "{name}: {after} from {before}");
    };
    cut(
        "drill across the wall",
        &cylinder([cx + half, cy, lo.z - 5.0], Z, 1.0, hi.z - lo.z + 10.0),
    );
    cut(
        "slot through the wall",
        &cylinder(
            [cx - half - 3.0, cy, (lo.z + hi.z) / 2.0],
            X,
            0.5,
            2.0 * half + 6.0,
        ),
    );
    let whole = bent.bounding_box().unwrap();
    let (wlo, whi) = (
        whole.min().to_vec().to_array(),
        whole.max().to_vec().to_array(),
    );
    let mid = [0, 1, 2].map(|i| (wlo[i] + whi[i]) / 2.0);
    let twist = TwistMap::new(mid, X, 100.0, 0.5).unwrap();
    let cuts = twist.cut_planes(wlo, whi);
    near(
        vol(&run("twist after bend", &bent, &twist, &cuts, 0.01)),
        before,
        1e-3,
    );
    let again = BendMap::new(mid, Z, X, 60.0).unwrap();
    let twice = run("second bend", &bent, &again, &[], 0.01);
    assert!(
        !twice
            .faces()
            .any(|f| matches!(f.surface(), Surface::Procedural(_)))
    );
}

/// The faces are fitted by the caller's executor, each on its own, and the body is the same
/// whatever it runs them on: the same surfaces, in the same order, with the same budget used.
#[test]
fn every_executor_moves_a_body_the_same() {
    use scx_algo::executor::{Scoped, Serial};
    use scx_deform::deform_space_with_executor;
    let twist = TwistMap::new([-10.0, 10.0, 5.0], X, 100.0, 0.4).unwrap();
    let bend = BendMap::new([30.0, 0.0, 0.0], Z, Y, 40.0).unwrap();
    let body = bored();
    for (name, map) in [("twist", &twist as &dyn SpaceMap), ("bend", &bend)] {
        let moved = |ex: &dyn scx_deform::Executor| {
            let doc = Document::default();
            let (settings, stop, mut scratch) = (Settings::new(), Stop::new(), Scratch::new());
            let mut cx = Cx::new(&doc, &settings, &mut scratch, &stop, &NoTrace);
            let done = deform_space_with_executor(&body, map, mm(0.01), &mut cx, ex).unwrap();
            (done.body, done.report.work)
        };
        let (serial, work) = moved(&Serial);
        let fitted = serial
            .faces()
            .filter(|f| matches!(f.surface(), Surface::Nurbs(_)))
            .count();
        assert!(fitted >= 1, "{name}: {fitted} fitted faces");
        for n in [2, 4, 7] {
            let (body, used) = moved(&Scoped::new(std::num::NonZeroUsize::new(n).unwrap()));
            assert_eq!(used, work, "{name}, {n} threads");
            assert_eq!(
                body.faces().count(),
                serial.faces().count(),
                "{name}, {n} threads"
            );
            for (a, b) in body.faces().zip(serial.faces()) {
                assert_eq!(a.id(), b.id(), "{name}, {n} threads");
                assert!(
                    a.surface() == b.surface(),
                    "{name}, {n} threads: face {:?}",
                    a.id()
                );
                let bounds = |f: scx_brep::Face<'_>| {
                    f.uses()
                        .map(|u| u.record().bound.as_deref().map(|r| r.acc.length().mm()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    bounds(a),
                    bounds(b),
                    "{name}, {n} threads: face {:?}",
                    a.id()
                );
            }
            for (a, b) in body.edges().zip(serial.edges()) {
                assert!(
                    a.shape() == b.shape(),
                    "{name}, {n} threads: edge {:?}",
                    a.id()
                );
            }
        }
    }
}

/// Limits at a slant to the body cut its faces into shapes whose uv rectangles reach past them.
#[test]
fn a_twist_and_a_taper_at_a_slant_to_the_body_end_inside_it() {
    let (axis, at) = ([1.0, 0.2, -0.3], [8.0, 6.0, 8.0]);
    let (lo, hi) = corners();
    let twist = TwistMap::new(at, axis, 30.0, 0.7).unwrap();
    let cuts = twist.cut_planes(lo, hi);
    near(
        vol(&run("slant twist", &block(), &twist, &cuts, 0.005)),
        WHOLE,
        FIT,
    );
    let taper = TaperMap::new(at, axis, 30.0, 0.7).unwrap();
    let cuts = taper.creases([(lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])]);
    assert_eq!(cuts.len(), 2);
    let out = run("slant taper", &block(), &taper, &cuts, 0.005);
    // Before the taper nothing moves: the end and the sides there stay flat.
    assert!(flat(&out) >= 5, "{} flat", flat(&out));
}

/// A washer bent about an axis beside it, down to a tenth of a micron.
#[test]
fn a_washer_bends_at_a_fine_aim() {
    let along_y = |y: f64| {
        Frame::new(
            Vec3::new(0.0, y, 0.0).to_point(),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap()
    };
    let doc = Document::default();
    let disc = made::cylinder(&along_y(0.0), mm(10.0), mm(5.0), &doc)
        .unwrap()
        .body;
    let drill = made::cylinder(&along_y(-5.0), mm(2.5), mm(15.0), &doc)
        .unwrap()
        .body;
    let washer = with(|cx| {
        boolean(&disc, &drill, BooleanOp::Subtract, cx)
            .unwrap()
            .body
    });
    let b = washer.bounding_box().unwrap();
    let map = BendMap::new([0.0, b.min().y, 0.0], [0.0, -1.0, 0.0], Z, 30.0).unwrap();
    let want = vol(&washer) * (1.0 + 2.5 / 30.0);
    for aim in [0.005, 0.001, 0.0001] {
        near(vol(&run("washer", &washer, &map, &[], aim)), want, 1e-4);
    }
}
