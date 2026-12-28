use super::*;

/// Reaches one value of the settings.
type Field = fn(&mut Settings) -> &mut f32;

/// Every value that is held on both sides of 0, with its limit.
const AMOUNTS: [(&str, f32, Field); 11] = [
    ("cat's eye", CATSEYE, |s| &mut s.non_uniform.catseye.amount),
    ("barn doors", BARNDOORS, |s| {
        &mut s.non_uniform.barndoors.amount
    }),
    ("astigmatism", ASTIGMATISM, |s| {
        &mut s.non_uniform.astigmatism.amount
    }),
    ("spherical", SPHERICAL, |s| {
        &mut s.non_uniform.spherical_aberration.amount
    }),
    ("axial", AXIAL, |s| {
        &mut s.non_uniform.axial_aberration.amount
    }),
    ("coma", COMA, |s| &mut s.non_uniform.coma.amount),
    ("lateral", LATERAL, |s| {
        &mut s.post.lateral_chromatic_aberration.amount
    }),
    ("red place", LATERAL_PLACE, |s| {
        &mut s.post.lateral_chromatic_aberration.places[0]
    }),
    ("green place", LATERAL_PLACE, |s| {
        &mut s.post.lateral_chromatic_aberration.places[1]
    }),
    ("blue place", LATERAL_PLACE, |s| {
        &mut s.post.lateral_chromatic_aberration.places[2]
    }),
    ("swirl", 360.0, |s| {
        &mut s.post.lateral_chromatic_aberration.swirl
    }),
];

/// Every value that is held above only, with its limit.
const LARGEST: [(&str, f32, Field); 6] = [
    ("largest blur", BLUR_RADIUS, |s| {
        &mut s.defocus.circle_of_confusion.max_size
    }),
    ("largest blur of a camera", BLUR_RADIUS, |s| {
        &mut s.defocus.camera_max_size
    }),
    ("top door", BARNDOOR_SIDE, |s| {
        &mut s.non_uniform.barndoors.top
    }),
    ("bottom door", BARNDOOR_SIDE, |s| {
        &mut s.non_uniform.barndoors.bottom
    }),
    ("left door", BARNDOOR_SIDE, |s| {
        &mut s.non_uniform.barndoors.left
    }),
    ("right door", BARNDOOR_SIDE, |s| {
        &mut s.non_uniform.barndoors.right
    }),
];

/// Every share from 0, with its limit.
const SHARES: [(&str, f32, Field); 4] = [
    ("coma wing", 1.0, |s| &mut s.non_uniform.coma.wing),
    ("coma colour", 1.0, |s| &mut s.non_uniform.coma.color),
    ("lateral smooth", 1.0, |s| {
        &mut s.post.lateral_chromatic_aberration.smooth
    }),
    ("lateral protect", LATERAL_PROTECT, |s| {
        &mut s.post.lateral_chromatic_aberration.protect
    }),
];

/// Returns settings for a frame of 200 by 100.
fn frame() -> Settings {
    let mut settings = Settings::default();
    settings.defocus.size_multiplier = 1.0;
    settings.render.resolution = crate::datamodel::UVector2 { x: 200, y: 100 };
    settings
}

/// Returns what becomes of `value` in `field`, and checks that nothing else changes.
fn after(name: &str, field: Field, value: f32) -> f32 {
    let mut settings = frame();
    *field(&mut settings) = value;
    let mut held = held(&settings).into_owned();
    let result = *field(&mut held);
    *field(&mut held) = value;
    if !value.is_nan() {
        assert_eq!(held, settings, "{name} at {value} changed another value");
    }
    result
}

/// Verifies that nothing within the limits changes: such settings are passed on as they are.
#[test]
fn values_within_the_limits_are_untouched() {
    assert!(matches!(held(&frame()), Cow::Borrowed(_)));
    for (name, most, field) in AMOUNTS {
        for value in [-most, -0.3 * most, 0.0, 0.7 * most, most] {
            assert_eq!(
                after(name, field, value).to_bits(),
                value.to_bits(),
                "{name} at {value}"
            );
        }
    }
    for (name, most, field) in LARGEST.into_iter().chain(SHARES) {
        for value in [0.0, 0.5 * most, most] {
            assert_eq!(
                after(name, field, value).to_bits(),
                value.to_bits(),
                "{name} at {value}"
            );
        }
    }
}

/// Verifies that every value past its limit acts like the limit, on both sides, however far it goes.
#[test]
fn values_past_the_limits_act_like_the_limit() {
    let far = |most: f32| [1.001 * most, 2.0 * most, 10.0 * most, 1e30, f32::INFINITY];
    for (name, most, field) in AMOUNTS.into_iter().filter(|(name, ..)| *name != "swirl") {
        for value in far(most) {
            assert_eq!(after(name, field, value), most, "{name} at {value}");
            assert_eq!(after(name, field, -value), -most, "{name} at -{value}");
        }
    }
    for (name, most, field) in LARGEST.into_iter().chain(SHARES) {
        for value in far(most) {
            assert_eq!(after(name, field, value), most, "{name} at {value}");
        }
    }
    for (name, _, field) in SHARES {
        assert_eq!(after(name, field, -5.0), 0.0, "{name}");
    }
}

/// Verifies that a value which is not a number stays one, so that the validation refuses it.
#[test]
fn values_that_are_not_numbers_stay() {
    for (name, _, field) in AMOUNTS.into_iter().chain(LARGEST).chain(SHARES) {
        assert!(after(name, field, f32::NAN).is_nan(), "{name}");
    }
}

/// Verifies that a swirl of more than one turn is the same turn.
#[test]
fn swirl_goes_round() {
    let field: Field = |s| &mut s.post.lateral_chromatic_aberration.swirl;
    assert_eq!(after("swirl", field, 450.0), 90.0);
    assert_eq!(after("swirl", field, -725.0), -5.0);
    assert!(after("swirl", field, 1e30).abs() <= 360.0);
}

/// Verifies that the blur is held together with its multiplier, and in Uniform mode by its size.
#[test]
fn blur_is_held_with_its_multiplier() {
    let mut settings = frame();
    settings.defocus.size_multiplier = 4.0;
    settings.defocus.circle_of_confusion.max_size = 900.0;
    settings.defocus.circle_of_confusion.size = 5000.0;
    settings
        .defocus
        .set_defocus_mode(defocus::DefocusMode::Depth);
    let depth = held(&settings).into_owned();
    assert_eq!(depth.defocus.circle_of_confusion.max_size, 250.0);
    assert_eq!(depth.defocus.circle_of_confusion.size, 5000.0);
    settings
        .defocus
        .set_defocus_mode(defocus::DefocusMode::Twod);
    assert_eq!(held(&settings).defocus.circle_of_confusion.size, 250.0);
}

/// Verifies that the centre of the lateral aberration stays near the frame, around a moved lens centre too.
#[test]
fn lateral_centre_stays_near_the_frame() {
    let mut settings = frame();
    settings.post.lateral_chromatic_aberration.centre = Some([-50.0, 160.0]);
    assert!(matches!(held(&settings), Cow::Borrowed(_)));
    settings.post.lateral_chromatic_aberration.centre = Some([1e9, -1e9]);
    let centre = |settings: &Settings| held(settings).post.lateral_chromatic_aberration.centre;
    assert_eq!(centre(&settings), Some([400.0, -100.0]));
    settings.render.center.x = 10.0;
    settings.render.center.y = 20.0;
    assert_eq!(centre(&settings), Some([310.0, -130.0]));
    settings.render.center.x = f32::NAN;
    assert_eq!(centre(&settings).map(|[_, y]| y), Some(-130.0));
}

/// Verifies that a strong coma lowers the largest blur, without a jump, and that a coma of 1 leaves a radius of 500 alone,
/// the end of the slider.
#[test]
fn blur_is_held_with_the_reach_of_coma() {
    let with = |amount: f32, wing: f32| {
        let mut lens = non_uniform::Settings::default();
        lens.coma.enable = true;
        (lens.coma.amount, lens.coma.wing) = (amount, wing);
        blur_radius(&lens)
    };
    assert_eq!(blur_radius(&non_uniform::Settings::default()), BLUR_RADIUS);
    for wing in [0.0, 0.5, 1.0] {
        for amount in [-1.0, -0.6, -0.2, 0.2, 0.6, 1.0] {
            assert!(
                with(amount, wing) >= 500.0,
                "{amount} {wing}: {}",
                with(amount, wing)
            );
        }
        let steps: Vec<f32> = (0..=600_u16)
            .map(|step| with(f32::from(step) * 0.01 - 3.0, wing))
            .collect();
        assert!(
            steps
                .windows(2)
                .all(|pair| (pair[0] / pair[1]).ln().abs() < 0.05),
            "a jump, wing {wing}: {steps:?}"
        );
        assert_eq!(
            (with(30.0, wing), with(-30.0, wing)),
            (with(3.0, wing), with(-3.0, wing))
        );
    }
    assert!(
        (150.0..250.0).contains(&with(3.0, 0.0)),
        "{}",
        with(3.0, 0.0)
    );
}
