//! How far each lens setting goes. A host's slider has a range, but a typed, linked or animated value can lie far outside
//! it, and some of those cost minutes or all memory. Every render holds its settings here first, in one place for all
//! hosts: a value that goes too far acts like the last one that makes sense, so nothing jumps there. Values that are not
//! numbers are left alone, and the validation refuses them.
use crate::datamodel::{Settings, defocus, non_uniform, post};
use std::borrow::Cow;

/// Largest blur radius in full-size pixels, before the pixel aspect and the proxy scale. The picture gets a border as wide
/// as the blur on all sides: a radius of 1000 took 1.6 GB for a picture of 240 by 135 pixels, and one of 16000 never ended.
pub const BLUR_RADIUS: f32 = 1000.0;
/// Cat's eye: at 2 the lens is shut for a light in the middle of the frame's edge.
pub const CATSEYE: f32 = 2.0;
/// Barn doors: at 2 a whole side covers all of a disc at the edge of the frame.
pub const BARNDOORS: f32 = 2.0;
/// Reach of one barn door in percent.
pub const BARNDOOR_SIDE: f32 = 200.0;
/// Astigmatism: beyond 1 the squeezed picture folds over itself in a growing part of the frame, and every pixel there has
/// to look at the whole picture.
pub const ASTIGMATISM: f32 = 1.0;
/// Spherical aberration: at 1 the rim of a disc is as bright as its profile can make it.
pub const SPHERICAL: f32 = 1.0;
/// Axial aberration: at 4 the smaller colours are sharp, and beyond that they grow again, inside out.
pub const AXIAL: f32 = 3.0;
/// Coma, as a share of the blur radius in the corner; the shapes are drawn for no more.
pub const COMA: f32 = crate::renders::coma::MOST_COMA;
/// Farthest that a shape of coma reaches, in the pixels of [`BLUR_RADIUS`]. A long comet reaches up to 10 times the blur
/// radius, and the border has to hold it: with a radius of 1000 that is more than any buffer holds.
pub const COMA_REACH: f32 = 2000.0;
/// Lateral aberration, as a share of the frame diagonal.
pub const LATERAL: f32 = 0.05;
/// Exponent of the growth of the lateral aberration.
pub const LATERAL_GAMMA: f32 = 4.0;
/// Field height that lateral aberration can leave alone.
pub const LATERAL_PROTECT: f32 = 0.99;
/// Distance of a colour from its own place, in parts of the lateral shift.
pub const LATERAL_PLACE: f32 = 2.0;
/// Distance of the centre of the lateral aberration from that of the lens, in widths and heights of the frame. The colours
/// move farther the farther it is, and the border has to hold that.
pub const LATERAL_CENTRE: f32 = 1.5;

/// Holds `value` within `most` on both sides of 0.
fn hold(value: &mut f32, most: f32) {
    *value = value.clamp(-most, most);
}

/// Holds `value` within `most` on both sides of `middle`.
fn hold_around(value: &mut f32, middle: f32, most: f32) {
    *value = value.clamp(middle - most, middle + most);
}

/// Holds `value` between 0 and `most`.
fn hold_share(value: &mut f32, most: f32) {
    *value = value.clamp(0.0, most);
}

/// Returns `settings` with every value held where it still makes sense. Settings within the limits come back untouched.
#[must_use]
pub fn held(settings: &Settings) -> Cow<'_, Settings> {
    let mut held = settings.clone();
    hold_lens(&mut held.non_uniform);
    hold_blur(&mut held.defocus, blur_radius(&held.non_uniform));
    let (centre, size) = (&settings.render.center, &settings.render.resolution);
    let size = [size.x as f32, size.y as f32];
    // A zero centre means the frame centre, as in `post`.
    let centre = if centre.x == 0.0 && centre.y == 0.0 {
        size.map(|side| side * 0.5)
    } else {
        [centre.x, centre.y]
    };
    hold_lateral(&mut held.post.lateral_chromatic_aberration, centre, size);
    if held == *settings {
        Cow::Borrowed(settings)
    } else {
        Cow::Owned(held)
    }
}

/// Holds `value` at `most` or below.
fn hold_above(value: &mut f32, most: f32) {
    if *value > most {
        *value = most;
    }
}

/// Returns the largest blur radius with the effects of `lens`: [`BLUR_RADIUS`], or less with a strong coma.
#[must_use]
pub fn blur_radius(lens: &non_uniform::Settings) -> f32 {
    let mut lens = *lens;
    hold_lens(&mut lens);
    BLUR_RADIUS.min(COMA_REACH / crate::renders::coma::whole_reach(&lens))
}

/// Holds the blur at a radius of `most`, with the multiplier that the host puts on it.
fn hold_blur(defocus: &mut defocus::Settings, most: f32) {
    let most = most / defocus.size_multiplier.max(1.0);
    // With depth, the size only tells how fast the blur grows up to the largest one.
    if defocus.defocus_mode() == defocus::DefocusMode::Twod {
        hold_above(&mut defocus.circle_of_confusion.size, most);
    }
    hold_above(&mut defocus.circle_of_confusion.max_size, most);
    hold_above(&mut defocus.camera_max_size, most);
}

/// Holds the amounts of the lens effects.
fn hold_lens(lens: &mut non_uniform::Settings) {
    hold(&mut lens.catseye.amount, CATSEYE);
    hold(&mut lens.barndoors.amount, BARNDOORS);
    let doors = &mut lens.barndoors;
    for side in [
        &mut doors.top,
        &mut doors.bottom,
        &mut doors.left,
        &mut doors.right,
    ] {
        hold_above(side, BARNDOOR_SIDE);
    }
    hold(&mut lens.astigmatism.amount, ASTIGMATISM);
    hold(&mut lens.spherical_aberration.amount, SPHERICAL);
    hold(&mut lens.axial_aberration.amount, AXIAL);
    hold(&mut lens.coma.amount, COMA);
    hold_share(&mut lens.coma.wing, 1.0);
    hold_share(&mut lens.coma.color, 1.0);
}

/// Holds the lateral aberration of a lens with its `centre` in a frame of `size`.
fn hold_lateral(lateral: &mut post::LateralChromaticAberration, centre: [f32; 2], size: [f32; 2]) {
    hold(&mut lateral.amount, LATERAL);
    hold_share(&mut lateral.smooth, 1.0);
    hold_share(&mut lateral.protect, LATERAL_PROTECT);
    lateral
        .places
        .iter_mut()
        .for_each(|place| hold(place, LATERAL_PLACE));
    // Whole turns change nothing, and far out there are no fine steps left.
    if lateral.swirl.abs() > 360.0 {
        lateral.swirl %= 360.0;
    }
    if let Some(own) = &mut lateral.centre {
        for ((own, middle), side) in own.iter_mut().zip(centre).zip(size) {
            if middle.is_finite() {
                hold_around(own, middle, LATERAL_CENTRE * side);
            }
        }
    }
}

#[cfg(test)]
/// Tests that hold every limit.
mod tests;
