//! Lens flags that select a specialized gather pipeline.
use crate::convolve_settings::{ConvolveSettings, GlobalFlags, NonUniformFlags};

/// Global flags that switch a whole lens feature; `SPECIALIZED_LENS_BITS` in the gather shader.
const LENS_BITS: GlobalFlags = GlobalFlags::IS_2D
    .union(GlobalFlags::SIMPLE_DISC)
    .union(GlobalFlags::USE_NON_UNIFORM)
    .union(GlobalFlags::AXIAL_ABERRATION_ENABLE)
    .union(GlobalFlags::MONOCHROME_APERTURE);
/// Non-uniform flags that switch a whole effect; `SPECIALIZED_NON_UNIFORM_BITS` in the gather shader.
const NON_UNIFORM_BITS: NonUniformFlags = NonUniformFlags::CATSEYE_ENABLED
    .union(NonUniformFlags::ASTIGMATISM_ENABLED)
    .union(NonUniformFlags::BARNDOORS_ENABLED)
    .union(NonUniformFlags::SPHERICAL_ENABLED)
    .union(NonUniformFlags::COMA_ENABLED)
    // The sign of the astigmatism swaps the screen axes of every warped sample; read from the uniform, that select cost
    // 6% of an Accurate frame with astigmatism on Metal.
    .union(NonUniformFlags::ASTIGMATISM_TURNED);

/// Lens flags compiled into a sampled or exact gather pipeline as constants. The gather shader serves every aperture and lens
/// effect; with the feature switches known at pipeline creation the driver removes the paths of the features that are
/// off. Only those switches are specialized, so options within a feature do not compile another pipeline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(in crate::runners::wgpu) struct LensSpecialization {
    /// Feature switches of `ConvolveSettings::flags`.
    pub(super) flags: u32,
    /// Feature switches of `ConvolveSettings::non_uniform_flags`.
    pub(super) non_uniform_flags: u32,
    /// Whether the near map eclipses far sources.
    pub(in crate::runners::wgpu) eclipsed: bool,
}

/// Returns whether the lens lets the blurred foreground cut into the bokeh of the background.
pub(in crate::runners::wgpu) fn eclipses_bokeh(lens: &ConvolveSettings) -> bool {
    GlobalFlags::from_bits_retain(lens.flags).contains(GlobalFlags::ECLIPSED_BOKEH)
}

impl LensSpecialization {
    /// Returns the specialization for the lens uniform the gather binds.
    pub(in crate::runners::wgpu) fn of(lens: &ConvolveSettings) -> Self {
        Self {
            flags: lens.flags & LENS_BITS.bits(),
            non_uniform_flags: lens.non_uniform_flags & NON_UNIFORM_BITS.bits(),
            eclipsed: eclipses_bokeh(lens),
        }
    }

    /// Whether the exact gather walks the tree once per tile: every aperture but the plain disc. A lens effect that
    /// `walks_image` in the shader leaves out still takes the walk of each pixel there.
    pub(super) fn walks_tiles(self) -> bool {
        !GlobalFlags::from_bits_retain(self.flags).contains(GlobalFlags::SIMPLE_DISC)
    }

    /// Whether the lens is a round disc without lens effects. Unlike a plain circle its pixels may be squeezed.
    pub(super) fn is_bare_disc(self) -> bool {
        let flags = GlobalFlags::from_bits_retain(self.flags);
        flags.contains(GlobalFlags::SIMPLE_DISC)
            && !flags
                .intersects(GlobalFlags::USE_NON_UNIFORM | GlobalFlags::AXIAL_ABERRATION_ENABLE)
    }
}

#[cfg(test)]
/// Tests for the specialization key.
mod tests {
    use super::*;

    #[test]
    /// Verifies the key keeps the feature switches, with the bit values the shader masks, and drops the options.
    fn key_keeps_only_feature_switches() {
        assert_eq!(LENS_BITS.bits(), 0x12b);
        assert_eq!(NON_UNIFORM_BITS.bits(), 0x731);
        let lens = ConvolveSettings {
            flags: (GlobalFlags::SIMPLE_DISC | GlobalFlags::INVERSE_Y).bits(),
            non_uniform_flags: (NonUniformFlags::CATSEYE_ENABLED
                | NonUniformFlags::CATSEYE_INVERSE)
                .bits(),
            ..Default::default()
        };
        assert_eq!(
            LensSpecialization::of(&lens),
            LensSpecialization {
                flags: GlobalFlags::SIMPLE_DISC.bits(),
                non_uniform_flags: NonUniformFlags::CATSEYE_ENABLED.bits(),
                eclipsed: false,
            }
        );
    }

    #[test]
    /// Verifies that the plain disc keeps the walk of each pixel and every other aperture gets the one per tile.
    fn only_plain_discs_walk_per_pixel() {
        let with = |flags: GlobalFlags| {
            LensSpecialization::of(&ConvolveSettings {
                flags: flags.bits(),
                ..Default::default()
            })
        };
        assert!(!with(GlobalFlags::SIMPLE_DISC).walks_tiles());
        assert!(
            !with(GlobalFlags::SIMPLE_DISC | GlobalFlags::AXIAL_ABERRATION_ENABLE).walks_tiles()
        );
        assert!(with(GlobalFlags::AXIAL_ABERRATION_ENABLE).walks_tiles());
        assert!(with(GlobalFlags::empty()).walks_tiles());
        assert!(with(GlobalFlags::SIMPLE_DISC).is_bare_disc());
        for other in [
            GlobalFlags::empty(),
            GlobalFlags::SIMPLE_DISC | GlobalFlags::AXIAL_ABERRATION_ENABLE,
            GlobalFlags::SIMPLE_DISC | GlobalFlags::USE_NON_UNIFORM,
        ] {
            assert!(!with(other).is_bare_disc());
        }
    }
}
