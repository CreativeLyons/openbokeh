//! Hardware test of cat's eye and astigmatism on the CPU, which takes their powers from lists of the columns and the rows
//! (`Lists` in `runners/cpu/lens.h`), against the GPU, which works them out for every pixel.
use ndarray::{Array2, Array3};

use crate::{
    OpenDefocusRenderer,
    datamodel::{Settings, UVector2, defocus::DefocusMode, render::Quality},
};

/// Frame size: width and height. No power of two, so that the trees have pixels at the edges.
const SIZE: (usize, usize) = (230, 150);

/// Renders lights over a slope from the front to the back, on the GPU or on the CPU.
async fn render(mut settings: Settings, gpu: bool) -> Array3<f32> {
    settings.render.use_gpu_if_available = gpu;
    let renderer = OpenDefocusRenderer::new(&mut settings).await.unwrap();
    let mut image = Array3::from_shape_fn((SIZE.1, SIZE.0, 4), |(y, x, channel)| {
        let lit = x % 37 == 18 && y % 31 == 15;
        if channel == 3 { 1.0 } else if lit { [20.0, 12.0, 6.0][channel] } else { 0.1 + 0.05 * ((x / 16 + y / 16) % 2) as f32 }
    });
    // Discs smaller than 5 pixels, where the cat's eye fades out, lie between the front and the back.
    let depth = Array2::from_shape_fn((SIZE.1, SIZE.0), |(_, x)| 18.0 - 36.0 * x as f32 / SIZE.0 as f32);
    renderer
        .render(settings, image.view_mut(), Some(depth), None)
        .await
        .unwrap();
    assert!(image.iter().all(|value| value.is_finite()));
    image
}

/// The two devices draw the same discs, whatever the powers are, wherever the middle of the lens lies, and with the
/// effects that weigh the discs in other walks.
#[tokio::test]
#[ignore = "requires an available hardware GPU"]
async fn hardware_catseye_and_astigmatism_match_on_gpu_and_cpu() {
    let middle = (SIZE.0 as f32 * 0.5, SIZE.1 as f32 * 0.5);
    let mut failed = Vec::new();
    // A power under 1, a middle outside the frame and axial aberration come in pairs only: all three together are further
    // apart, with and without the lists.
    for (astigmatism, gamma, center, axial, spherical) in [
        (0.6, 1.0, middle, 0.0, 0.0),
        (0.6, 1.7, (31.0, 20.0), 0.0, 0.0),
        (-0.5, 0.7, (300.0, -40.0), 0.0, 0.0),
        (-0.5, 0.7, middle, 0.5, 0.0),
        (-0.5, 1.0, (300.0, -40.0), 0.5, 0.0),
        (0.5, 1.7, (31.0, 20.0), 0.5, 0.4),
        (-0.5, 1.0, middle, 0.0, 0.4),
    ] {
        let mut settings = Settings::default();
        settings.render.resolution = UVector2 {
            x: SIZE.0 as u32,
            y: SIZE.1 as u32,
        };
        settings.render.center.x = center.0;
        settings.render.center.y = center.1;
        settings.render.gui = false;
        settings.render.set_quality(Quality::Accurate);
        settings.render.set_farm_quality(Quality::Accurate);
        settings.defocus.set_defocus_mode(DefocusMode::Depth);
        settings.defocus.use_direct_math = true;
        settings.defocus.circle_of_confusion.max_size = 18.0;
        let lens = &mut settings.non_uniform;
        lens.catseye.enable = true;
        lens.catseye.amount = 0.5;
        lens.catseye.gamma = gamma;
        lens.astigmatism.enable = true;
        lens.astigmatism.amount = astigmatism;
        lens.astigmatism.gamma = gamma;
        lens.axial_aberration.enable = axial != 0.0;
        lens.axial_aberration.amount = axial;
        lens.spherical_aberration.enable = spherical != 0.0;
        lens.spherical_aberration.amount = spherical;

        let gpu = render(settings.clone(), true).await;
        let cpu = render(settings, false).await;
        let largest = gpu.iter().fold(0.0f32, |largest, value| largest.max(*value));
        let apart = cpu.iter().zip(&gpu).fold(0.0f32, |apart, (a, b)| apart.max((a - b).abs()));
        println!("astigmatism {astigmatism}, gamma {gamma}, middle {center:?}, axial {axial}, spherical {spherical}: {apart} of {largest}");
        if !(apart < 4e-3 * largest) {
            failed.push((astigmatism, gamma, axial, spherical, apart / largest));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
