//! Frames whose smooth parts are gathered at every second pixel only: the blocks that take part, and the pass that fills
//! in their other pixels.
use super::super::{TileFeatures, WgpuRunner, buffer_entry};
use super::dispatch::GatherBindings;
use super::validation::GatherGeometry;

/// Edge in pixels of a block (`BLOCK_SIDE` in the shaders).
const BLOCK: u32 = 16;
/// Mark of a block that the first gather writes at even coordinates only (`BLOCK_EVEN` in the shaders).
const EVEN: u32 = 1;
/// Blocks per side of a workgroup of the refine pass.
const REFINE_GROUP: u32 = 4;

/// Smallest frame in pixels that is gathered in two rounds: 4K takes part, HD does not. Filled in pixels are off by less than
/// a step, so a part of a frame that is rendered alone does not match the whole frame to the last digit, and HD gained
/// little at common f-stops.
pub(in super::super) const MIN_PIXELS: u32 = 4_000_000;
/// Smallest blur in pixels of everything in a block that takes part. Less blur leaves too few smooth cells: at 8 px a second
/// gather cost more than it saved.
const MIN_BLUR_PX: f32 = 16.0;
/// Smallest share of the blocks that take part in a sparse frame. With fewer the frame is gathered at once, which costs one
/// walk over all groups less.
const MIN_SHARE: f32 = 0.25;
/// Largest difference, in steps of 1 / 255 as on a screen, between a curve and a straight line through the pixels around
/// one that is filled in. The filled pixels were off by at most 0.9 steps with it, and by up to 1.3 with 0.15.
const TOLERANCE: f32 = 0.1;

/// What the two gathers of a sparse frame need beside the bindings of one.
pub(super) struct SparseFrame {
    /// One mark per block of the frame, row-major. They follow the tile classes in their buffer.
    pub(super) marks: Vec<u32>,
    /// Frame size in blocks.
    blocks: [u32; 2],
    /// Number of tile classes.
    first_mark: u32,
}

impl SparseFrame {
    /// Returns the marks of a frame of `geometry` whose tiles have `features` and the gather's `classes`, or `None` if it has
    /// fewer than `min_pixels` or too little of it is blurred.
    pub(super) fn new(
        geometry: &GatherGeometry,
        features: &[TileFeatures],
        classes: &[u32],
        min_pixels: u32,
    ) -> Option<Self> {
        if geometry.width.saturating_mul(geometry.height) < min_pixels {
            return None;
        }
        let blocks = [geometry.width, geometry.height].map(|size| size.div_ceil(BLOCK));
        let smooth_tile = |x: u32, y: u32| {
            let index = (y * geometry.tiles_x + x) as usize;
            let [low, high] = [features[index].values[0], features[index].values[1]];
            low * high > 0.0
                && low.abs().min(high.abs()) >= MIN_BLUR_PX
                && classes[index] >> super::SKIPPED_QUADRANTS_SHIFT == 0
        };
        let marks: Vec<u32> = (0..blocks[0] * blocks[1])
            .map(|index| {
                let start = [index % blocks[0] * BLOCK, index / blocks[0] * BLOCK];
                if start[0] + BLOCK > geometry.width || start[1] + BLOCK > geometry.height {
                    return 0;
                }
                u32::from(all_tiles(geometry, start, smooth_tile)) * EVEN
            })
            .collect();
        let sparse = marks.iter().filter(|&&mark| mark == EVEN).count();
        (sparse > 0 && sparse as f32 >= MIN_SHARE * marks.len() as f32).then_some(Self {
            marks,
            blocks,
            first_mark: classes.len() as u32,
        })
    }

    /// Takes the blocks out that hold a skipped quadrant of `classes`, so that the refine pass does not fill them in.
    pub(super) fn leave_out(&mut self, geometry: &GatherGeometry, classes: &[u32]) {
        let is_whole = |x: u32, y: u32| {
            classes[(y * geometry.tiles_x + x) as usize] >> super::SKIPPED_QUADRANTS_SHIFT == 0
        };
        for (index, mark) in (0..).zip(&mut self.marks) {
            let start = [index % self.blocks[0], index / self.blocks[0]].map(|at| at * BLOCK);
            if *mark == EVEN && !all_tiles(geometry, start, is_whole) {
                *mark = 0;
            }
        }
    }
}

/// Returns whether `is_true(column, row)` holds for every tile under the block of the frame that begins at `start`.
fn all_tiles(
    geometry: &GatherGeometry,
    start: [u32; 2],
    is_true: impl Fn(u32, u32) -> bool,
) -> bool {
    let first = [
        start[0] + geometry.tile_origin.x,
        start[1] + geometry.tile_origin.y,
    ];
    let [columns, mut rows] = first.map(|at| at / BLOCK..=(at + BLOCK - 1) / BLOCK);
    rows.all(|y| columns.clone().all(|x| is_true(x, y)))
}

impl WgpuRunner {
    /// Adds the pass between the two gathers of a `sparse` frame of `size` pixels, which `bindings` holds.
    pub(super) fn refine(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bindings: &GatherBindings<'_>,
        size: [u32; 2],
        sparse: &SparseFrame,
    ) {
        let pipeline = self
            .adaptive_refine
            .get_or_init(|| Self::create_adaptive_refine(&self.device));
        let [width, height] = size;
        let settings = self.uniform_buffer(
            "Adaptive refine settings",
            bytemuck::cast_slice(&[
                width,
                height,
                sparse.blocks[0],
                sparse.blocks[1],
                sparse.first_mark,
                TOLERANCE.to_bits(),
                0,
                0,
            ]),
        );
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Adaptive refine bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                buffer_entry(0, &settings),
                buffer_entry(1, bindings.output),
                buffer_entry(2, bindings.classes),
            ],
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        let [columns, rows] = sparse.blocks.map(|count| count.div_ceil(REFINE_GROUP));
        pass.dispatch_workgroups(columns, rows, 1);
    }
}
