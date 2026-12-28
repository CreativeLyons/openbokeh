//! Builds the near and far integral trees of the Accurate gather on the GPU, from the prepared layers that the gather
//! textures are packed from, so the trees are neither built on the host nor uploaded.
use super::{Error, Result, WgpuRunner, dispatch_pass, receipts::Receipts};

/// Floats per pixel of the uploaded prepared layers: one [`crate::runners::adaptive::AdaptiveLayerPixel`].
const LAYER_STRIDE: u32 = 12;
/// Threads per workgroup of `build_tree_level`.
const WORKGROUP_SIZE: u32 = 64;
/// Largest workgroup count along one dispatch axis.
const MAX_WORKGROUPS: u32 = 65_535;
/// Words per tree node, and per record of deviations.
const NODE_WORDS: u64 = 8;
/// Bytes of the summed squared colour of a node, near and far each.
const SQUARE_BYTES: u64 = 16;

/// Uniform parameters of one level of the tree build; mirrors `TreeParams` in `adaptive_integral_tree.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct TreeParams {
    /// Frame width in pixels.
    width: u32,
    /// Nodes in each tree.
    count: u32,
    /// Half the side of the blocks this level sums.
    half_size: u32,
    /// Floats per pixel of the prepared layers.
    stride: u32,
    /// Nonzero when the deviation records follow the nodes.
    deviations: u32,
    /// Nodes per row of the two-dimensional dispatch.
    row: u32,
    /// Pads the struct to the 16-byte uniform alignment.
    _padding: [u32; 2],
}

/// Bytes of a tree of `count` nodes, with the deviation records when `deviations`.
fn tree_bytes(count: u64, deviations: bool) -> u64 {
    let records = if deviations {
        count + count.div_ceil(NODE_WORDS)
    } else {
        count
    };
    records * NODE_WORDS * 4
}

impl WgpuRunner {
    /// Builds the near and far trees of the `size` frame whose prepared pixels `layers` holds, `stride` floats each,
    /// on the queue, and returns their node buffers. `topology` is the buffer of [`Self::integral_topology`]. With
    /// `deviations` the deviation of every node follows the nodes. On the CPU the far buffer ends in the rising sums of
    /// `build_rise_level`. A frame of one pixel has no node: its buffers hold
    /// zeros. The receipt of the job goes to `receipts`.
    ///
    /// # Errors
    /// Returns `AdaptiveClassifierUnavailable` without the tree pipeline, and `SizeLimitExceeded` when a tree does not
    /// fit `max_storage` bytes.
    pub(super) fn build_gpu_integral_trees(
        &self,
        layers: &wgpu::Buffer,
        topology: &wgpu::Buffer,
        (width, height): (u32, u32),
        deviations: bool,
        max_storage: u64,
        receipts: &Receipts,
    ) -> Result<[wgpu::Buffer; 2]> {
        let pipeline = self
            .adaptive_integral_tree
            .as_ref()
            .ok_or(Error::AdaptiveClassifierUnavailable)?;
        let count = crate::kernel::integral_node_count(width, height);
        let count = u32::try_from(count).map_err(|_| Error::SizeLimitExceeded)?;
        // The empty topology still names one node, and the gather may read its deviation record: zeros.
        let bytes = tree_bytes(u64::from(count.max(1)), deviations || count == 0);
        let squares = u64::from(count) * 2 * SQUARE_BYTES;
        if bytes > max_storage || squares > max_storage {
            return Err(Error::SizeLimitExceeded);
        }
        // The walks of the CPU know the rising sums by the size of the far tree.
        let rise_bytes = tree_bytes(u64::from(count), false);
        let rises = self
            .adaptive_integral_rises
            .as_ref()
            .filter(|_| bytes + rise_bytes <= max_storage);
        let trees = [
            self.gpu_buffer("Adaptive near integral hierarchy", bytes),
            self.gpu_buffer("Adaptive far integral hierarchy", bytes + rises.map_or(0, |_| rise_bytes)),
        ];
        if count == 0 {
            return Ok(trees);
        }
        let squares = self.gpu_buffer("Adaptive integral tree squared colour", squares);
        let row = count.min(MAX_WORKGROUPS * WORKGROUP_SIZE);
        let workgroups = [row.div_ceil(WORKGROUP_SIZE), count.div_ceil(row)];
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Adaptive integral tree encoder"),
            });
        let mut half_size = 1;
        while half_size < crate::kernel::integral_root_size(width, height) {
            let params = self.uniform_buffer(
                "Adaptive integral tree level",
                bytemuck::bytes_of(&TreeParams {
                    width,
                    count,
                    half_size,
                    stride: LAYER_STRIDE,
                    deviations: u32::from(deviations),
                    row,
                    _padding: [0; 2],
                }),
            );
            let bind_group = self.buffer_bind_group(
                "Adaptive integral tree level",
                pipeline,
                &[
                    (0, &params),
                    (1, layers),
                    (2, topology),
                    (3, &trees[0]),
                    (4, &trees[1]),
                    (5, &squares),
                ],
            );
            // Each level reads the nodes the one before wrote, so every level is its own pass.
            dispatch_pass(
                &mut encoder,
                "Adaptive integral tree level",
                pipeline,
                &bind_group,
                workgroups,
            );
            if let Some(rises) = rises {
                let bind_group = self.buffer_bind_group(
                    "Adaptive integral rising sums level",
                    rises,
                    &[
                        (0, &params),
                        (1, layers),
                        (2, topology),
                        (3, &trees[0]),
                        (4, &trees[1]),
                    ],
                );
                dispatch_pass(
                    &mut encoder,
                    "Adaptive integral rising sums level",
                    rises,
                    &bind_group,
                    workgroups,
                );
            }
            half_size *= 2;
        }
        self.submit_with_receipt(encoder, "integral trees", receipts);
        self.keep_buffers([squares]);
        Ok(trees)
    }
}

#[cfg(test)]
/// Hardware tests of the GPU tree build against the host build.
mod tests {
    use super::*;
    use crate::runners::adaptive::{
        AdaptiveLayerPixel, PreparedLayers, build_gather_integral_nodes_with_deviations,
    };

    /// Prepared layers of a `width` by `height` frame with every case the trees treat apart: invalid and partly valid
    /// pixels, CoC at and below the summed minimum, the near fade-in and far CoC of both signs.
    fn layers(width: usize, height: usize) -> PreparedLayers {
        let pixels = (0..width * height)
            .map(|index| {
                let wave = |period: usize, scale: f32| (index % period) as f32 * scale;
                let valid = [0.0, 0.3, 1.0, 1.0][index % 4];
                AdaptiveLayerPixel {
                    near_rgba: [wave(7, 0.5), wave(11, 0.2), 3.0, valid].map(|value| value * valid),
                    far_rgba: [wave(5, 0.7), 1.0, wave(13, 40.0), 1.0],
                    near_coc: wave(17, 0.4) - 1.0,
                    far_coc: wave(19, 2.0) - 30.0,
                    near_valid: valid,
                    far_valid: [1.0, 0.0, 0.6][index % 3],
                }
            })
            .collect();
        PreparedLayers {
            width,
            height,
            pixels,
            near_edge_distance: vec![-1.0; width * height].into(),
        }
    }

    /// Reads `buffer` back as words.
    async fn read_words(runner: &WgpuRunner, buffer: &wgpu::Buffer) -> Vec<u32> {
        let staging = runner.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = runner
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        runner.queue.submit([encoder.finish()]);
        let (sender, receiver) = futures_channel::oneshot::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).ok();
            });
        runner.wait_for_gpu().unwrap();
        receiver.await.unwrap().unwrap();
        bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec()
    }

    #[tokio::test]
    #[ignore = "requires an available hardware GPU"]
    /// Uploads reach the GPU whole, small or large enough to be copied on all threads, and rows with gaps between them
    /// land at their stride.
    async fn hardware_uploads_keep_every_row() {
        let runner = WgpuRunner::new_adaptive().await.unwrap();
        let receipts = Receipts::default();
        let words = |count: usize| (0..count as u32).collect::<Vec<_>>();
        for count in [1, 7, (1 << 18) - 1, (1 << 19) + 3] {
            let values = words(count);
            let buffer = runner.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: count as u64 * 4,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            runner
                .write_rows(&buffer, bytemuck::cast_slice(&values), (1, 1), &receipts)
                .unwrap();
            assert!(read_words(&runner, &buffer).await == values, "{count}");
        }
        if runner.is_cpu() {
            return;
        }
        let (row, stride) = (17 * 4, 64 * 4);
        for rows in [1, 5, 1081] {
            let values = words(row * rows);
            let buffer = runner.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (stride * rows) as u64 * 4,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            runner
                .write_rows(
                    &buffer,
                    bytemuck::cast_slice(&values),
                    (row * 4, stride * 4),
                    &receipts,
                )
                .unwrap();
            let read = read_words(&runner, &buffer).await;
            for (index, (read, expected)) in read.chunks(stride).zip(values.chunks(row)).enumerate()
            {
                assert!(read[..row] == *expected, "row {index} of {rows}");
            }
        }
    }

    #[tokio::test]
    #[ignore = "requires an available hardware GPU"]
    /// The GPU trees, deviations included, hold the sums of the host build, up to the rounding of another order of
    /// additions.
    async fn hardware_gpu_trees_match_the_host_build() {
        let runner = WgpuRunner::new_adaptive().await.unwrap();
        let max_storage = runner.device.limits().max_storage_buffer_binding_size;
        for (width, height) in [(1, 1), (2, 1), (37, 23), (130, 67)] {
            let prepared = layers(width, height);
            let (near, far) = build_gather_integral_nodes_with_deviations(&prepared).unwrap();
            let size = (width as u32, height as u32);
            let layers = runner.upload_prepared_layers(&prepared, None).unwrap();
            let topology = runner
                .integral_topology(size.0, size.1, true, max_storage)
                .unwrap();
            let trees = runner
                .build_gpu_integral_trees(
                    &layers,
                    &topology,
                    size,
                    true,
                    max_storage,
                    &Receipts::default(),
                )
                .unwrap();
            // On the CPU the rising sums follow the far tree; the test below checks them.
            let nodes = crate::kernel::integral_node_count(size.0, size.1);
            let rises = if runner.is_cpu() { nodes * 8 } else { 0 };
            for ((expected, tree), rises) in [near, far].iter().zip(&trees).zip([0, rises]) {
                let actual = read_words(&runner, tree).await;
                let expected: &[u32] = bytemuck::cast_slice(expected);
                assert_eq!(actual.len(), expected.len() + rises, "{width}x{height}");
                for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                    let [actual, expected] = [actual, expected].map(|word| f32::from_bits(*word));
                    assert!(
                        (actual - expected).abs() <= 1e-5 * expected.abs().max(1e-3),
                        "{width}x{height} word {index}: {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    /// The rising sums of the far tree on the CPU give, for every node, the sum of its pixels each times a hidden
    /// fraction that is a straight line over the bins between `lower` and `top`.
    async fn cpu_rising_sums_match_the_pixels_of_every_node() {
        let runner = WgpuRunner::new_adaptive_on(false).await.unwrap();
        let max_storage = runner.device.limits().max_storage_buffer_binding_size;
        for (width, height) in [(2, 1), (37, 23), (130, 67)] {
            let prepared = layers(width, height);
            let size = (width as u32, height as u32);
            let layers = runner.upload_prepared_layers(&prepared, None).unwrap();
            let topology = runner
                .integral_topology(size.0, size.1, true, max_storage)
                .unwrap();
            let receipts = Receipts::default();
            let [near, far] = runner
                .build_gpu_integral_trees(&layers, &topology, size, true, max_storage, &receipts)
                .unwrap();
            let start = read_words(&runner, &near).await.len();
            let far = read_words(&runner, &far).await;
            let places = crate::kernel::build_integral_topology(size.0, size.1);
            assert_eq!(far.len(), start + places.len() * 8);
            for (index, place) in places.iter().enumerate() {
                let record = |base: usize| {
                    let words: [u32; 8] = far[base..base + 8].try_into().unwrap();
                    words.map(f32::from_bits)
                };
                let (sums, rise) = (record(index * 8), record(start + index * 8));
                let (lower, top) = (rise[4], rise[5]);
                let mut expected = [0.0_f64; 5];
                for y in place[0] >> 16..place[1] >> 16 {
                    for x in place[0] & 0xffff..place[1] & 0xffff {
                        let pixel = &prepared.pixels[(y * size.0 + x) as usize];
                        let coc = pixel.far_coc.abs();
                        let valid = pixel.far_valid.clamp(0.0, 1.0);
                        if valid <= 0.0 || coc <= 0.5 {
                            continue;
                        }
                        let bin = ((coc / 0.5).log2() * 1.5).clamp(0.0, 19.0);
                        assert!(
                            bin >= lower - 1e-4 && bin <= top + 1e-4,
                            "{width}x{height} node {index}: {bin} outside {lower} to {top}"
                        );
                        let weight = f64::from(valid / (coc * coc));
                        let hidden = 0.25 + 0.5 * f64::from(bin - lower);
                        for (sum, value) in expected.iter_mut().zip(pixel.far_rgba) {
                            *sum += f64::from(value / valid) * weight * hidden;
                        }
                        expected[4] += weight * hidden;
                    }
                }
                for (channel, expected) in expected.iter().enumerate() {
                    let slot = if channel == 4 { 6 } else { channel };
                    let actual = 0.25 * f64::from(sums[slot]) + 0.5 * f64::from(rise[slot]);
                    assert!(
                        (actual - expected).abs() <= 2e-5 * expected.abs().max(1e-3),
                        "{width}x{height} node {index}: {actual} != {expected}"
                    );
                }
            }
        }
    }
}
