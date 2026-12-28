//! Render backends. The adaptive modules and the WGPU runner exist only with the `wgpu` feature.
#[cfg(feature = "wgpu")]
/// Adaptive renderer types and stages.
pub mod adaptive;
#[cfg(feature = "wgpu")]
/// Internal streaming of large source frames for the adaptive renderer.
pub(crate) mod adaptive_streaming;
#[cfg(all(feature = "cpu", not(target_arch = "wasm32")))]
/// CPU device for machines without a GPU.
pub(crate) mod cpu;
#[cfg(feature = "wgpu")]
/// WGPU device, pipelines and dispatch.
mod wgpu;
#[cfg(feature = "wgpu")]
pub(crate) use wgpu::dot_grid;
#[cfg(feature = "wgpu")]
pub(crate) use wgpu::{
    DimLight, EvenSource, GATHER_OUTPUT_CHANNELS, MAX_BUFFER_BYTES, StreamGather, StreamSource, disc_shift,
    node_deviations,
};
#[cfg(feature = "wgpu")]
pub use wgpu::{TileFeatures, WgpuRunner};
