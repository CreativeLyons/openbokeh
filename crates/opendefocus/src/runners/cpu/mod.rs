//! A WGPU device that runs on the CPU, for machines without a GPU.
//!
//! The renderer talks to it exactly as it talks to a GPU. The shaders are the same source: `build.rs` compiles them as
//! C++, `kernels` runs them on every core, and `device` holds the buffers and textures and carries out the commands.
/// Buffers, textures and commands.
mod device;
/// The compiled shaders and the threads that run them.
mod kernels;

pub(crate) use device::device_and_queue;
#[cfg(test)]
pub(crate) use kernels::SPANS_IN_TEST;
