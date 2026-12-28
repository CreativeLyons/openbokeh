// The tile whose pixels share the walk of `destination` through the tree of an image aperture: its corner and its side. This
// file is compiled behind `adaptive_convolution.wgsl` where the pixels of a tile are neighbours; `adaptive_tile_walk.wgsl`
// has one of its own.
fn image_tile(destination: vec2<u32>) -> vec3<u32> {
    return vec3<u32>(destination / IMAGE_TILE * IMAGE_TILE, IMAGE_TILE);
}
