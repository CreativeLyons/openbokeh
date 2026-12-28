// Weights of single points of light, for the test view with dots and lines. It is joined to adaptive_convolution.wgsl and
// takes each weight from `aperture_weight`, so a point has the shape that the gather gives it, whatever the lens does.

// Cells in a row, which the host splits longer rows into. Matches `ROW_CELLS`.
const GRID_ROW_CELLS: u32 = 64u;
// Rows next to each other in a dispatch. Matches `DISPATCH_COLUMNS`.
const GRID_DISPATCH_COLUMNS: u32 = 1024u;

// Cells at equal steps, each of which adds up the same points.
struct GridRow {
    // Frame pixel of the first cell.
    at: vec2<f32>,
    // Pixels from one cell to the next.
    step: vec2<f32>,
    first_point: u32,
    points: u32,
    cells: u32,
    padding: u32,
};

struct GridPoint {
    // Frame pixel.
    place: vec2<f32>,
    // Signed CoC, which is never 0.
    coc: f32,
    // Pixels from which on its light does not reach a cell.
    reach: f32,
    // Light in each channel.
    light: vec4<f32>,
};

@group(1) @binding(0) var<storage, read> grid_rows: array<GridRow>;
@group(1) @binding(1) var<storage, read> grid_points: array<GridPoint>;

@compute @workgroup_size(64, 1, 1)
fn dot_grid(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) cell: u32) {
    let index = group.y * GRID_DISPATCH_COLUMNS + group.x;
    if index >= arrayLength(&grid_rows) { return; }
    let row = grid_rows[index];
    var sum = vec4<f32>(0.0);
    if cell < row.cells {
        let place = row.at + row.step * f32(cell);
        // The whole pixel only tells where in the frame the lens is looked through.
        let position = vec2<u32>(max(round(place), vec2<f32>(0.0)));
        for (var number = 0u; number < row.points; number++) {
            let point = grid_points[row.first_point + number];
            let distance = point.place - place;
            if dot(distance, distance) < point.reach * point.reach {
                sum += aperture_weight(position, distance, point.coc, 1.0) * point.light;
            }
        }
    }
    let start = (index * GRID_ROW_CELLS + cell) * 4u;
    output[start] = sum.x;
    output[start + 1u] = sum.y;
    output[start + 2u] = sum.z;
    output[start + 3u] = sum.w;
}
