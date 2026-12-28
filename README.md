# openBokeh

openBokeh is a defocus plugin for Nuke. It works with a depth channel or deep data, and runs on the GPU or CPU.

![A classroom defocused by openBokeh, with the focus on a chair in the middle](docs/images/hero.jpg)

*Deep image rendered with Pixar's RenderMan. All the defocus is openBokeh.*

[Features](#features) · [Lens effects](#lens-effects) · [Benchmarks](#benchmarks) · [Requirements](#requirements) · [Install](#install) · [Getting started](#getting-started) · [Limitations](#limitations) · [Build](#build)

## Features

### GPU and CPU

*Rendered on a Mac Studio: Apple M5 Max, 32-core GPU, 18-core CPU, 36 GB memory. HD, deep input.*

![The same frame rendered on the GPU and on the CPU](docs/images/gpu_and_cpu.jpg)

openBokeh renders on the GPU, or entirely on the CPU. The results are the [same](#gpu-against-cpu).

### Deep input

![The deep image on the left, defocused by openBokeh on the right](docs/images/deep.jpg)

openBokeh reads depth directly from the deep samples, so there is no DeepToImage averaging foreground and background depth at the edges. Where a foreground edge or a semi-transparent surface has something behind it at a different depth, each is defocused by its own amount.

![Two close-ups of a fence in front of stadium seats: the sharp render, OpenDefocus 0.4.1 with depth, openBokeh with depth and openBokeh with deep](docs/images/fence.jpg)

*Render from the workshop ["The Racetrack"](https://www.youtube.com/watch?v=88uUfCQT3wY) by Hugo Guerra (Hugo's Desk), CG by Sajeel Shukla (CG RockStar).*

A depth channel has only one depth per pixel, so what is behind the wire of the fence is missing and the railing breaks up. The deep samples still have it, so the railing stays whole.

### Compared with RenderMan, ZDefocus and Bokeh

![The same crop in RenderMan, openBokeh, ZDefocus and Bokeh](docs/images/compare.jpg)

A crop of the foreground desk, with the focus on the blackboard at the back. The reference is RenderMan's own depth of field. openBokeh, ZDefocus and Bokeh all use the same deep image and camera settings. ZDefocus has no deep input, so it gets a DeepToImage. The measured difference is under [Quality](#quality).

### Rack focus

![Focus on the foreground, the midground and the background](docs/images/focus_pull.jpg)

Set the focus distance directly, or place the **focal point** in the Viewer on whatever should be in focus. The foreground and background defocus have separate multipliers, and **Focus Region Size** keeps a range of depth in focus.

### Aperture

![A disc, blades, curved blades, blades with a ring, an aspect ratio of 0.5 and a custom image](docs/images/aperture.jpg)

Use a disc, 3 to 32 blades, or any image on the **filter** input. Blades have controls for angle, curvature and ring, and the aspect ratio works on both discs and blades.

### Uniform defocus

![Defocus by depth, and the same defocus everywhere](docs/images/uniform.jpg)

**Uniform (2D)** applies the same defocus to the whole image, set in pixels. No depth is needed.

### Setup views

![The Focus view and the Grid Dots view](docs/images/views.jpg)

The **output** menu shows more than the final image. **Focus** marks what is in focus in green, the foreground in red and the background in blue. **Filter Shape** shows the aperture and **Highlight Boost** shows only the light it adds. **Dots** and **Grid Dots** are test patterns for judging the bokeh across the frame, with no input connected.

## Lens effects

The lens effects are in two tabs. **Lens | Shape** has what changes the shape of the bokeh, **Lens | Aberrations** what changes its colour and brightness. Every effect is off by default. More detail on the aberrations: [docs/lens_aberrations](docs/lens_aberrations/README.md).

<img src="docs/images/lens_shape_tab.png" width="440" alt="The Lens | Shape tab"> <img src="docs/images/lens_aberrations_tab.png" width="440" alt="The Lens | Aberrations tab">

All effects work together. Three looks on the clock scene, with deep input and at least five lens effects at once:

![The clock with coma, coma wing, cat's eye, spherical, axial and lateral aberration and Highlight Boost](docs/images/many_coma.jpg)

![The clock with six blades, astigmatism, spherical, axial and lateral aberration and Highlight Boost](docs/images/many_blades.jpg)

![The clock with astigmatism that swirls around the centre, an aspect ratio of 0.75, barn doors, spherical, axial and lateral aberration and Highlight Boost](docs/images/many_doors.jpg)

### Lens | Shape

#### Edge light loss

![Cat's eye and barn doors on the same lights, and cat's eye on a part of the clock scene: off, on with edge light loss 0, and on with edge light loss 1](docs/images/light_loss.jpg)

A bokeh is the light of one bright point, spread over the shape of the bokeh. Cat's eye and barn doors cut part of that shape off, so part of the light is blocked and the bokeh gets dimmer. **Edge light loss** controls this for both. It is on by default, at 1, to mimic a real lens. At 0 it is off: the bokeh keeps the full amount of light and looks brighter.

#### Cat's eye

![Cat's eye at 0, 0.5 and 1](docs/images/cats_eye.jpg)

Optical vignetting: the bokeh is clipped into a cat's eye shape towards the edges of the frame.

#### Barn doors

![Barn doors off, at 0.5 and 1, and at -0.5 and -1](docs/images/barn_doors.jpg)

Clips the bokeh with straight edges, like the flaps of a matte box. Top, bottom, left and right are set separately.

#### Astigmatism

![Astigmatism off, at 0.5 and 1, and at -0.5 and -1](docs/images/astigmatism.jpg)

Squeezes the bokeh into ovals, increasingly towards the corners.

#### Field curvature

![The focal plane in 3D with field curvature off, above 0 and below 0, and the Grid Dots view at 0, 1 and -1](docs/images/field_curvature.jpg)

The focal plane is a curved surface instead of a flat one. The centre of the frame keeps its focus distance. Above 0 the corners focus closer to the lens, below 0 farther away. At 1 the corners focus at half the distance, at -1 at twice the distance.

#### Coma

![What makes coma: light enters the lens at an angle, each ring of the lens makes its own circle, softer the farther it is from the tip, and all rings together form a comet](docs/images/coma_cause.jpg)

Light from near the edge of the frame enters the lens at an angle, and a lens with coma does not bring it to one point. Each ring of the lens makes its own circle of light instead. The farther out the ring, the larger its circle and the more it is shifted, and its light gets softer and fainter. All the circles on top of each other form a comet: the small ones pile up in a bright, crisp tip, the large ones make the soft tail.

In the centre of the frame there is no coma. It grows towards the corners and with the amount of defocus, so what is in focus stays sharp.

In the bokeh, coma mixes with the round shape of the defocus:

![How the bokeh at coma 0.8 is made: three rings of the lens with defocus alone, the same rings shifted by coma, and the render with the rings drawn on it](docs/images/coma_steps.jpg)

With defocus alone, the rings of the lens lie inside each other and make an even disc. Coma shifts them: the inner ring hardly moves, the outer ring moves the most. At the tip the rings crowd together, which makes it bright. On the other side they spread out and fade into the tail.

![Coma off, at 0.3 and 1, and at -0.3 and -1](docs/images/coma.jpg)

Low values give an egg shape with one bright end. Higher values give a comet with its tail pointing away from the centre, and negative values a teardrop that points the other way.

##### Coma wing

![What makes the wing, at coma wing 0, 0.5 and 1: where the light of the left and right half of the lens lands, and below it the bokeh at coma 0.8](docs/images/coma_wing_cause.jpg)

**Coma wing** pinches the comet. First the light from the left and right half of the lens squeezes into a point at the front. Then it crosses over: past the pinch the two sides have swapped, and they open into a small, bright wing. On the other side of the pinch is the long, faint tail.

![Coma wing at 0, 0.5 and 1 over the full frame, with coma 0.8 and with coma 0.3](docs/images/coma_wing.jpg)

The wing opens towards the corners, where coma is strongest. With a low coma, such as 0.3, coma wing only slims the bokeh into a drop.

### Lens | Aberrations

#### Highlight Boost

![A clock with Highlight Boost off, at 1 and at 2.5, and the highlights only layer](docs/images/highlight_boost.jpg)

Raises highlights above a threshold before the defocus, so their bokeh stands out. The boost can be even across the frame or increase towards its edges, as in Foundry's Bokeh node. The defocused highlights can also be written to their own layer, for example to add a glow.

#### Spherical aberration

![Spherical aberration off, at 1 and at -1, on lights and in the Grid Dots view](docs/images/spherical.jpg)

Shifts the light inside the bokeh towards its edge, for a soap bubble look, or towards its centre, for a softer falloff. The effect reverses between foreground and background: in the Grid Dots view, the dots above the middle row are behind the focus and the dots below it are in front.

#### Axial chromatic aberration

![The Grid Dots view with axial aberration at 1 and -1, in red / blue, blue / yellow and green / purple](docs/images/axial.jpg)

Red, green and blue focus at different distances. That puts a coloured fringe on everything out of focus, and it changes colour between foreground and background. The fringe can be red / blue, blue / yellow or green / purple, and a negative value swaps the two sides.

#### Lateral chromatic aberration

![Lateral aberration off, at 0.6 and at -0.6, full frame and zoomed in](docs/images/lateral.jpg)

Colour fringing that increases towards the corners, in and out of focus. Three settings change the fringe. The images below show them with lateral aberration at 1.

**Smooth** blends the fringe into a full spectrum. At 0 you get three separate copies in red, green and blue.

![Smooth at 0 and 1, full frame and zoomed in](docs/images/lateral_smooth.jpg)

**Swirl** rotates the fringe around the centre of the frame.

![Swirl at 0, 90 and -90, full frame and zoomed in](docs/images/lateral_swirl.jpg)

**Protect centre** keeps the middle of the frame clean, so only the edges get a fringe.

![Protect centre at 0 and 0.5, full frame](docs/images/lateral_protect.jpg)

#### Alpha for colour fringes

![Close-up of bars with lateral aberration. Top: the original alpha, the luminance alpha and the apChroma alphas as RGB. Below: the merge over grey that each of them gives](docs/images/alpha_merges.jpg)

Lateral and axial aberration move red, green and blue apart, so one alpha no longer fits all three. There are three ways to merge the result:

- **Original alpha:** the alpha does not cover the fringes, so a normal Merge leaves hard, dark edges.
- **Luminance alpha:** the alphas of the three colours are combined into one, which covers the fringes. A normal Merge gets smooth edges, but the fringes lose most of their colour. This is the default, set with **process single alpha from** on the **Lens | Aberrations** tab.
- **apChromaMerge:** each colour is merged with its own alpha, so the fringes keep their full colour.

To use apChromaMerge:

1. On the **Lens | Aberrations** tab, turn on **calculate per-channel alpha**.
2. Merge with **apChromaMerge** instead of a normal Merge: openBokeh goes into A, the background into B.

**How it works:** each colour needs its own alpha. openBokeh writes these three alphas to the `apChroma` layer: the red channel of the layer is the alpha for red, green for green and blue for blue.

![A branch with leaves and berries and strong lateral aberration: the output of openBokeh next to its apChroma layer as RGB](docs/images/apchroma_layer.jpg)

apChromaMerge does three merges over the background, one for each colour. The red of openBokeh goes over the red of the background with `apChroma.red` as the alpha. Green and blue work the same way.

![Diagram with close-ups: on the left openBokeh and its apChroma layer, split into red, green and blue. On the right the background runs down through Merge red, Merge green and Merge blue to the result. Each merge takes its colour of openBokeh as A and its channel of the apChroma layer as the alpha](docs/images/apchroma_merge.jpg)

## Benchmarks

**Test machine:** Mac Studio, Apple M5 Max, 32-core GPU, 18-core CPU, 36 GB memory, macOS 27.2, Nuke 16.1v2.

<!-- short -->

<!-- /short -->

<!-- headline -->A 120-frame HD rack focus with deep input takes openBokeh 34 s on the GPU or 1 min 21 s on the CPU. ZDefocus takes 3 min 24 s on the GPU, and Foundry's Bokeh 14 min 23 s on the CPU.<!-- /headline -->

![Rack focus, seconds per frame](docs/benchmarks/pull.png)

<!-- pull -->
| Node | GPU, per frame | CPU, per frame |
|---|---|---|
| openBokeh | 0.28 s | 0.67 s |
| ZDefocus | 1.70 s | 3.94 s |
| Bokeh with deep (CPU only) | CPU only | 7.20 s |
<!-- /pull -->

All three nodes used the same script, deep image and camera settings, with a disc aperture and no lens effects.

### On a laptop

**Test machine:** MacBook Pro, Apple M1, 8-core GPU, 8-core CPU, 16 GB memory, macOS 27.3, Nuke 16.1v2.

![The same rack focus on a MacBook Pro M1, seconds per frame](docs/benchmarks/macbook.png)

<!-- macbook -->
| Node | GPU, per frame | CPU, per frame |
|---|---|---|
| openBokeh | 2.42 s | 3.39 s |
| ZDefocus | 11.0 s | 17.3 s |
| Bokeh with deep (CPU only) | CPU only | 31.9 s |
<!-- /macbook -->

The same rack focus, averaged over 10 frames spread across the shot.

### By setup

![openBokeh by setup, seconds per frame](docs/benchmarks/setups.png)

**Slowest cases:** <!-- slow -->An HD frame of the clock scene with deep input takes about 14 s on the GPU and 10 s on the CPU with six lens effects together, and about 38 s on the GPU and 2 min 10 s on the CPU with strong coma and axial aberration.<!-- /slow --> On the GPU, the first frame of a session takes about a second longer.

### Quality

![The same image with an error of 20, 30 and 40 dB](docs/images/decibels.jpg)

**What dB means:** it says how close an image is to a reference. Higher is closer. The three images above are the same render with grain added until the error reaches 20, 30 and 40 dB. The scale is not linear: 6 dB more means half the error.

The reference here is RenderMan's own depth of field. Each tool's defocus is compared with it pixel by pixel, and the average difference becomes one number, the PSNR (peak signal-to-noise ratio).

![PSNR against RenderMan's depth of field](docs/benchmarks/quality.png)

<!-- db -->41.1 dB is a typical error of 0.9% of white, and 34.7 dB is 1.9%. In this frame Bokeh with deep input is about 2.1 times as far from RenderMan as openBokeh, and ZDefocus with front depth about 1.2 times.<!-- /db -->

![The difference from RenderMan, 10 times brighter, for openBokeh, ZDefocus and Bokeh](docs/images/difference.jpg)

*The difference from RenderMan, 10 times brighter. Black means no difference.*

It is an average over one frame of one scene, so small visible flaws and flicker hardly show in it.

### GPU against CPU

<!-- devices -->In 8 frames of the rack focus, compared as displayed in sRGB, 99.9% of the pixels match within 0.2% of the 0-1 display range. The largest difference in a single pixel is 2.2%.<!-- /devices -->

Settings, full tables and laptop results: [docs/benchmarks](docs/benchmarks/README.md).

## Requirements

- **Nuke** 15.0, 15.1, 15.2, 16.0, 16.1, 17.0 or 17.1, or the 17.2 and 18.0 betas.
- **macOS** on Apple Silicon, or **Linux** x86_64 (Rocky or Alma 8 and 9).
- There is no Windows or Intel Mac version.

**Test status:** so far only the macOS plugin for Nuke 16 has been used in actual comps. The other versions compile but have not been tested the same way, and the Linux plugins have **never been run in Nuke**. If you try one, please report how it went.

## Install

1. Download the zip for macOS or Linux, unzip it and move the `openBokeh` folder into your `.nuke` folder.
2. Add this line to `.nuke/init.py`:
   ```python
   nuke.pluginAddPath("./openBokeh")
   ```
3. Restart Nuke. openBokeh is in the Filter menu, or press Tab in the Node Graph and type its name.

**macOS:** the plugin is not notarized by Apple, so macOS may block it after the download. If you trust it, remove the quarantine flag:

```bash
xattr -dr com.apple.quarantine ~/.nuke/openBokeh
```

## Getting started

| Input | Connect |
|---|---|
| image | Image with a depth channel |
| deep | Optional: deep image. Replaces the colour and depth of the image input |
| cam | Optional: camera, for focal length and sensor width |
| filter | Optional: custom aperture image |

1. Connect a deep image to **deep**, or an image with a depth channel to **image**.
2. When using a depth channel, turn **1/z** on for Nuke's ScanlineRender and off for Arnold, V-Ray, Redshift and Blender.
3. Set **world scale** to the unit of your scene.
4. Set **focal length** and **aperture**, or connect the shot camera for the focal length and sensor width.
5. Place the **focal point** on whatever should be in focus.

## Limitations

- An image does not contain what is hidden behind a foreground object. When that object goes out of focus, openBokeh fills the gap from the surrounding pixels, which can be visible in fine detail.
- Coma always uses a round aperture: blades, ring, aspect ratio and custom aperture images are ignored.
- The maximum defocus size is 2000 pixels.
- GPU rendering has only been tested on Apple GPUs.

## Build

Building needs Rust, clang, Python 3 and an installed Nuke. It does not use a Nuke licence.

```bash
python3 tools/package.py
```

This builds the plugin for every supported Nuke version in `/Applications`, using the newest release of each, and writes one zip to `dist/`. Use `--only 16.1` for a single version, or `--nuke FOLDER` for a Nuke installed elsewhere.

The Linux plugins are also built on a Mac, in a Rocky Linux 8 container. This needs `colima` and `docker` from Homebrew, plus Foundry's Linux installers, which are unpacked but not installed:

```bash
python3 tools/linux/nuke_files.py Nuke*-linux-x86_64.tgz --to "build files"
NUKE_FILES="build files" tools/linux/build.sh
tools/linux/test.sh
```

Each release has one zip per platform. To support both from one install, unzip them into the same place: the plugins sit side by side in `builds/Mac` and `builds/Linux`. `python3 tools/package.py --join` checks that both zips in `dist/` match, and combines them into `openBokeh-VERSION.zip`.

`colima stop --profile rocky8` stops the container, and `colima delete --data --profile rocky8` deletes it with all its data.

### Test

```bash
cargo test --release --workspace -- --include-ignored
```

This includes the GPU tests. To skip them, leave out `-- --include-ignored`.

### Repository layout

| Folder | Contents |
|---|---|
| `crates/openbokeh-nuke` | The Nuke node |
| `crates/opendefocus` and the other crates | The defocus engine |
| `openBokeh` | The folder that Nuke loads |
| `docs` | Lens effects, images and benchmarks |
| `tools` | Build and packaging scripts |

## Licence and credits

openBokeh is licensed under the [EUPL-1.2](LICENSE). It is based on a modified version of [OpenDefocus](https://github.com/opendefocus/opendefocus) 0.4.1 by olivebowl and contributors, under the same licence.

The layout of the main tab follows apBokeh by Adrian Pueyo and Tony Lyons. Full credits and changes: [NOTICE.md](NOTICE.md).

The classroom scene is "Classroom" by Christophe Seux, CC0, from the [Blender demo files](https://www.blender.org/download/demo-files/). Rendered with Pixar's RenderMan, except for the right half of `uniform.jpg`, which was rendered with Blender. These images are not covered by the EUPL-1.2 and may not be sold or used in advertising. Sources and settings: [docs/images](docs/images/README.md).
