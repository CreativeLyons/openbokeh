# openBokeh benchmarks

<!-- state -->
openBokeh, 28 December 2026. The rack focus: 28 December 2026. ZDefocus and Bokeh were measured on 26 December 2026 and not again, because their nodes have not changed. The laptop: 26 December 2026.
<!-- /state -->

All times are seconds per frame, measured **inside Nuke 16.1v2** with a Performance Benchmark plugin that reads how long each frame of a Write takes. That includes reading the input and writing the EXR. The quality numbers are the only ones measured outside Nuke.

## A full focus pull

![A full focus pull, seconds per frame](pull.png)

<!-- pull -->
| Node | GPU, per frame | CPU, per frame |
|---|---|---|
| openBokeh | 0.28 s | 0.67 s |
| ZDefocus | 1.70 s | 3.94 s |
| Bokeh with deep (CPU only) | CPU only | 7.20 s |
<!-- /pull -->

The classroom in HD with deep, 120 frames, focus from the front desk to the blackboard. All three nodes sit in one script behind the same DeepRead, with the same lens. openBokeh and Bokeh read the deep. ZDefocus, which has no deep input, gets its picture and depth from a DeepToImage. Bokeh ran on the CPU, with "integrate front and back separately" off.

Settings: 25 mm, 32 mm sensor, f/0.25 (far more open than a real lens, so the blur is large), plain disc, no lens effects.

### On a small laptop

![The same pull on a MacBook Pro M1](macbook.png)

<!-- macbook -->
| Node | GPU, per frame | CPU, per frame |
|---|---|---|
| openBokeh | 2.42 s | 3.39 s |
| ZDefocus | 11.0 s | 17.3 s |
| Bokeh with deep (CPU only) | CPU only | 31.9 s |
<!-- /macbook -->

## openBokeh by setup

![openBokeh by setup, seconds per frame](setups.png)

<!-- setups -->
| Setup | GPU, per frame | CPU, per frame |
|---|---|---|
| Disc, depth channel | 0.16 s | 0.44 s |
| Disc, large defocus | 0.24 s | 0.55 s |
| 6 blades | 0.27 s | 0.93 s |
| Custom aperture image, tinted | 0.29 s | 1.44 s |
| Cat's eye | 0.23 s | 0.68 s |
| Astigmatism | 0.23 s | 0.71 s |
| Axial aberration with alphas | 0.44 s | 1.22 s |
| Five lens effects, no deep | 1.48 s | 2.05 s |
| Classroom, deep input | 0.22 s | 0.57 s |
| Clock with glass and hairs, deep input | 0.62 s | 1.39 s |
| Clock in 4K, deep input, 6 blades | 10.9 s | 26.6 s |
<!-- /setups -->

Focus changes on every frame, so nothing is cached. All rows are the classroom in HD with a depth channel, unless they say deep or clock. The classroom has the lens from above and its focus around 2.7 m. The clock has 100 mm, 36 mm sensor, f/5.6 and its focus at 0.5 m. Single effects are at 0.5. The five are cat's eye 0.5, spherical 0.4, astigmatism 0.3, axial 0.4 and lateral 0.2. Both colour alphas are on, which costs time only for the axial and the five effects row. The first frame is left out of the averages (see below).

## Where openBokeh is slow

- **Several lens effects with deep input.** <!-- slow -->An HD frame of the clock scene with deep input takes about 14 s on the GPU and 10 s on the CPU with six lens effects together, and about 38 s on the GPU and 2 min 10 s on the CPU with strong coma and axial aberration.<!-- /slow -->
- **4K with deep and blades.** The clock in 4K is by far the slowest setup in the table. Its blur is also twice as wide in pixels as in HD.
- **An aperture picture on the CPU.** On the GPU it costs little.
- **Colour alphas.** They add about 60% to axial aberration, so they are off by default.
- **The first frame on the GPU.** It takes about 1 to 1.5 s longer, once per session, while Nuke prepares the graphics card.

## Quality

![How close to a real render, in dB](quality.png)

<!-- quality -->
| Node and depth | Whole frame | Without windows | Edges | Front edges | Windows |
|---|---|---|---|---|---|
| openBokeh, front depth | 41.1 | 42.4 | 38.4 | 37.0 | 37.8 |
| ZDefocus, front depth | 39.6 | 41.0 | 37.2 | 36.1 | 36.2 |
| ZDefocus, DeepToImage depth | 38.2 | 39.5 | 34.7 | 33.8 | 35.0 |
| Bokeh, front depth | 37.3 | 39.0 | 33.9 | 31.6 | 33.4 |
| Bokeh, DeepToImage depth | 36.2 | 37.7 | 32.2 | 30.6 | 32.7 |
| Bokeh, deep input | 34.7 | 39.0 | 34.1 | 31.7 | 28.9 |
<!-- /quality -->

The classroom rendered twice in RenderMan: once sharp with deep, once with real depth of field. Each tool blurs the sharp one, and the result is compared with the real one. Higher is closer; 1 dB more is about 11% less error. Focus at 2.7 m.

The comparison uses display values (gamma 2.2) clipped to 0-1, averaged over 5 by 5 pixels so that render grain counts less. The error in percent is the root mean square difference, as a part of white.

- "Front depth" gives ZDefocus and Bokeh the depth of the front surface. That is kinder to them than the usual DeepToImage depth, which mixes distances at edges.
- This is **one frame of one scene**. The real render has a little grain of its own, which counts as an error for every tool.
- ZDefocus and Bokeh were rendered in Nuke, openBokeh with the same engine outside it.

## GPU against CPU

Frames of the focus pull that Nuke rendered on both, compared as they show on a screen, in steps of 255. Measured outside Nuke with `gpu_against_cpu.py`.

<!-- apart -->
| Frame | 99.9% of pixels are within | Largest difference | Pixels off by more than 1 |
|---|---|---|---|
| 0 | 0.31 | 0.9 | 0 of 2,073,600 |
| 20 | 0.36 | 1.5 | 8 of 2,073,600 |
| 40 | 0.39 | 1.6 | 81 of 2,073,600 |
| 50 | 0.33 | 2.2 | 5 of 2,073,600 |
| 60 | 0.29 | 5.0 | 20 of 2,073,600 |
| 80 | 0.27 | 5.6 | 14 of 2,073,600 |
| 100 | 0.27 | 2.9 | 20 of 2,073,600 |
| 119 | 0.27 | 2.2 | 13 of 2,073,600 |
<!-- /apart -->

## Computers

- Mac Studio, Apple M5 Max, 18 CPU cores, 32 GPU cores, 36 GB, macOS 27.2: everything except the laptop chart.
- MacBook Pro, Apple M1, 8 CPU cores, 8 GPU cores, 16 GB, macOS 27.3: the laptop chart, 10 frames spread over the same pull.

Not measured: Linux, Nvidia or AMD graphics cards, Intel Macs, any Nuke other than 16.1.

## Remake the charts

All numbers live in `benchmarks.json`. One command draws the charts and fills the tables on this page:

```bash
/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13 -B docs/benchmarks/draw.py
```

It needs Python with Pillow. New times go in with `collect.py` (setups) and `collect_pull.py` (focus pull). `gpu_against_cpu.py` compares the pictures of both.
