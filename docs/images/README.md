# Where the pictures come from

Nothing here is retouched. The pictures are shown as sRGB, put side by side and labelled. Every openBokeh picture was rendered in Accurate, outside Nuke with the node's own code, unless the table says otherwise.

## Scenes

| Scene | Author and licence | Rendered with |
|---|---|---|
| Clock, "a clockmaker's bench at night" | Made for openBokeh, built by a script without downloaded models or textures | RenderMan 28 |
| Classroom | "Classroom" by Christophe Seux, CC0, from the [Blender demo files](https://www.blender.org/download/demo-files/), converted to RenderMan | RenderMan 28. For `uniform.jpg`, right side: Blender Cycles |
| Coloured lights | Made for openBokeh, from numbers only | - |
| The Racetrack | Hugo Guerra (Hugo's Desk), CG by Sajeel Shukla (CG RockStar), from the workshop ["The Racetrack"](https://www.youtube.com/watch?v=88uUfCQT3wY). [For non-commercial use only](https://www.actionvfx.com/blog/nuke-cg-and-deep-compositing-workshop-free-assets-for-your-vfx-showreel). The render itself is not in this repo | Redshift |

The clock and the classroom are rendered with Pixar's RenderMan, under its non-commercial licence. These pictures are not covered by the EUPL-1.2 and may not be sold or used in advertising.

## Pictures

The classroom has a 25 mm lens, a 32 mm sensor and f/0.25: far more open than a real lens, so that the blur shows. The coloured lights have the same blur everywhere, a radius of 52 pixels at a width of 1500, unless it says otherwise.

| Picture | Scene and settings |
|---|---|
| `hero.jpg` | Classroom, deep, focus 2.7 m, disc, no effects |
| `gpu_and_cpu.jpg` | Classroom, deep: frame 50 of the focus pull in the [benchmarks](../benchmarks/README.md), rendered in Nuke 16.1v2 on both. The times are averages of all 120 frames |
| `fence.jpg` | The Racetrack, two close-ups of 300 by 200 pixels. 200 mm, 36 mm sensor, f/0.6, focus 76 m, disc. Same blur size in every version, all in Accurate, outside Nuke. OpenDefocus 0.4.1 is built from its unchanged source and rendered with its command line tool. It has no deep input |
| `deep.jpg` | Classroom, focus 7.83 m, the last frame of the focus pull in the [benchmarks](../benchmarks/README.md) |
| `compare.jpg` | A crop of the same. ZDefocus and Bokeh rendered in Nuke 16.1v2. The noise of the RenderMan render was taken out with RenderMan's denoiser |
| `focus_pull.jpg` | Classroom, deep, focus 1.25, 2.7 and 7 m |
| `aperture.jpg` | Lights. Curvature 0, 0.55 and 0.6, aspect ratio 0.5. The own picture is a heart |
| `many_coma.jpg` | Clock, deep, 100 mm, 36 mm sensor, f/5.6, focus 0.5 m. Protect centre 0.4, boost above 0.7. Coma 0.8, wing 0.5, cat's eye 0.4, spherical 0.3, axial 0.35, lateral 0.4, boost 0.6 |
| `many_blades.jpg` | The same. 6 blades, curvature 0.1, angle 12, astigmatism 0.7, spherical 0.9, axial 0.5 green / purple, lateral 0.5, boost 0.5 |
| `many_doors.jpg` | The same. Aspect ratio 0.75, barn doors 0.5, astigmatism -1, spherical 0.9, axial 0.5 blue / yellow, lateral 0.5, boost 0.4 |
| `light_loss.jpg` | Edge light loss 0 and 1. Lights, upper left corner: cat's eye 1 and barn doors 1. Clock, deep, focus 0.5 m, a part at the left: cat's eye 1 |
| `cats_eye.jpg` | Lights, full frame. 0.5 and 1 |
| `barn_doors.jpg` | Lights, full frame. 0.5 and 1, then -0.5 and -1 |
| `astigmatism.jpg` | Lights, full frame. 0.5 and 1, then -0.5 and -1 |
| `field_curvature.jpg` | Top: a drawing, not to scale. Bottom: the Grid Dots view, focus 3 m, 50 mm, 36 mm sensor, f/0.4, field curvature 1 and -1 |
| `coma_cause.jpg` | A drawing, not to scale, from the formula of the node: a ring of the lens at radius r lands as a circle of radius r², shifted by twice that |
| `coma_steps.jpg` | The first two are drawings from the formula of the node, the third is one light near the corner, rendered at coma 0.8, with the same rings on it |
| `coma.jpg` | Lights, full frame. Coma 0.3 and 1, then -0.3 and -1 |
| `coma_wing_cause.jpg` | Wing 0, 0.5 and 1. Top: drawings from the formula of the node. Bottom: one light near the corner, rendered at coma 0.8 and turned so that the centre of the frame is above |
| `coma_wing.jpg` | Lights, full frame. Wing 0, 0.5 and 1, with coma 0.8 and with coma 0.3 |
| `highlight_boost.jpg` | Clock, deep, the whole frame. 100 mm, 36 mm sensor, f/5.6, focus 0.5 m. Boost above 0.7, more towards edges off. The layer is shown with the boost off |
| `spherical.jpg` | Lights, a few of them, and Grid Dots. 1 and -1 |
| `axial.jpg` | The Grid Dots view, same settings as `field_curvature.jpg`. Axial 1 and -1 in the three colour pairs |
| `lateral.jpg` | Lights, full frame and a part at the upper right. 0.6 and -0.6 |
| `lateral_smooth.jpg` | The same with lateral 1. Smooth 0 and 1 |
| `lateral_swirl.jpg` | The same with lateral 1. Swirl 0, 90 and -90 |
| `lateral_protect.jpg` | Lights, full frame, with lateral 1. Protect centre 0 and 0.5 |
| `alpha_merges.jpg` | Close-up of the bars from three objects made for openBokeh, Uniform (2D) size 7, lateral 0.4. The alphas on top, below them the merges over grey with the formula of a Merge, not in Nuke. The original alpha is the one with **process single alpha from** off, the luminance alpha is what a new node gives (Rec 709), apChromaMerge has the three of the `apChroma` layer |
| `apchroma_layer.jpg` | The upper right of a branch made for openBokeh, Uniform (2D) size 5, lateral 0.8, and the alpha of each colour shown as RGB |
| `apchroma_merge.jpg` | A diagram, drawn, with close-ups of the branch of `apchroma_layer.jpg` |
| `uniform.jpg` | Classroom, by depth with focus 2.7 m, and Uniform (2D) |
| `views.jpg`, `lens_aberrations_tab.png` | From openBokeh in Nuke 16.1, 27 December 2026 |
| `lens_shape_tab.png` | The same, 28 December 2026, with the new order of the tab |
