# Credits and changes

openBokeh, copyright 2026 Tony Lyons. Licensed under the European Union Public Licence 1.2 (EUPL-1.2): see `LICENSE`.

It is a **modified version of OpenDefocus 0.4.1**, copyright olivebowl, Gilles Vink and the other OpenDefocus contributors, licensed under the EUPL-1.2 as well. The changes were made from 21 December 2026 on.

- Original project: https://github.com/opendefocus/opendefocus
- Source code of openBokeh: https://github.com/CreativeLyons/openbokeh

openBokeh is a separate project. It is not made or endorsed by the OpenDefocus authors.

## From OpenDefocus

| Part | Changed? |
|---|---|
| `crates/opendefocus`, the engine | Yes, a lot |
| `crates/bokeh-creator`, the aperture shapes | Yes |
| `crates/circle-of-confusion`, `crates/image-ndarray`, `crates/opendefocus-cli` | No |
| `test/images` and `examples/simple/toad.png` | No |
| `Cargo.toml`, `clippy.toml` and `rust-toolchain.toml` at the top | Only `Cargo.toml` |

The original files hold no copyright lines of their own, so none were removed.

## Changed or added by Tony Lyons, from 21 December 2026

- `crates/openbokeh-nuke`: new, the Nuke node.
- `crates/opendefocus`: CPU rendering, light and surfaces hidden behind the front of a deep image, steadier edges and small blurs in focus pulls, solid alpha, lens effects (barn doors, edge light loss, coma, field curvature, smooth lateral and axial aberration, Highlight Boost), an even blur without depth, a test view with a grid of dots and lines, speedups on the GPU and CPU, and tests for these.
- `crates/bokeh-creator`: the aspect ratio is now width over height, blades without curvature have straight sides, and tests and three test pictures for these.
- `openBokeh`, `tools`, `docs` and everything else not named on this page: new.
- The crates were moved to the top of this repo, and the tools, docs and other plugins of OpenDefocus were left out.

## From apBokeh

openBokeh is also built on **apBokeh** by Adrian Pueyo and Tony Lyons: the layout of the node's front tab and many of its knob names come from it.

## Ideas from other tools

No code was taken from these.

- **apChroma** by Adrian Pueyo: an alpha for each colour, in a layer called `apChroma` so that its merge nodes can read it.
- **Bokeh**, the node in Nuke: Highlight Boost brightens highlights in the same way by default.

## Test scenes

- **Classroom** by Christophe Seux, from the [Blender demo files](https://www.blender.org/download/demo-files/) (CC0), converted to RenderMan. The scene is not in this repo.
- **Clock** and the small moving shots were made for openBokeh, without downloaded models or textures.
- Most pictures of these scenes were rendered with Pixar's RenderMan under its non-commercial licence. They are here to show and explain openBokeh. Pixar does not allow such pictures to be sold or used in commercial advertising, so the EUPL-1.2 does not cover them.

## Other software

The plugin contains Rust libraries under their own licences. The zip lists them with their texts in `THIRD_PARTY_LICENSES_Mac.txt` and `THIRD_PARTY_LICENSES_Linux.txt`.

Nuke is a trademark of The Foundry Visionmongers Ltd. RenderMan is a trademark of Pixar. All other names belong to their owners. openBokeh is not made or endorsed by any of them. No Nuke source code or libraries are included.
