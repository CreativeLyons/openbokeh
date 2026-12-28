# openBokeh 0.1.0

openBokeh is a defocus plugin for Nuke. It works with a depth channel or deep data, and runs on the GPU or CPU.

Features, benchmarks and source code: https://github.com/CreativeLyons/openbokeh

## Requirements

- **Nuke** 15.0, 15.1, 15.2, 16.0, 16.1, 17.0 or 17.1, or the 17.2 and 18.0 betas.
- **macOS** on Apple Silicon, or **Linux** x86_64 (Rocky or Alma 8 and 9).
- There is no Windows or Intel Mac version.

**Test status:** so far only the macOS plugin for Nuke 16 has been used in actual comps. The other versions compile but have not been tested the same way, and the Linux plugins have **never been run in Nuke**. If you try one, please report how it went.

## Install

1. Move the `openBokeh` folder into your `.nuke` folder.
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

## Licence and credits

openBokeh is copyright 2026 Tony Lyons and licensed under the [EUPL-1.2](LICENSE). It is based on a modified version of OpenDefocus 0.4.1 by olivebowl and contributors, under the same licence. The layout of the main tab follows apBokeh by Adrian Pueyo and Tony Lyons. Full credits and changes are in [NOTICE.md](NOTICE.md), and the library licences are in the `THIRD_PARTY_LICENSES` file.
