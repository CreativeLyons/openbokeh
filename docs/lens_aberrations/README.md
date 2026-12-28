# Lens aberrations in openBokeh

What each aberration slider does, one at a time. Off on the left, on on the right.

![The lens aberrations, one at a time](lens_aberrations.png)

## Which one is it?

| What you see | Slider |
|---|---|
| Oval discs towards the corners | astigmatism |
| Sharp middle, soft corners | field curvature |
| Comets or teardrops towards the corners | coma |
| Discs with a bright rim, or with a soft glow in the middle | spherical aberration |
| Coloured rims on blurred things, anywhere in the picture | axial aberration |
| Coloured edges that grow towards the corners, on sharp things too | lateral aberration |

Axial and lateral aberration make the colour. Coma adds only fine lines of it.

## Astigmatism

Discs become ovals that point away from the centre, more so towards the corners. In the middle they stay round.

## Field curvature

The focus plane is bent instead of flat, so the corners go soft while the middle stays sharp.

- Above 0 the corners focus closer than the middle, below 0 farther away. At 1 they focus at half the distance, at -1 at twice the distance.

## Coma

![Coma from an egg to a comet, with wing, and a teardrop](../images/coma.jpg)

Not in the picture at the top, so here it is with other lens shapes. Discs bend out of shape towards the corners. It grows with the blur, so what is in focus stays sharp.

- Above 0 they become comets with the tail away from the centre, below 0 teardrops with the tip away from the centre. Low values give an egg with a bright end.
- coma wing folds the comet into a bright wing with a long, faint tail. It needs a coma of about 0.5 or more. coma colour draws fine green and red lines along the rims.
- The lens is round with it: blades, ring, aspect ratio and filter pictures have no effect.

## Spherical aberration

Light through the edge of the lens focuses at a slightly different distance than light through the middle. That changes how the light is spread inside a disc: a bright rim ("soap bubble") on one side of the focus, a bright middle that fades out on the other.

- Above 0: rim behind the focus, glow in front of it. Below 0: the other way round.
- Small discs show less of it. It fades in between a radius of 2 and 8 pixels.

## Axial aberration

Red, green and blue focus at different distances, so each colour gets its own size of disc. The bigger colours stick out as a rim. It is there in the middle of the picture too, and the colours flip between behind and in front of the focus, so they change during a rack focus.

- The menu beside it picks the colours: red / blue, blue / yellow or green / purple. The picture shows red / blue: blue rims behind the focus, red rims in front.

## Lateral aberration

The lens draws red, green and blue at slightly different sizes. The colours lie on top of each other in the middle and drift apart towards the corners, also on things that are in focus.

- Above 0 red moves out and blue in, below 0 the other way round.
- smooth: 0 gives three separate copies, 1 a full spectrum. swirl turns the fringes around the centre. protect centre keeps the middle free of them.

## About the picture

Real openBokeh renders on the GPU in Accurate, 27 December 2026. The scene is a few small lights and a grid of lines, 1040 x 700. The settings are much stronger than a real shot needs:

| Slider | Value |
|---|---|
| astigmatism | 0.8 |
| field curvature | 1 |
| spherical aberration | 0.7 |
| axial aberration | 0.7, red / blue |
| lateral aberration | 0.6, smooth 1 |
