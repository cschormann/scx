# scx-warp

A body bent, twisted, tapered or moved by a lattice of points, as one feature.

## What it handles

- Any map of `scx_deform::space`: a bend or a twist that starts and ends at planes, a taper, a
  lattice.
- A solid, or a sheet.
- A map that starts or ends inside the body: the faces it crosses are split there first.

## Main entry points

- `warp`: the body moved by a map, within an aim.
- `Warped`: a solid with its proof, or a sheet; what changed, and a report.
- `WarpError`: what refused, and at which step.

## How it fits

`scx-deform` moves a body by a map and refuses a face the map would crease. `scx-boolean` splits
faces. This crate puts the two together and proves a solid's result with `scx-check`; it
computes no geometry of its own.
