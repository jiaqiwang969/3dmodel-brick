#!/usr/bin/env python3
"""
Minimal CLI: 3D mesh (OBJ/STL) -> LEGO brick structure (txt + LDraw).

Usage:

  uv run python scripts/mesh2brick_cli.py \
    --mesh path/to/model.obj \
    --out-base runs/model_bricks \
    --world-dim 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mesh2brick_local import Mesh2Brick


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a 3D mesh (OBJ/STL) to a LEGO brick structure."
    )
    parser.add_argument(
        "--mesh",
        type=str,
        required=True,
        help="Path to input mesh (OBJ / STL, etc. supported by Open3D).",
    )
    parser.add_argument(
        "--out-base",
        type=str,
        default="runs/output_mesh_bricks",
        help="Output base path (writes .txt and .ldr).",
    )
    parser.add_argument(
        "--world-dim",
        type=int,
        default=20,
        help="World dimension (voxel grid size along each axis).",
    )
    parser.add_argument(
        "--x-rotation",
        type=float,
        default=90.0,
        help="Rotation around X axis in degrees before voxelization.",
    )
    parser.add_argument(
        "--max-failures",
        type=int,
        default=10,
        help="Max refinement failures in voxel2brick optimization.",
    )
    args = parser.parse_args()

    mesh_path = Path(args.mesh)
    if not mesh_path.exists():
        raise SystemExit(f"Mesh file not found: {mesh_path}")

    out_base = Path(args.out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)

    print(f"[info] Loading mesh: {mesh_path}")
    print(f"[info] World dim: {args.world_dim}^3, x_rotation={args.x_rotation}")

    m2b = Mesh2Brick(
        world_dim=(args.world_dim, args.world_dim, args.world_dim),
        max_failures=args.max_failures,
    )
    bricks = m2b(str(mesh_path), x_rotation=args.x_rotation)

    print("[info] Writing outputs...")
    txt_path = out_base.with_suffix(".txt")
    ldr_path = out_base.with_suffix(".ldr")
    txt_path.write_text(bricks.to_txt())
    ldr_path.write_text(bricks.to_ldr())

    print(f"[done] #bricks: {len(bricks)}")
    print(f"[done] txt: {txt_path}")
    print(f"[done] ldr: {ldr_path}")


if __name__ == "__main__":
    main()

