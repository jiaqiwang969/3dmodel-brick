#!/usr/bin/env python3
"""
One-shot pipeline: 3D mesh (OBJ/STL) -> LEGO bricks (txt + LDraw) -> rendered PNG.

全部逻辑在本项目内完成，不再依赖外部 BrickGPT 仓库。

Usage example (project root):

  uv run python scripts/mesh2brick_render_cli.py \\
    --mesh /path/to/your_model.obj \\
    --out-base runs/your_model_bricks \\
    --world-dim 20 \\
    --x-rotation 90
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

from mesh2brick_local import Mesh2Brick
from model2brick_render.render_bricks import render_bricks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="3D mesh -> LEGO bricks (txt+LDraw) -> PNG via BrickGPT renderer."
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
        help="Output base path (writes .txt, .ldr, .png).",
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

    txt_path = out_base.with_suffix(".txt")
    ldr_path = out_base.with_suffix(".ldr")
    txt_path.write_text(bricks.to_txt())
    ldr_path.write_text(bricks.to_ldr())
    print(f"[done] bricks txt: {txt_path}")
    print(f"[done] bricks ldr: {ldr_path}")
    print(f"[info] #bricks: {len(bricks)}")

    # 本地渲染 PNG（使用项目内的 ImportLDraw + bpy）
    png_path = out_base.with_suffix(".png")
    print(f"[render] {ldr_path} -> {png_path}")
    render_bricks(str(ldr_path.resolve()), str(png_path.resolve()))
    print(f"[done] PNG: {png_path}")


if __name__ == "__main__":
    main()
