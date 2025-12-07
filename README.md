# 3D 模型 → 积木结构（model2brick-local）

本项目是一个**本地 3D 网格（OBJ/STL）→ 乐高积木结构**的最小可用示例，基于 BrickGPT 仓库中的 `mesh2brick` 算法做了轻量封装。

核心功能：

- 输入：任意 Open3D 支持的三角网格格式（推荐 OBJ / STL）；
- 输出：
  - `*.txt`：逐行 `hxw (x,y,z)` 形式的砖列表；
  - `*.ldr`：LDraw 格式，可在 LDraw 生态或原 BrickGPT 渲染脚本中可视化；
- 内置：
  - 砖库（`brick_library.json`）：砖 ID、尺寸、质量、LDraw 零件号；
  - 物理稳定性分析：使用 CVXPy + HiGHS 开源 MILP 求解。

---

## 目录结构

```text
02-3dmodel-brick/
  README.md
  pyproject.toml

  scripts/
    mesh2brick_cli.py         # CLI：mesh -> bricks（txt + ldr）
    mesh2brick_render_cli.py  # CLI：mesh -> bricks + PNG（本地集成渲染）

  src/
    mesh2brick_local/
      __init__.py             # 暴露 Mesh2Brick
      mesh2brick.py           # 网格归一化、体素化、调用 voxel2brick
      voxel2brick.py          # 核心 voxel -> brick 优化算法

      data/
        __init__.py
        brick_library.py      # 砖库加载、ID 与尺寸/partID 映射
        brick_library.json    # 实际砖规格（从原 mesh2brick 拷贝）
        brick_structure.py    # Brick / BrickStructure / ConnectivityBrickStructure

      stability_analysis/
        __init__.py
        stability_analysis_open_cvxpy.py  # CVXPy + HiGHS 版稳定性 MILP
        utils.py
```

---

## 环境与依赖

建议使用 [uv](https://docs.astral.sh/uv/) 管理 Python 环境。

### 1. Python & 依赖（包含本地渲染）

`pyproject.toml` 中声明了依赖：

- `numpy<2`
- `open3d`
- `networkx`
- `cvxpy`
- `highspy`
- `bpy==4.4.0`（Blender Python，用于本地 PNG 渲染）

要求 Python 版本：`>=3.11,<3.12`。

在项目根目录执行：

```bash
cd /Users/jqwang/134-lego-gpt/02-3dmodel-brick
uv sync
```

> 若你已经在 BrickGPT 仓库用过 `uv sync`，本地通常已经有对应 wheel 缓存，安装会比较快。

---

## 快速上手：mesh → 积木结构（不渲染）

假设你有一个 3D 模型 `your_model.obj`，在项目根目录下执行：

```bash
uv run python scripts/mesh2brick_cli.py \
  --mesh /path/to/your_model.obj \
  --out-base runs/your_model_bricks \
  --world-dim 20 \
  --x-rotation 90
```

脚本行为：

1. 使用 Open3D 读取网格，并做归一化：
   - 平移到原点；
   - 统一缩放到单位立方体内；
   - 绕 X 轴旋转（默认 90°，方便“竖直”对齐）。
2. 按 `world_dim^3` 体素网格体素化（默认 20×20×20）；
3. 调用 `Voxel2Brick`：
   - 初始贪心铺砖；
   - 通过图连通性和稳定性分数，对关键区域做拆分和重新合并；
4. 得到最终砖结构 `BrickStructure`：
   - `runs/your_model_bricks.txt`：文本形式；
   - `runs/your_model_bricks.ldr`：LDraw 格式。

输出示例：

```text
2x4 (2,1,0)
2x6 (2,3,0)
2x2 (2,0,0)
2x1 (2,0,1)
...
```

终端会打印类似信息：

```text
[info] Loading mesh: /path/to/your_model.obj
[info] World dim: 20^3, x_rotation=90.0
Finished in time: 139.2707 s | # bricks: 216 | # connected components: 1 | # min connected components possible: 1 | Stability: 0.0062
[done] #bricks: 216
[done] txt: runs/your_model_bricks.txt
[done] ldr: runs/your_model_bricks.ldr
```

---

## 一条命令：mesh → 积木 + PNG（本地渲染）

本项目已经集成了渲染逻辑（`ImportLDraw` + `bpy 4.4.0` + 本地 `render_bricks`），可以直接从 3D 模型得到 PNG。

示例（项目根目录）：

```bash
uv run python scripts/mesh2brick_render_cli.py \
  --mesh 1735_high.obj \
  --out-base runs/demo_1735_local \
  --world-dim 20 \
  --x-rotation 90
```

行为：

1. 用 `Mesh2Brick` 将 `1735_high.obj` 拆成积木结构；
2. 输出：
   - `runs/demo_1735_local.txt`
   - `runs/demo_1735_local.ldr`
3. 调用本项目内的 `model2brick_render/render_bricks.py` 渲染：
   - `runs/demo_1735_local.png`

你可以直接：

```bash
open runs/demo_1735_local.png
```

查看渲染结果。

只要你的 `~/ldraw` 零件库和 ImportLDraw 已按 BrickGPT 的说明配置好，这条命令同样适用于任意 `OBJ/STL`：

```bash
uv run python scripts/mesh2brick_render_cli.py \
  --mesh /path/to/your_model.obj \
  --out-base runs/your_model_bricks \
  --world-dim 20 \
  --x-rotation 90
```

---

## 代码要点

- `mesh2brick_local.mesh2brick.Mesh2Brick`

  ```python
  from mesh2brick_local import Mesh2Brick

  m2b = Mesh2Brick(world_dim=(20, 20, 20))
  bricks = m2b("/path/to/your_model.obj", x_rotation=90)

  print(bricks.to_txt())  # 文本积木列表
  print(bricks.to_ldr())  # LDraw 内容
  ```

  - `normalize_mesh`：平移 + 缩放 + 旋转；
  - `mesh2voxel`：用 Open3D 的 `VoxelGrid` 体素化，并映射到 `world_dim`；
  - `__call__`：`voxel2brick(...) -> BrickStructure`。

- `mesh2brick_local.voxel2brick.Voxel2Brick`

  - `__call__`：
    - 贪心铺砖初始化；
    - 通过连通性和稳定性分数做若干轮“删+重铺”；
  - 使用：
    - `ConnectivityBrickStructure` 维护砖-体素-图的关系；
    - `brick_library` 描述每种砖的尺寸和质量；
    - `stability_score`（CVXPy + HiGHS）做物理稳定性分析。

- `mesh2brick_local.data.brick_structure`

  - `Brick`：
    - `h, w, x, y, z`；
    - 支持 `from_txt` / `to_txt` / `to_ldr`；
    - 使用 `brick_library` 将尺寸映射到 LDraw 零件（`partID`）。
  - `BrickStructure`：
    - `to_txt()` / `to_ldr()`；
    - `brick_in_bounds` / `has_collisions` / `has_floating_bricks`；
    - `stability_scores()`：调用 `stability_analysis_open_cvxpy.stability_score`。

---

## Git 初始化与推送（示例）

如果你希望把本项目单独推到 GitHub，可在本机执行：

```bash
cd /Users/jqwang/134-lego-gpt/02-3dmodel-brick

git init
git add .
git commit -m "Initial commit: 3D model to LEGO brick converter"

# 在 GitHub 创建一个空仓库，比如 model2brick-local，然后：
git remote add origin git@github.com:<your-account>/model2brick-local.git
git push -u origin main
```

---

## 后续扩展方向

1. **参数可视化调优**

   - `world_dim`（体素分辨率）；
   - `max_failures`（优化迭代次数）；
   - `x_rotation`（对齐角度）。

2. **与 text-to-brick 联动**

   - 在 `01-brickgpt-local`（文本→积木）和本项目之间共享 `BrickStructure`；
   - 实现从 mesh→brick 之后再用 Qwen 提示“加屋顶/改形状”等。

3. **接入 GUI 或 Web**

   - 用 Gradio/Streamlit 做一个“拖模型 → 出砖结构 → 按钮渲染”的小应用；
   - 或与现有的 fortrot-ai / Hunyuan3D 工程打通，可视化整个 pipeline。
