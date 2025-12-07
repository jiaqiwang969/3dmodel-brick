"""
Open-source MILP version of the stability analysis using CVXPy + HiGHS.

This is a in-place port of the original Gurobi-based implementation in
stability_analysis/stability_analysis.py, keeping the public function
signature and output semantics identical:

  def stability_score(brick_structure, brick_library, cfg=StabilityConfig())
      -> (analysis_score, num_vars, num_constr, total_t, solve_t)

Key modeling changes to remove Gurobi-specific features:
- Bilinear complementarity n * f == 0 is linearized with big-M and boolean
  variables: either the normal or the tangential force is zero.
- abs() and max() are modeled with standard epigraph constraints.

Solver: HiGHS via CVXPy (pip install cvxpy highspy). No system-wide solver
installation is required.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import cvxpy as cp
import numpy as np

from .utils import gen_key, out_boundary


@dataclass
class StabilityConfig:
    g: float = 9.8
    T: float = 100
    brick_unit_height: float = 0.0096
    brick_unit_length: float = 0.0078
    visualize: bool = False
    print_log: bool = False
    world_dimension: Tuple[int, int, int] = (20, 20, 20)
    alpha: float = 0.001
    beta: float = 0.000001


def _sum(lst: List[Any]):
    # Robust sum over potentially empty lists of CVXPy expressions
    return cp.sum(cp.hstack(lst)) if len(lst) > 0 else 0


def stability_score(brick_structure: Dict[str, Dict[str, Any]],
                    brick_library: Dict[str, Dict[str, Any]],
                    cfg: StabilityConfig = StabilityConfig()):
    """Compute stability score heatmap using an MILP with open-source solvers.

    Arguments mirror the original Gurobi version. Returns the same tuple:
    (analysis_score, num_vars, num_constr, total_t, solve_t).
    """
    import time
    import matplotlib.pyplot as plt  # lazy import; used only if visualize=True

    # ---- Setup ----
    g_ = cfg.g  # N/kg
    T_ = cfg.T / 1000 * g_  # N
    brick_unit_height = cfg.brick_unit_height  # mm
    brick_unit_length = cfg.brick_unit_length  # mm
    print_log = cfg.print_log
    world_dim = cfg.world_dimension
    alpha = cfg.alpha
    beta = cfg.beta

    # Create a local structure that shifts z by +1 to simplify bottom connections
    lego_structure: Dict[str, Dict[str, Any]] = {}
    for k, v in brick_structure.items():
        vv = dict(v)
        vv["z"] = v["z"] + 1
        lego_structure[k] = vv

    # StableLego semantics: world occupancy uses (z - 1)
    world_grid = np.zeros(world_dim)
    for key in lego_structure.keys():
        b = lego_structure[key]
        bid = str(b["brick_id"])
        if b["ori"] == 0:
            hh = brick_library[bid]["height"]
            ww = brick_library[bid]["width"]
        else:
            ww = brick_library[bid]["height"]
            hh = brick_library[bid]["width"]
        bx, by, bz = b["x"], b["y"], b["z"] - 1
        for ii in range(bx, bx + hh):
            for jj in range(by, by + ww):
                world_grid[ii, jj, bz] = 1
    n_bricks = len(lego_structure)

    t_start = time.time()

    # ---- Variables ----
    # Keep magnitudes aligned with original implementation
    big_num = 10 * n_bricks
    big_M = 1e6

    # Per-brick aggregates (sums can go negative, absolutes are nonnegative)
    force_sum_x_pos = cp.Variable(n_bricks)
    force_sum_x_neg = cp.Variable(n_bricks)
    force_sum_x = cp.Variable(n_bricks)
    force_sum_y_pos = cp.Variable(n_bricks)
    force_sum_y_neg = cp.Variable(n_bricks)
    force_sum_y = cp.Variable(n_bricks)
    force_sum_z_pos = cp.Variable(n_bricks)
    force_sum_z_neg = cp.Variable(n_bricks)
    force_sum_z = cp.Variable(n_bricks)
    torque_sum_1_pos = cp.Variable(n_bricks)
    torque_sum_1_neg = cp.Variable(n_bricks)
    torque_sum_1 = cp.Variable(n_bricks)
    torque_sum_2_pos = cp.Variable(n_bricks)
    torque_sum_2_neg = cp.Variable(n_bricks)
    torque_sum_2 = cp.Variable(n_bricks)

    force_abs_sum_x = cp.Variable(n_bricks, nonneg=True)
    force_abs_sum_y = cp.Variable(n_bricks, nonneg=True)
    force_abs_sum_z = cp.Variable(n_bricks, nonneg=True)
    torque_abs_sum_1 = cp.Variable(n_bricks, nonneg=True)
    torque_abs_sum_2 = cp.Variable(n_bricks, nonneg=True)
    brick_max_f_down = cp.Variable(n_bricks, nonneg=True)

    constraints: List[cp.Constraint] = []

    # Lower bounds equivalent to lb=-big_num in Gurobi
    constraints += [
        force_sum_x_pos >= -big_num,
        force_sum_x_neg >= -big_num,
        force_sum_x >= -big_num,
        force_sum_y_pos >= -big_num,
        force_sum_y_neg >= -big_num,
        force_sum_y >= -big_num,
        force_sum_z_pos >= -big_num,
        force_sum_z_neg >= -big_num,
        force_sum_z >= -big_num,
        torque_sum_1_pos >= -big_num,
        torque_sum_1_neg >= -big_num,
        torque_sum_1 >= -big_num,
        torque_sum_2_pos >= -big_num,
        torque_sum_2_neg >= -big_num,
        torque_sum_2 >= -big_num,
    ]

    # Per-cell force variables
    force_dict: Dict[str, Dict[str, Any]] = {}
    sum_f_list: List[cp.Expression] = []  # used for beta * sum_f_up

    # First pass: allocate local contact/press variables where cells exist
    for key in lego_structure.keys():
        brick = lego_structure[key]
        brick_id = str(brick["brick_id"])
        if brick["ori"] == 0:
            h = brick_library[brick_id]["height"]
            w = brick_library[brick_id]["width"]
        else:
            w = brick_library[brick_id]["height"]
            h = brick_library[brick_id]["width"]
        brick_x = brick["x"]
        brick_y = brick["y"]
        brick_z = brick["z"] - 1

        four_pt = 1 if min(w, h) < 2 else 0  # 1xX has 4-pt connection, else 3-pt

        for x in range(brick_x, brick_x + h):
            for y in range(brick_y, brick_y + w):
                fkey = gen_key(x, y, brick_z)
                if fkey not in force_dict:
                    force_dict[fkey] = {}
                # Always record geometric metadata for all cells (even skipped bricks)
                force_dict[fkey]["four_pt_connection"] = four_pt
                force_dict[fkey]["brick_id"] = brick_id

                # Horizontal force from adjacent bricks
                if (out_boundary([x - 1, y], brick_x, brick_y, h, w)
                        and x - 1 >= 0 and world_grid[x - 1, y, brick_z] == 1):
                    force_dict[fkey]["external_x_pos"] = cp.Variable(nonneg=True)
                if (out_boundary([x + 1, y], brick_x, brick_y, h, w)
                        and x + 1 < world_dim[0] and world_grid[x + 1, y, brick_z] == 1):
                    force_dict[fkey]["external_x_neg"] = cp.Variable(nonneg=True)
                if (out_boundary([x, y - 1], brick_x, brick_y, h, w)
                        and y - 1 >= 0 and world_grid[x, y - 1, brick_z] == 1):
                    force_dict[fkey]["external_y_pos"] = cp.Variable(nonneg=True)
                if (out_boundary([x, y + 1], brick_x, brick_y, h, w)
                        and y + 1 < world_dim[1] and world_grid[x, y + 1, brick_z] == 1):
                    force_dict[fkey]["external_y_neg"] = cp.Variable(nonneg=True)

    # Second pass: walk all occupied cells to add top/bottom contact variables
    for i in range(world_dim[0]):
        for j in range(world_dim[1]):
            for k in range(world_dim[2]):
                if world_grid[i, j, k] == 0:
                    continue
                fkey = gen_key(i, j, k)

                # Top connection
                if k < world_dim[2] - 1 and world_grid[i, j, k + 1] != 0:
                    top_key = gen_key(i, j, k + 1)
                    top_four = force_dict[top_key]["four_pt_connection"]

                    # Horizontal knob presses at top
                    force_dict[fkey]["top_x_pos"] = cp.Variable(nonneg=True)
                    force_dict[fkey]["top_x_neg"] = cp.Variable(nonneg=True)
                    force_dict[fkey]["top_y_pos"] = cp.Variable(nonneg=True)
                    force_dict[fkey]["top_y_neg"] = cp.Variable(nonneg=True)

                    # Normal/tangential per connection point
                    n = 3 if top_four == 0 else 4
                    force_dict[fkey]["f_up"] = [cp.Variable(nonneg=True) for _ in range(n)]
                    force_dict[fkey]["n_down"] = [cp.Variable(nonneg=True) for _ in range(n)]

                # Bottom connection (k==0 means ground contact)
                if k == 0 or world_grid[i, j, k - 1] != 0:
                    cur_four = force_dict[fkey]["four_pt_connection"]

                    # Horizontal knob presses at bottom
                    force_dict[fkey]["bottom_x_pos"] = cp.Variable(nonneg=True)
                    force_dict[fkey]["bottom_x_neg"] = cp.Variable(nonneg=True)
                    force_dict[fkey]["bottom_y_pos"] = cp.Variable(nonneg=True)
                    force_dict[fkey]["bottom_y_neg"] = cp.Variable(nonneg=True)

                    # Normal/tangential per connection point
                    n = 3 if cur_four == 0 else 4
                    force_dict[fkey]["f_down"] = [cp.Variable(nonneg=True) for _ in range(n)]
                    force_dict[fkey]["n_up"] = [cp.Variable(nonneg=True) for _ in range(n)]

    # ---- Constraints and torque/force bookkeeping ----
    for key in lego_structure.keys():
        brick = lego_structure[key]
        brick_id = str(brick["brick_id"])
        if brick["ori"] == 0:
            h = brick_library[brick_id]["height"]
            w = brick_library[brick_id]["width"]
        else:
            w = brick_library[brick_id]["height"]
            h = brick_library[brick_id]["width"]
        brick_weight = brick_library[brick_id]["mass"] * g_
        brick_x = brick["x"]
        brick_y = brick["y"]
        brick_z = brick["z"] - 1
        center_x = brick_x + (h - 1) / 2
        center_y = brick_y + (w - 1) / 2

        sum_x_pos_list: List[cp.Expression] = []
        sum_x_neg_list: List[cp.Expression] = []
        sum_y_pos_list: List[cp.Expression] = []
        sum_y_neg_list: List[cp.Expression] = []
        sum_z_pos_list: List[cp.Expression] = []
        sum_z_neg_list: List[cp.Expression] = []
        torque1_pos_list: List[cp.Expression] = []
        torque1_neg_list: List[cp.Expression] = []
        torque2_pos_list: List[cp.Expression] = []
        torque2_neg_list: List[cp.Expression] = []
        brick_f_down_list: List[cp.Expression] = []

        for i in range(brick_x, brick_x + h):
            for j in range(brick_y, brick_y + w):
                fkey = gen_key(i, j, brick_z)

                # Horizontal presses due to adjacent bricks
                if "external_x_pos" in force_dict[fkey]:
                    constraints.append(
                        force_dict[fkey]["external_x_pos"]
                        == force_dict[gen_key(i - 1, j, brick_z)]["external_x_neg"]
                    )
                    sum_x_pos_list.append(force_dict[fkey]["external_x_pos"])
                    torque2_neg_list.append(brick_unit_height / 2 * force_dict[fkey]["external_x_pos"])
                if "external_x_neg" in force_dict[fkey]:
                    constraints.append(
                        force_dict[fkey]["external_x_neg"]
                        == force_dict[gen_key(i + 1, j, brick_z)]["external_x_pos"]
                    )
                    sum_x_neg_list.append(force_dict[fkey]["external_x_neg"])
                    torque2_pos_list.append(brick_unit_height / 2 * force_dict[fkey]["external_x_neg"])
                if "external_y_pos" in force_dict[fkey]:
                    constraints.append(
                        force_dict[fkey]["external_y_pos"]
                        == force_dict[gen_key(i, j - 1, brick_z)]["external_y_neg"]
                    )
                    sum_y_pos_list.append(force_dict[fkey]["external_y_pos"])
                    torque1_pos_list.append(brick_unit_height / 2 * force_dict[fkey]["external_y_pos"])
                if "external_y_neg" in force_dict[fkey]:
                    constraints.append(
                        force_dict[fkey]["external_y_neg"]
                        == force_dict[gen_key(i, j + 1, brick_z)]["external_y_pos"]
                    )
                    sum_y_neg_list.append(force_dict[fkey]["external_y_neg"])
                    torque1_neg_list.append(brick_unit_height / 2 * force_dict[fkey]["external_y_neg"])  # type: ignore

                # Top knob contact
                if "f_up" in force_dict[fkey]:
                    top_key = gen_key(i, j, brick_z + 1)

                    # Horizontal knob presses
                    sum_x_pos_list.append(force_dict[fkey]["top_x_pos"])  # type: ignore
                    sum_x_neg_list.append(force_dict[fkey]["top_x_neg"])  # type: ignore
                    sum_y_pos_list.append(force_dict[fkey]["top_y_pos"])  # type: ignore
                    sum_y_neg_list.append(force_dict[fkey]["top_y_neg"])  # type: ignore
                    constraints += [
                        force_dict[fkey]["top_x_pos"] == force_dict[top_key]["bottom_x_neg"],  # type: ignore
                        force_dict[fkey]["top_x_neg"] == force_dict[top_key]["bottom_x_pos"],  # type: ignore
                        force_dict[fkey]["top_y_pos"] == force_dict[top_key]["bottom_y_neg"],  # type: ignore
                        force_dict[fkey]["top_y_neg"] == force_dict[top_key]["bottom_y_pos"],  # type: ignore
                    ]

                    # Complementarity and vertical coupling to above cell
                    for t in range(len(force_dict[fkey]["f_up"])):
                        fu = force_dict[fkey]["f_up"][t]
                        nd = force_dict[fkey]["n_down"][t]
                        sum_z_pos_list.append(fu)
                        sum_z_neg_list.append(nd)
                        b = cp.Variable(boolean=True)
                        constraints += [
                            nd <= big_M * (1 - b),
                            fu <= big_M * b,
                            fu == force_dict[top_key]["f_down"][t],
                            nd == force_dict[top_key]["n_up"][t],
                        ]

                    torque1_pos_list.append(brick_unit_height / 2 * force_dict[fkey]["top_y_neg"])  # type: ignore
                    torque1_neg_list.append(brick_unit_height / 2 * force_dict[fkey]["top_y_pos"])  # type: ignore
                    torque2_pos_list.append(brick_unit_height / 2 * force_dict[fkey]["top_x_pos"])  # type: ignore
                    torque2_neg_list.append(brick_unit_height / 2 * force_dict[fkey]["top_x_neg"])  # type: ignore

                    if force_dict[top_key]["four_pt_connection"] == 1:
                        torque1_pos_list.append((j - center_y - 0.25) * brick_unit_length * force_dict[fkey]["f_up"][0])
                        torque1_neg_list.append((j - center_y - 0.25) * brick_unit_length * force_dict[fkey]["n_down"][0])
                        torque2_neg_list.append((i - center_x) * brick_unit_length * force_dict[fkey]["f_up"][0])
                        torque2_pos_list.append((i - center_x) * brick_unit_length * force_dict[fkey]["n_down"][0])
                        torque1_pos_list.append((j - center_y) * brick_unit_length * force_dict[fkey]["f_up"][1])
                        torque1_neg_list.append((j - center_y) * brick_unit_length * force_dict[fkey]["n_down"][1])
                        torque2_neg_list.append((i - center_x - 0.25) * brick_unit_length * force_dict[fkey]["f_up"][1])
                        torque2_pos_list.append((i - center_x - 0.25) * brick_unit_length * force_dict[fkey]["n_down"][1])
                        torque1_pos_list.append((j - center_y + 0.25) * brick_unit_length * force_dict[fkey]["f_up"][2])
                        torque1_neg_list.append((j - center_y + 0.25) * brick_unit_length * force_dict[fkey]["n_down"][2])
                        torque2_neg_list.append((i - center_x) * brick_unit_length * force_dict[fkey]["f_up"][2])
                        torque2_pos_list.append((i - center_x) * brick_unit_length * force_dict[fkey]["n_down"][2])
                        torque1_pos_list.append((j - center_y) * brick_unit_length * force_dict[fkey]["f_up"][3])
                        torque1_neg_list.append((j - center_y) * brick_unit_length * force_dict[fkey]["n_down"][3])
                        torque2_pos_list.append((i - center_x + 0.25) * brick_unit_length * force_dict[fkey]["n_down"][3])
                        torque2_neg_list.append((i - center_x + 0.25) * brick_unit_length * force_dict[fkey]["f_up"][3])
                    else:
                        torque1_pos_list.append((j - center_y - 0.125) * brick_unit_length * force_dict[fkey]["f_up"][0])
                        torque1_neg_list.append((j - center_y - 0.125) * brick_unit_length * force_dict[fkey]["n_down"][0])
                        torque2_pos_list.append((i - center_x + 0.125) * brick_unit_length * force_dict[fkey]["n_down"][0])
                        torque2_neg_list.append((i - center_x + 0.125) * brick_unit_length * force_dict[fkey]["f_up"][0])
                        torque1_pos_list.append((j - center_y) * brick_unit_length * force_dict[fkey]["f_up"][1])
                        torque1_neg_list.append((j - center_y) * brick_unit_length * force_dict[fkey]["n_down"][1])
                        torque2_pos_list.append((i - center_x - 0.25) * brick_unit_length * force_dict[fkey]["n_down"][1])
                        torque2_neg_list.append((i - center_x - 0.25) * brick_unit_length * force_dict[fkey]["f_up"][1])
                        torque1_pos_list.append((j - center_y + 0.125) * brick_unit_length * force_dict[fkey]["f_up"][2])
                        torque1_neg_list.append((j - center_y + 0.125) * brick_unit_length * force_dict[fkey]["n_down"][2])
                        torque2_pos_list.append((i - center_x + 0.125) * brick_unit_length * force_dict[fkey]["n_down"][2])
                        torque2_neg_list.append((i - center_x + 0.125) * brick_unit_length * force_dict[fkey]["f_up"][2])

                # Bottom cavity contact
                if "f_down" in force_dict[fkey]:
                    if brick_z > 0:
                        bottom_key = gen_key(i, j, brick_z - 1)
                    sum_x_pos_list.append(force_dict[fkey]["bottom_x_pos"])  # type: ignore
                    sum_x_neg_list.append(force_dict[fkey]["bottom_x_neg"])  # type: ignore
                    sum_y_pos_list.append(force_dict[fkey]["bottom_y_pos"])  # type: ignore
                    sum_y_neg_list.append(force_dict[fkey]["bottom_y_neg"])  # type: ignore
                    if brick_z > 0:
                        constraints += [
                            force_dict[fkey]["bottom_x_pos"] == force_dict[bottom_key]["top_x_neg"],  # type: ignore
                            force_dict[fkey]["bottom_x_neg"] == force_dict[bottom_key]["top_x_pos"],  # type: ignore
                            force_dict[fkey]["bottom_y_pos"] == force_dict[bottom_key]["top_y_neg"],  # type: ignore
                            force_dict[fkey]["bottom_y_neg"] == force_dict[bottom_key]["top_y_pos"],  # type: ignore
                        ]
                    for t in range(len(force_dict[fkey]["f_down"])):
                        fd = force_dict[fkey]["f_down"][t]
                        nu = force_dict[fkey]["n_up"][t]
                        sum_z_pos_list.append(nu)
                        sum_z_neg_list.append(fd)
                        sum_f_list.append(fd)
                        brick_f_down_list.append(fd)
                        b = cp.Variable(boolean=True)
                        constraints += [
                            nu <= big_M * (1 - b),
                            fd <= big_M * b,
                        ]
                        if brick_z > 0:
                            constraints += [
                                fd == force_dict[bottom_key]["f_up"][t],
                                nu == force_dict[bottom_key]["n_down"][t],
                            ]

                    # Weight distribution torques
                    torque1_neg_list.append((j - center_y) * brick_unit_length * (brick_weight / (h * w)))
                    torque2_pos_list.append((i - center_x) * brick_unit_length * (brick_weight / (h * w)))

        bidx = int(key) - 1
        # Aggregate sums, absolute epigraphs, and max epigraphs
        constraints += [
            force_sum_x_pos[bidx] == _sum(sum_x_pos_list),
            force_sum_x_neg[bidx] == _sum(sum_x_neg_list),
            force_sum_x[bidx] == force_sum_x_pos[bidx] - force_sum_x_neg[bidx],
            force_sum_y_pos[bidx] == _sum(sum_y_pos_list),
            force_sum_y_neg[bidx] == _sum(sum_y_neg_list),
            force_sum_y[bidx] == force_sum_y_pos[bidx] - force_sum_y_neg[bidx],
            force_sum_z_pos[bidx] == _sum(sum_z_pos_list),
            force_sum_z_neg[bidx] == _sum(sum_z_neg_list),
            force_sum_z[bidx] == force_sum_z_pos[bidx] - force_sum_z_neg[bidx] - brick_weight,
            torque_sum_1_pos[bidx] == _sum(torque1_pos_list),
            torque_sum_1_neg[bidx] == _sum(torque1_neg_list),
            torque_sum_1[bidx] == torque_sum_1_pos[bidx] - torque_sum_1_neg[bidx],
            torque_sum_2_pos[bidx] == _sum(torque2_pos_list),
            torque_sum_2_neg[bidx] == _sum(torque2_neg_list),
            torque_sum_2[bidx] == torque_sum_2_pos[bidx] - torque_sum_2_neg[bidx],
            # abs epigraphs
            force_abs_sum_x[bidx] >= force_sum_x[bidx],
            force_abs_sum_x[bidx] >= -force_sum_x[bidx],
            force_abs_sum_y[bidx] >= force_sum_y[bidx],
            force_abs_sum_y[bidx] >= -force_sum_y[bidx],
            force_abs_sum_z[bidx] >= force_sum_z[bidx],
            force_abs_sum_z[bidx] >= -force_sum_z[bidx],
            torque_abs_sum_1[bidx] >= torque_sum_1[bidx],
            torque_abs_sum_1[bidx] >= -torque_sum_1[bidx],
            torque_abs_sum_2[bidx] >= torque_sum_2[bidx],
            torque_abs_sum_2[bidx] >= -torque_sum_2[bidx],
        ]
        if len(brick_f_down_list) > 0:
            for v in brick_f_down_list:
                constraints.append(brick_max_f_down[bidx] >= v)

    # ---- Objective ----
    eq_expr = cp.sum(force_abs_sum_x + force_abs_sum_y + force_abs_sum_z + torque_abs_sum_1 + torque_abs_sum_2)
    if len(sum_f_list) > 0:
        sum_f_up = _sum(sum_f_list)
        sum_brick_max_f_down = cp.sum(brick_max_f_down)
        obj = eq_expr + alpha * sum_brick_max_f_down + beta * sum_f_up
    else:
        obj = eq_expr

    prob = cp.Problem(cp.Minimize(obj), constraints)

    # ---- Solve ----
    t_solve_start = time.time()
    prob.solve(solver=cp.HIGHS, verbose=bool(print_log))
    t_end = time.time()
    solve_t = t_end - t_solve_start
    total_t = t_end - t_start

    # ---- Results ----
    heatmap_color = np.zeros((world_dim[0], world_dim[1], world_dim[2], 3))
    for key in lego_structure.keys():
        brick = lego_structure[key]
        brick_id = str(brick["brick_id"])
        if brick["ori"] == 0:
            h = brick_library[brick_id]["height"]
            w = brick_library[brick_id]["width"]
        else:
            w = brick_library[brick_id]["height"]
            h = brick_library[brick_id]["width"]
        brick_x = brick["x"]
        brick_y = brick["y"]
        brick_z = brick["z"] - 1

        min_c = T_
        for i in range(brick_x, brick_x + h):
            for j in range(brick_y, brick_y + w):
                fkey = gen_key(i, j, brick_z)
                if "f_down" in force_dict[fkey]:
                    for t in range(len(force_dict[fkey]["f_down"])):
                        v = force_dict[fkey]["f_down"][t].value
                        if v is None:
                            continue
                        min_c = min(T_ - v, min_c)

        bidx = int(key) - 1
        for i in range(brick_x, brick_x + h):
            for j in range(brick_y, brick_y + w):
                cond = False
                for v in [
                    force_abs_sum_z[bidx],
                    force_abs_sum_x[bidx],
                    force_abs_sum_y[bidx],
                    torque_abs_sum_1[bidx],
                    torque_abs_sum_2[bidx],
                ]:
                    vv = v.value
                    if vv is not None and vv > 0:
                        cond = True
                        break
                if cond or min_c <= 0:
                    heatmap_color[i, j, brick_z, :] = 1
                else:
                    heatmap_color[i, j, brick_z, 0] = 1 - min_c / T_

    num_vars = sum(int(v.size) for v in prob.variables())
    num_constr = len(prob.constraints)
    analysis_score = heatmap_color[:, :, :, 0]
    return analysis_score, num_vars, num_constr, total_t, solve_t
