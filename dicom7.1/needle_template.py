"""Perineal needle-insertion template for undetermined needle locations.

Prostate HDR implants use a template: a plate of parallel holes. Each hole
defines one candidate needle. Later optimisation can choose which holes to
use. This module only builds the template from the target structures.
No RTPLAN geometry is used.

Direction
---------
Needles are parallel. ``insertion_direction`` points from the template into
the target (entry → tip).

The axis is the principal axis of the target (PTV, or CTV if there is no
PTV) that is most aligned with patient superior. That axis follows the
apex-to-base direction of the target, which is the usual transperineal
insertion sense. The axis is oriented toward superior (+Z).

If the target has no cranio-caudal principal axis, the patient superior
direction ``[0, 0, 1]`` is used.

Grid
----
Candidate holes lie on a rectangular lattice in the template plane, which
is perpendicular to the insertion direction. Default spacing is 5 mm, the
usual prostate-template pitch. The lattice covers the projected target
plus a margin. A hole is kept when its needle intersects the target box
expanded by that margin.
"""

import numpy as np

from needle_mesh import line_aabb_intersection, structure_search_bounds


TEMPLATE_SPACING_MM = 5.0     # hole pitch of a standard prostate template
TEMPLATE_MARGIN_MM = 10.0     # extra coverage beyond the projected target
TEMPLATE_OFFSET_MM = 10.0     # template plane this far beyond the target, entry side
TEMPLATE_TIP_MARGIN_MM = 5.0  # needle continues this far past the target, tip side

_DIR_EPS = 1e-15
_AXIS_Z_MIN = 0.5             # treat the axis as cranio-caudal above this |z|


def _as_xyz(values):
    return np.asarray(values, dtype=np.float64).reshape(3)


def _unit(vector):
    v = _as_xyz(vector)
    n = float(np.linalg.norm(v))
    if n <= _DIR_EPS:
        raise ValueError("Cannot normalise a zero-length direction.")
    return v / n


def plane_axes(direction):
    """Orthonormal in-plane axes ``(u, v)`` perpendicular to ``direction``."""
    n = _unit(direction)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, helper)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def _mask_world_points(mask, origin, spacing):
    """World coordinates of occupied voxel centres, shape (M, 3)."""
    iz, iy, ix = np.where(mask)
    origin = _as_xyz(origin)
    spacing = _as_xyz(spacing)
    return np.column_stack([
        origin[0] + ix.astype(np.float64) * spacing[0],
        origin[1] + iy.astype(np.float64) * spacing[1],
        origin[2] + iz.astype(np.float64) * spacing[2],
    ])


def _union_mask(masks, names):
    combined = None
    for name in names:
        mask = masks.get(name)
        if mask is None or not np.any(mask):
            continue
        combined = mask.copy() if combined is None else (combined | mask)
    return combined


def template_target_names(ctv_names, ptv_names):
    """Structures whose projection sets the template coverage.

    PTV is preferred when present; otherwise the CTV is used.
    """
    if ptv_names:
        return list(ptv_names)
    return list(ctv_names)


def choose_insertion_direction(target_pts):
    """Choose a structure-based parallel-needle insertion axis.

    The axis is the target principal axis most aligned with patient
    superior, oriented toward +Z. If no such cranio-caudal axis exists,
    the patient superior direction is used.

    Returns
    -------
    direction : ndarray (3,)
        Unit vector, entry → tip.
    source : str
        ``"target_principal_axis"`` or ``"patient_superior"``.
    """
    fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    pts = np.asarray(target_pts, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 3:
        return fallback, "patient_superior"

    centred = pts - pts.mean(axis=0)
    cov = centred.T @ centred / float(len(pts))
    _evals, evecs = np.linalg.eigh(cov)

    best = None
    best_align = -1.0
    for i in range(3):
        axis = evecs[:, i]
        align = abs(float(axis[2]))
        if align > best_align:
            best_align = align
            best = axis

    if best is None or best_align < _AXIS_Z_MIN:
        return fallback, "patient_superior"

    direction = _unit(best)
    if direction[2] < 0.0:
        direction = -direction
    return direction, "target_principal_axis"


def _expand_box(box_min, box_max, margin_mm):
    margin = float(margin_mm)
    return _as_xyz(box_min) - margin, _as_xyz(box_max) + margin


def build_needle_template(
    masks,
    origin,
    spacing,
    target_names,
    spacing_mm=TEMPLATE_SPACING_MM,
    margin_mm=TEMPLATE_MARGIN_MM,
    offset_mm=TEMPLATE_OFFSET_MM,
    tip_margin_mm=TEMPLATE_TIP_MARGIN_MM,
):
    """Build a parallel-hole insertion template covering the target.

    Parameters
    ----------
    masks : dict[str, ndarray]
        Structure masks on the image grid, shape (nz, ny, nx).
    origin, spacing : array-like (3,)
        Image grid origin and voxel size in world mm.
    target_names : sequence of str
        Structures that the template must cover (PTV, or CTV if no PTV).
    spacing_mm, margin_mm, offset_mm, tip_margin_mm : float
        Hole pitch, coverage margin, entry-side plane offset, and tip-side
        needle extension.

    Returns
    -------
    template : dict
        Insertion axis, template plane, candidate holes, and candidate
        needle segments from the template plane to the tip side of the
        target.
    """
    if spacing_mm <= 0.0:
        raise ValueError("Template hole spacing must be positive.")

    target_mask = _union_mask(masks, target_names)
    if target_mask is None:
        raise ValueError("No target voxels available to place the needle template.")

    target_pts = _mask_world_points(target_mask, origin, spacing)
    target_centroid = target_pts.mean(axis=0)
    box_min, box_max = structure_search_bounds(
        masks, origin, spacing, names=target_names,
    )

    direction, source = choose_insertion_direction(target_pts)
    axis_u, axis_v = plane_axes(direction)

    along = (target_pts - target_centroid) @ direction
    s_min = float(along.min())
    s_max = float(along.max())
    plane_origin = target_centroid + direction * (s_min - float(offset_mm))
    insertion_depth = (s_max - s_min) + float(offset_mm) + float(tip_margin_mm)

    rel = target_pts - plane_origin
    target_u = rel @ axis_u
    target_v = rel @ axis_v
    centre_u = float((target_centroid - plane_origin) @ axis_u)
    centre_v = float((target_centroid - plane_origin) @ axis_v)

    u_min = float(target_u.min()) - float(margin_mm)
    u_max = float(target_u.max()) + float(margin_mm)
    v_min = float(target_v.min()) - float(margin_mm)
    v_max = float(target_v.max()) + float(margin_mm)

    i_min = int(np.ceil((u_min - centre_u) / spacing_mm - 1e-9))
    i_max = int(np.floor((u_max - centre_u) / spacing_mm + 1e-9))
    j_min = int(np.ceil((v_min - centre_v) / spacing_mm - 1e-9))
    j_max = int(np.floor((v_max - centre_v) / spacing_mm + 1e-9))

    keep_min, keep_max = _expand_box(box_min, box_max, margin_mm)

    holes_uv = []
    holes_xyz = []
    needle_tips = []
    hole_index = []
    hole_id = 0
    for j in range(j_min, j_max + 1):
        for i in range(i_min, i_max + 1):
            u = centre_u + i * float(spacing_mm)
            v = centre_v + j * float(spacing_mm)
            xyz = plane_origin + u * axis_u + v * axis_v
            t_enter, t_exit = line_aabb_intersection(
                xyz, direction, keep_min, keep_max,
            )
            if t_enter is None or t_exit is None or t_exit < t_enter:
                continue
            hole_id += 1
            holes_uv.append((u, v))
            holes_xyz.append(xyz)
            needle_tips.append(xyz + direction * insertion_depth)
            hole_index.append((i, j, hole_id))

    if not holes_xyz:
        raise ValueError("Needle template has no candidate holes over the target.")

    holes_uv = np.asarray(holes_uv, dtype=np.float64)
    holes_xyz = np.asarray(holes_xyz, dtype=np.float64)
    needle_tips = np.asarray(needle_tips, dtype=np.float64)
    angle_from_superior = float(np.degrees(np.arccos(np.clip(direction[2], -1.0, 1.0))))

    return {
        "insertion_direction": direction,
        "direction_source": source,
        "angle_from_superior_deg": angle_from_superior,
        "plane_origin": plane_origin,
        "axis_u": axis_u,
        "axis_v": axis_v,
        "spacing_mm": float(spacing_mm),
        "margin_mm": float(margin_mm),
        "offset_mm": float(offset_mm),
        "tip_margin_mm": float(tip_margin_mm),
        "insertion_depth_mm": float(insertion_depth),
        "target_names": list(target_names),
        "target_centroid": target_centroid,
        "target_box_min": box_min,
        "target_box_max": box_max,
        "holes_uv": holes_uv,
        "holes_xyz": holes_xyz,
        "needle_tips": needle_tips,
        "hole_ij": np.asarray([(i, j) for i, j, _hid in hole_index], dtype=int),
        "hole_ids": np.asarray([hid for _i, _j, hid in hole_index], dtype=int),
        "n_holes": int(len(holes_xyz)),
        "grid_index_range": {
            "i": (i_min, i_max),
            "j": (j_min, j_max),
        },
    }


def template_channel_geometry(template):
    """Candidate needles in the channel-geometry format used by the mesher.

    Each hole becomes one straight channel from the template plane to the
    tip-side end of the insertion depth. Hole ids are used as channel ids.
    """
    channels = []
    for hole_id, start, end in zip(
        template["hole_ids"], template["holes_xyz"], template["needle_tips"],
    ):
        channels.append({
            "channel_id": int(hole_id),
            "start": np.asarray(start, dtype=np.float64),
            "end": np.asarray(end, dtype=np.float64),
            "n_control_points": 2,
        })
    return channels


def print_needle_template(template):
    """Print the template axis, plane, and hole count."""
    d = template["insertion_direction"]
    p = template["plane_origin"]
    source = template["direction_source"]
    source_text = (
        "target principal axis"
        if source == "target_principal_axis"
        else "patient superior axis"
    )
    print(f"\n{'='*70}")
    print("NEEDLE INSERTION TEMPLATE")
    print(f"{'='*70}")
    print(f"  Direction source      : {source_text}")
    print(f"  Insertion direction   : [{d[0]:.4f}, {d[1]:.4f}, {d[2]:.4f}]  "
          f"(entry -> tip)")
    print(f"  Angle from superior   : {template['angle_from_superior_deg']:.2f} deg")
    print(f"  Template plane origin : [{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}] mm")
    print(f"  Hole spacing          : {template['spacing_mm']:g} mm")
    print(f"  Coverage margin       : {template['margin_mm']:g} mm")
    print(f"  Plane offset          : {template['offset_mm']:g} mm beyond the target")
    print(f"  Insertion depth       : {template['insertion_depth_mm']:.2f} mm")
    print(f"  Target coverage       : {template['target_names']}")
    print(f"  Candidate holes       : {template['n_holes']}")
