"""Parse OSM ferris wheels and draw them as building meshes."""
import math
import numpy as np
import shapely
from shapely import STRtree

LAYERS = ('wheel',)
H = None
WHEELS = []
WTREE = None
WHEELS_BY_TILE = {}

def is_wheel(tags):
    return tags.get('attraction') == 'big_wheel' or tags.get('man_made') in ('ferris_wheel', 'big_wheel')
def wants_area(tags):
    return is_wheel(tags)
def collect_node(layers, tags, x, y, oid):
    if is_wheel(tags):
        layers['wheel'].append((shapely.Point(x, y), tags.get('name', ''), tags.get('height', ''), tags.get('direction', ''), 'n%d' % oid))
def collect_area(layers, tags, geom, oid):
    if is_wheel(tags):
        layers['wheel'].append((geom, tags.get('name', ''), tags.get('height', ''), tags.get('direction', ''), 'a%d' % oid))
def wheel_area(geom):
    return geom is not None and (not geom.is_empty) and geom.geom_type != 'Point' and geom.area >= 8
def get_all_wheels():
    return list(WHEELS)
def get_one_wheel(i):
    return WHEELS[i]
def get_many_wheels(keep):
    return [i for i, wheel in enumerate(get_all_wheels()) if keep(wheel)]
def get_many_tile_wheels(tx, ty):
    return list(WHEELS_BY_TILE.get((tx, ty), []))
def load_one_wheel(row):
    geom, name, ht, direc, oid = row
    if geom is None or geom.is_empty: return None
    return (geom, name or '', ht or '', direc or '', oid or '')
def load_many_wheels(rows):
    raw = [wheel for wheel in (load_one_wheel(row) for row in rows or []) if wheel]
    areas = [w for w in raw if wheel_area(w[0])]
    out = list(areas)
    for wheel in raw:
        if wheel_area(wheel[0]): continue
        pt = wheel[0] if wheel[0].geom_type == 'Point' else wheel[0].centroid
        if any(area[0].distance(pt) < 25 for area in areas): continue
        out.append(wheel)
    return out
def index_one_wheel(i, host):
    wheel = get_one_wheel(i)
    pt = wheel[0].centroid if wheel[0].geom_type != 'Point' else wheel[0]
    WHEELS_BY_TILE.setdefault((int(pt.x // host.TILE), int(pt.y // host.TILE)), []).append(i)
def prepare(host):
    global H, WHEELS, WTREE, WHEELS_BY_TILE
    H = host
    WHEELS = load_many_wheels(host.L.get('wheel', []))
    WTREE = STRtree([(w[0] if wheel_area(w[0]) else (w[0] if w[0].geom_type == 'Point' else w[0].centroid).buffer(18)) for w in WHEELS]) if WHEELS else None
    WHEELS_BY_TILE = {}
    for i in range(len(WHEELS)): index_one_wheel(i, host)
    host.WHEELS = WHEELS
    host.log('wheels', len(WHEELS))
def covers_one_wheel(geom, height, name, j):
    wg, wn, *_ = get_one_wheel(j)
    if wn and name and wn.lower() == name.lower(): return True
    if not wheel_area(wg):
        pt = wg if wg.geom_type == 'Point' else wg.centroid
        return geom.distance(pt) < 12 and (height is None or height > 20)
    try: overlap = geom.intersection(wg).area
    except Exception: return False
    if overlap > 0.45 * min(geom.area, wg.area): return True
    return overlap > 40 and height is not None and height > 24
def skip_building(host, geom, height, name, x, n):
    if WTREE is None: return False
    return any(covers_one_wheel(geom, height, name, int(j)) for j in WTREE.query(geom, predicate='intersects'))
def wheel_pose(geom, ht, direc):
    height = H.parse_num(ht); face = H.parse_num(direc)
    if wheel_area(geom):
        poly = geom if geom.geom_type == 'Polygon' else next(H.polys(geom), None)
        obb = H.obb(poly) if poly is not None else None
        if obb is None:
            cx, cn = float(geom.centroid.x), float(geom.centroid.y); ux, un = 1.0, 0.0
            diam = max(12.0, math.sqrt(max(geom.area, 1.0)) * 2); thick = 6.0
        else:
            corners, major, minor, _ = obb; cx, cn = float(corners[:, 0].mean()), float(corners[:, 1].mean())
            delta = corners[1] - corners[0]; length = math.hypot(float(delta[0]), float(delta[1])) or 1.0
            ux, un = float(delta[0] / length), float(delta[1] / length); diam, thick = float(major), max(float(minor), 3.5)
    else:
        cx, cn = float(geom.x), float(geom.y)
        diam = (height * 0.9) if height else 32.0; thick = max(4.5, diam * 0.12)
        ang = math.radians(face if face is not None else 90.0)
        fx, fn = math.sin(ang), math.cos(ang); ux, un = -fn, fx
    if height is None: height = diam * 1.12
    diam = min(diam, max(height * 0.98, 8.0)); radius = max(4.0, diam / 2.0)
    hub = max(radius + 1.5, height - radius)
    return cx, cn, ux, un, radius, thick, float(height), hub
def add_box(verts, faces, origin, axes, half):
    origin = np.asarray(origin, float); axes = np.asarray(axes, float); half = np.asarray(half, float); base = len(verts)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                verts.append(origin + sx * half[0] * axes[0] + sy * half[1] * axes[1] + sz * half[2] * axes[2])
    for a, b, c, d in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        faces.extend((base + a, base + b, base + c, base + a, base + c, base + d))
def add_one_rim(verts, faces, pose, k, nseg):
    cx, cn, ux, un, radius, thick, height, hub, z0, axis_v, rim_w, rim_t = pose
    th = 2 * math.pi * k / nseg; s, c = math.sin(th), math.cos(th)
    px, pn, pz = cx + ux * radius * s, cn + un * radius * s, z0 + hub + radius * c
    tang = np.array([ux * c, un * c, -s]); rad = np.array([ux * s, un * s, c])
    add_box(verts, faces, (px, pn, pz), (tang, rad, axis_v), (max(0.7, math.pi * radius / nseg), rim_w, rim_t))
    if k % 2: return
    axis_u = np.array([ux, un, 0.0]); axis_z = np.array([0.0, 0.0, 1.0])
    cap_z = pz - max(1.6, radius * 0.045)
    add_box(verts, faces, (px, pn, cap_z), (axis_u, axis_v, axis_z), (max(1.1, radius * 0.035), max(0.7, thick * 0.18), max(1.3, radius * 0.04)))
def add_one_spoke(verts, faces, pose, k, nspk):
    cx, cn, ux, un, radius, thick, height, hub, z0, axis_v, rim_w, rim_t = pose
    th = 2 * math.pi * k / nspk; s, c = math.sin(th), math.cos(th)
    mx, mn, mz = cx + ux * radius * 0.5 * s, cn + un * radius * 0.5 * s, z0 + hub + radius * 0.5 * c
    spoke = np.array([ux * s, un * s, c]); side = np.array([-un * c, ux * c, s])
    add_box(verts, faces, (mx, mn, mz), (spoke, axis_v, side), (radius * 0.5, max(0.18, thick * 0.06), max(0.18, radius * 0.012)))
def add_one_leg(verts, faces, cx, cn, ux, un, vx, vn, hub, z0, radius, thick, sgn):
    axis_u = np.array([ux, un, 0.0]); axis_v = np.array([vx, vn, 0.0]); axis_z = np.array([0.0, 0.0, 1.0])
    lx, ln = cx + vx * max(thick * 0.55, radius * 0.08) * sgn, cn + vn * max(thick * 0.55, radius * 0.08) * sgn
    add_box(verts, faces, (lx, ln, z0 + hub * 0.5), (axis_u, axis_v, axis_z), (max(0.45, radius * 0.018), max(0.45, thick * 0.08), hub * 0.5))
def wheel_mesh(geom, ht, direc):
    cx, cn, ux, un, radius, thick, height, hub = wheel_pose(geom, ht, direc)
    z0 = float(H.height(cx, cn)); vx, vn = -un, ux
    axis_u = np.array([ux, un, 0.0]); axis_v = np.array([vx, vn, 0.0]); axis_z = np.array([0.0, 0.0, 1.0])
    verts, faces = [], []; nseg = 28 if radius > 20 else 20; nspk = 12 if radius > 20 else 8
    pose = (cx, cn, ux, un, radius, thick, height, hub, z0, axis_v, max(0.55, radius * 0.018), max(0.45, thick * 0.22))
    for k in range(nseg): add_one_rim(verts, faces, pose, k, nseg)
    for k in range(nspk): add_one_spoke(verts, faces, pose, k, nspk)
    add_box(verts, faces, (cx, cn, z0 + hub), (axis_u, axis_v, axis_z), (max(1.4, radius * 0.06), max(1.1, thick * 0.28), max(1.4, radius * 0.06)))
    for sgn in (-1.0, 1.0): add_one_leg(verts, faces, cx, cn, ux, un, vx, vn, hub, z0, radius, thick, sgn)
    bounds = (cx - radius - thick, cn - radius - thick, cx + radius + thick, cn + radius + thick)
    return np.asarray(verts, float), np.asarray(faces, 'i8'), z0, z0 + height, bounds
def emit_one_wheel(host, i, full, mid, rec, tall, footprints, ox, on):
    geom, name, ht, direc, _ = get_one_wheel(i)
    verts, faces, z0, top, bounds = wheel_mesh(geom, ht, direc)
    landmark = host.landmark(name); style_name, tint = landmark if landmark else ('structure', 9)
    style = host.STY[style_name]; rnd = host.rnd01(bounds[0], bounds[1])
    rec(*bounds, z0, top, name)
    full.add(verts, z0, style, rnd, faces, top, ox, on, tint)
    mid.add(verts, z0, style, rnd, faces, top, ox, on, tint)
    foot = geom if wheel_area(geom) else geom.buffer(max(8.0, (top - z0) * 0.35))
    tall.append((verts, z0, style, rnd, faces, top, float(foot.area), tint))
    footprints.append(foot)
def emit_buildings(host, tx, ty, full, mid, rec, tall, footprints, ox, on):
    for i in get_many_tile_wheels(tx, ty):
        emit_one_wheel(host, i, full, mid, rec, tall, footprints, ox, on)
