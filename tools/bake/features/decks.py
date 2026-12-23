"""Build bridge deck profiles and keep connecting roads at the same height."""
import math, collections, re
import numpy as np, shapely
from shapely import STRtree
from scipy import ndimage
from features import state
from features.state import DECK_HOLD, DECK_GRADE, JOIN_M, SPAN_KINDS

H = None

def bind(host):
    global H
    H = state.bind(host)
    return H

def get_all_roads():
    return list(range(len(H.ROADS)))
def get_one_road(k):
    return H.ROADS[k]
def get_many_roads(keep):
    return [k for k in get_all_roads() if keep(k)]
def get_all_rails():
    return list(range(len(H.RAILS)))
def get_one_rail(k):
    return H.RAILS[k]
def get_many_rails(keep):
    return [k for k in get_all_rails() if keep(k)]
def get_all_prof():
    return list(H.PROF)
def get_one_prof(tag, k):
    return H.PROF[(tag, k)]
def get_many_prof(keep):
    return [key for key in get_all_prof() if keep(key)]
def road_name(k):
    return (get_one_road(k)[8] or '').strip().lower()
def road_end_xy(k, end):
    c = get_one_road(k)[0].coords[0 if end == 0 else -1]
    return float(c[0]), float(c[1])
def key(c):
    return (round(c[0] * 4), round(c[1] * 4))
def prof_end_z(k, end):
    z = get_one_prof('r', k)[2]
    return float(z[0] if end == 0 else z[-1])
def deck_z(g, tag, k, c):
    s, _, z = get_one_prof(tag, k)
    return np.interp([shapely.line_locate_point(g, shapely.points(q)) for q in c], s, z)

def wants_span(tags):
    return bool(tags.get('bridge:structure') or tags.get('man_made') == 'bridge')
def get_many_span_rows():
    return [(g, st, nm) for g, st, nm in H.L.get('bridge_span', []) if st and g is not None and not g.is_empty]
def refine_one_struct(i, spans, tree):
    road = get_one_road(i)
    if not road[4] or H.BR_STRUCT[i]: return
    best = None
    for j in tree.query(road[0].buffer(36), predicate='intersects'):
        dist = road[0].distance(spans[j][0])
        if dist <= 36 and (best is None or dist < best[0]): best = (dist, spans[j][1])
    if best: H.BR_STRUCT[i] = best[1]
def refine_all_structs():
    spans = get_many_span_rows()
    if not spans: return
    tree = STRtree([g for g, _, _ in spans])
    for i in get_all_roads(): refine_one_struct(i, spans, tree)

def bridge_ground_one(x, n):
    wet = H.wet_at(x, n); h = float(H.height(x, n))
    if bool(wet): return 1.15
    if h > 24 and not H.WET.is_empty and shapely.Point(float(x), float(n)).distance(H.WET) < 36: return 1.15
    return h
def bridge_ground(x, n):
    if np.isscalar(x) or np.ndim(x) == 0: return bridge_ground_one(x, n)
    x = np.asarray(x, float); n = np.asarray(n, float); wet = np.asarray(H.wet_at(x, n), bool)
    out = np.array(H.height(x, n), float)
    if H.WET.is_empty: return out
    near = (~wet) & (out > 24) & (shapely.distance(shapely.points(x, n), H.WET) < 36)
    out[wet | near] = 1.15
    return out
def deck_clearance(ll, lyr, wet_frac, cl):
    try: ly = max(0.0, float(lyr))
    except Exception: ly = 1.0
    base = (5.2 if cl <= 2 else 4.4) + 3.0 * max(ly, 1.0)
    if wet_frac > 0.12 and ll > 160: base = max(base, min(68.0, 7.5 + ll * 0.03))
    return base
def profile(g, br, cl=3, lyr=1):
    ll = g.length; m = max(2, int(math.ceil(ll / 8)) + 1); s = np.linspace(0, ll, m)
    p = shapely.get_coordinates(shapely.line_interpolate_point(g, s)); zg = H.height(p[:, 0], p[:, 1])
    if not br: return s, p, zg
    wet = H.wet_at(p[:, 0], p[:, 1]); clr = deck_clearance(ll, lyr, float(wet.mean()) if len(wet) else 0.0, cl)
    if cl <= 1 and ll > 180 and len(wet) and float(wet.mean()) > 0.12:
        zg = bridge_ground(p[:, 0], p[:, 1])
        return s, p, np.full(m, float(np.median(zg[wet])) + clr)
    zg = np.where(wet, bridge_ground(p[:, 0], p[:, 1]), zg)
    u = s / max(ll, 1e-6); ramp = np.sin(np.clip(u, 0, 1) * math.pi)
    z = zg + np.maximum(0.7, clr * np.where(wet, np.maximum(ramp, 0.88), ramp))
    if m > 4: z = ndimage.gaussian_filter1d(z, 1.15, mode='nearest')
    return s, p, z

def create_one_road_deck(i):
    r = get_one_road(i)
    if not r[4]: return
    s, p, z = profile(r[0], True, r[1], r[5]); H.PROF[('r', i)] = [s, p, z]
    if r[1] <= 1 and r[0].length > 180 and len(z) and float(np.ptp(z)) < 0.05: H.LEVEL.add(('r', i))
    H.NODES[key(p[0])].append(('r', i, 0)); H.NODES[key(p[-1])].append(('r', i, -1))
def create_one_rail_deck(i):
    r = get_one_rail(i)
    if not r[2]: return
    s, p, z = profile(r[0], True, 2, 1); H.PROF[('t', i)] = [s, p, z]
    H.NODES[key(p[0])].append(('t', i, 0)); H.NODES[key(p[-1])].append(('t', i, -1))
def create_many_road_decks():
    for i in get_many_roads(lambda k: get_one_road(k)[4]): create_one_road_deck(i)
def create_many_rail_decks():
    for i in get_many_rails(lambda k: get_one_rail(k)[2]): create_one_rail_deck(i)
def add_one_ground_node(nodes, geom):
    for c in (geom.coords[0], geom.coords[-1]): nodes.add(key(c))
def get_all_ground_nodes():
    nodes = set()
    for i in get_many_roads(lambda k: not get_one_road(k)[4]): add_one_ground_node(nodes, get_one_road(i)[0])
    for i in get_many_rails(lambda k: not get_one_rail(k)[2]): add_one_ground_node(nodes, get_one_rail(i)[0])
    return nodes
def ramp_span(LN, da, db):
    both = abs(da) > 0.15 and abs(db) > 0.15
    cap = LN / 2 if both else LN
    return max(1e-6, min(cap, max(90.0, abs(da) / DECK_GRADE))), max(1e-6, min(cap, max(90.0, abs(db) / DECK_GRADE)))
def join_one_node(k, ends, ground_nodes):
    zs = [H.PROF[(t, i)][2][e] for t, i, e in ends]; zg = float(H.height(k[0] / 4, k[1] / 4))
    ztop = float(np.max(zs)); joined = len(ends) > 1
    return ztop if ztop > zg + DECK_HOLD else (zg + 0.35 if (k in ground_nodes or not joined) else ztop)
def join_all_nodes(ground_nodes):
    return {k: join_one_node(k, ends, ground_nodes) for k, ends in H.NODES.items()}
def settle_one_deck(tag, i, NH):
    s, p, z = get_one_prof(tag, i)
    a, b = NH[key(p[0])], NH[key(p[-1])]; LN = max(s[-1], 1e-6)
    da, db = a - z[0], b - z[-1]; Ra, Rb = ramp_span(LN, da, db)
    z = z + da * np.clip(1 - s / Ra, 0, 1) + db * np.clip(1 - (LN - s) / Rb, 0, 1)
    if len(z) > 5: z = ndimage.gaussian_filter1d(z, 1.4, mode='nearest'); z[0], z[-1] = a, b
    elif LN < 40: z = np.interp(s, [0, LN], [a, b])
    if (tag, i) not in H.LEVEL and min(a, b) > 20: z = np.interp(s, [0, LN], [a, b])
    H.PROF[(tag, i)][2] = z
def settle_all_decks(NH):
    for tag, i in get_all_prof(): settle_one_deck(tag, i, NH)
def create_all_decks():
    H.PROF = {}; H.NODES = collections.defaultdict(list); H.LEVEL = set(); H.DECK_LINK = set()
    create_many_road_decks(); create_many_rail_decks()
    settle_all_decks(join_all_nodes(get_all_ground_nodes()))

def road_nodes():
    nodes = collections.defaultdict(list)
    for i in get_all_roads():
        r = get_one_road(i)
        nodes[key(r[0].coords[0])].append((i, 0)); nodes[key(r[0].coords[-1])].append((i, -1))
    return nodes
def set_road_prof(k, z0, z1):
    g = get_one_road(k)[0]; ll = g.length; m = max(2, int(math.ceil(ll / 8)) + 1); s = np.linspace(0, ll, m)
    p = shapely.get_coordinates(shapely.line_interpolate_point(g, s))
    H.PROF[('r', k)] = [s, p, np.linspace(z0, z1, m)]
    if not get_one_road(k)[4]: H.DECK_LINK.add(k)
def prof_end_index():
    pts, meta = [], []
    for tag, j in get_many_prof(lambda item: item[0] == 'r'):
        for e in (0, -1):
            pts.append(shapely.Point(*road_end_xy(j, e))); meta.append((j, e))
    if not pts: return None
    return STRtree(pts), pts, meta
def near_ends(index, k, end, max_d=JOIN_M):
    if index is None: return []
    tree, pts, meta = index
    pt = shapely.Point(*road_end_xy(k, end)); out = []
    for i in tree.query(pt.buffer(max_d), predicate='intersects'):
        j, e = meta[int(i)]
        if j == k: continue
        if pts[int(i)].distance(pt) <= max_d: out.append((j, e))
    return out
def near_prof_ends(index, k, end, max_d=JOIN_M):
    return near_ends(index, k, end, max_d)
def get_many_neighbor_ends(nodes, k, end, index=None):
    keyed = list(nodes[key(get_one_road(k)[0].coords[0 if end == 0 else -1])])
    return keyed + near_prof_ends(index, k, end)
def neighbor_prof_z(nodes, k, end, index=None):
    best = None; seen = set()
    for j, e in get_many_neighbor_ends(nodes, k, end, index):
        if j == k or j in seen or ('r', j) not in H.PROF: continue
        seen.add(j); z = prof_end_z(j, e)
        if best is None or z > best: best = z
    return best
def neighbor_prof_name(nodes, k, end, index=None):
    named = ''
    for j, e in get_many_neighbor_ends(nodes, k, end, index):
        if j == k or ('r', j) not in H.PROF: continue
        nm = road_name(j)
        if nm: return nm
        if not named: named = nm
    return named

def get_many_deck_cars():
    return get_many_roads(lambda i: get_one_road(i)[1] <= 1 and ('r', i) in H.PROF and (get_one_road(i)[4] or i in H.DECK_LINK))
def snap_one_walk(i, cars, tree, spans):
    r = get_one_road(i)
    if r[1] < 6: return
    g = r[0]; ck = cars[int(tree.nearest(g))]
    if g.distance(get_one_road(ck)[0]) > 24: return
    if not r[4] and (not spans or min(g.distance(get_one_road(k)[0]) for k in spans) > 24): return
    if ('r', i) not in H.PROF:
        s, p, z = profile(g, False); H.PROF[('r', i)] = [s, p, z]
        if not r[4]: H.DECK_LINK.add(i)
    s, p, z = get_one_prof('r', i)
    H.PROF[('r', i)][2] = deck_z(get_one_road(ck)[0], 'r', ck, p)
def snap_walk_decks():
    cars = get_many_deck_cars()
    if not cars: return
    tree = STRtree([get_one_road(i)[0] for i in cars])
    spans = getattr(H, 'SPAN_ROADS', None) or []
    for i in get_all_roads(): snap_one_walk(i, cars, tree, spans)

def span_mat(name):
    return H.MAT['span'] if re.search(r'golden gate', name or '', re.I) else H.MAT['bridge']
def get_many_span_candidates():
    return get_many_roads(lambda k: get_one_road(k)[4] and get_one_road(k)[1] <= 1 and H.BR_STRUCT[k] in SPAN_KINDS and get_one_road(k)[0].length > 180)
def load_bridge_spans():
    keep = []
    for k in sorted(get_many_span_candidates(), key=lambda i: -get_one_road(i)[0].length):
        g = get_one_road(k)[0]
        if any(g.distance(get_one_road(j)[0]) < 30 for j in keep): continue
        keep.append(k)
    return keep

def lift_one_named_approach(span, i):
    r = get_one_road(i); name = road_name(span); line = get_one_road(span)[0]
    if i == span or r[1] > 1 or ('r', i) not in H.PROF: return
    if road_name(i) != name or r[0].distance(line) > 220: return
    s, p, z = get_one_prof('r', i); z = np.array(z, float); zg = H.height(p[:, 0], p[:, 1])
    target = float(np.median(get_one_prof('r', span)[2]))
    if float(np.median(z)) >= target - 3 or float(np.median(zg)) >= target - 4: return
    H.PROF[('r', i)][2] = np.where(zg < target - 4, np.maximum(z, target), z)
def lift_named_approaches():
    for k in getattr(H, 'SPAN_ROADS', []) or []:
        if get_one_road(k)[1] > 1 or ('r', k) not in H.PROF or not road_name(k): continue
        for i in get_all_roads(): lift_one_named_approach(k, i)
def lift_one_deck_link(k, nodes, index):
    r = get_one_road(k)
    if r[1] > 2 or ('r', k) in H.PROF or r[0].length > 280: return False
    za, zb = neighbor_prof_z(nodes, k, 0, index), neighbor_prof_z(nodes, k, -1, index)
    if za is None or zb is None: return False
    zg = max(float(H.height(*road_end_xy(k, 0))), float(H.height(*road_end_xy(k, -1))))
    if max(za, zb) < zg + DECK_HOLD: return False
    set_road_prof(k, za, zb); return True
def lift_deck_links(nodes):
    changed = True
    while changed:
        changed = False
        index = prof_end_index()
        for k in get_all_roads():
            if lift_one_deck_link(k, nodes, index): changed = True
def grow_one_deck_ramp(k, nodes, index):
    r = get_one_road(k)
    if r[1] > 1 or ('r', k) in H.PROF or r[0].length > 320: return False
    za, zb = neighbor_prof_z(nodes, k, 0, index), neighbor_prof_z(nodes, k, -1, index)
    if za is None and zb is None: return False
    zg0 = float(H.height(*road_end_xy(k, 0))) + 0.35; zg1 = float(H.height(*road_end_xy(k, -1))) + 0.35
    if za is not None and zb is not None:
        if max(za, zb) < max(zg0, zg1) + 2: return False
        set_road_prof(k, za, zb); return True
    near_end = 0 if za is not None else -1
    z_near = za if za is not None else zb
    z_far_g = zg1 if za is not None else zg0
    if z_near < float(H.height(*road_end_xy(k, near_end))) + DECK_HOLD and z_near < z_far_g + 2: return False
    nm, nb = road_name(k), neighbor_prof_name(nodes, k, near_end, index)
    if not (r[0].length <= 140 or (nm and nm == nb)): return False
    drop = r[0].length * DECK_GRADE
    z_far = max(z_far_g, z_near - drop) if z_near > z_far_g else min(z_far_g, z_near + drop)
    if za is not None: set_road_prof(k, za, z_far)
    else: set_road_prof(k, z_far, zb)
    return True
def grow_deck_ramps(nodes):
    for _ in range(80):
        changed = False
        index = prof_end_index()
        for k in get_all_roads():
            if grow_one_deck_ramp(k, nodes, index): changed = True
        if not changed: break
def align_one_parallel_deck(i, cars, tree):
    g = get_one_road(i)[0]; name = road_name(i); s, p, z = get_one_prof('r', i); z = np.array(z, float)
    best = None; best_med = float(np.median(z))
    for idx in tree.query(g.buffer(18), predicate='intersects'):
        j = cars[int(idx)]
        if j == i or g.distance(get_one_road(j)[0]) > 16: continue
        other = road_name(j)
        if name and other and other != name: continue
        med = float(np.median(get_one_prof('r', j)[2]))
        if med > best_med + 2.5: best, best_med = j, med
    if best is None: return
    H.PROF[('r', i)][2] = np.maximum(z, deck_z(get_one_road(best)[0], 'r', best, p) - 0.4)
def align_parallel_decks():
    cars = get_many_roads(lambda i: get_one_road(i)[1] <= 1 and ('r', i) in H.PROF and get_one_road(i)[0].length > 60)
    if len(cars) < 2: return
    tree = STRtree([get_one_road(i)[0] for i in cars])
    for i in cars: align_one_parallel_deck(i, cars, tree)
def ramp_prof_end(j, e, top):
    s, p, z = get_one_prof('r', j); z = np.array(z, float); LN = max(float(s[-1]), 1e-6)
    cur = float(z[0] if e == 0 else z[-1]); d = top - cur
    if abs(d) < 0.35: return
    R = min(LN, max(90.0, abs(d) / DECK_GRADE))
    z = z + d * (np.clip(1 - s / R, 0, 1) if e == 0 else np.clip(1 - (LN - s) / R, 0, 1))
    H.PROF[('r', j)][2] = z
def stitch_one_node(ends):
    zs = [prof_end_z(j, e) for j, e in ends if ('r', j) in H.PROF]
    if len(zs) < 2 or max(zs) - min(zs) < 0.6: return
    top = max(zs)
    for j, e in ends:
        if ('r', j) in H.PROF: ramp_prof_end(j, e, top)
def stitch_near_ends():
    index = prof_end_index()
    if index is None: return
    tree, pts, meta = index
    for n, (j, e) in enumerate(meta):
        top = prof_end_z(j, e)
        for i in tree.query(pts[n].buffer(JOIN_M), predicate='intersects'):
            jj, ee = meta[int(i)]
            if jj == j or pts[int(i)].distance(pts[n]) > JOIN_M: continue
            top = max(top, prof_end_z(jj, ee))
        ramp_prof_end(j, e, top)
def stitch_prof_nodes(nodes):
    for ends in nodes.values(): stitch_one_node(ends)
    stitch_near_ends()
def ramp_one_landing(k, end, nodes, index):
    x, n = road_end_xy(k, end); z_end = prof_end_z(k, end); zg = float(H.height(x, n)) + 0.35
    if z_end < zg + 1.4 or bool(H.wet_at(x, n)): return
    if get_one_road(k)[4] and get_one_road(k)[0].length > 180: return
    if any(j != k and ('r', j) in H.PROF for j, e in nodes[key(get_one_road(k)[0].coords[0 if end == 0 else -1])]): return
    if near_prof_ends(index, k, end): return
    ramp_prof_end(k, end, zg)
def ramp_open_landings(nodes):
    index = prof_end_index()
    for k in get_many_roads(lambda i: get_one_road(i)[1] <= 1 and ('r', i) in H.PROF):
        for end in (0, -1): ramp_one_landing(k, end, nodes, index)
def road_end_index():
    pts, meta = [], []
    for j in get_many_roads(lambda i: get_one_road(i)[1] <= 2):
        for e in (0, -1):
            pts.append(shapely.Point(*road_end_xy(j, e))); meta.append((j, e))
    if not pts: return None
    return STRtree(pts), pts, meta
def near_road_ends(index, k, end, max_d=JOIN_M):
    return near_ends(index, k, end, max_d)
def extend_one_steep_ramp(k, roads):
    r = get_one_road(k)
    if r[1] > 1 or ('r', k) not in H.PROF or r[0].length > 180: return False
    if H.BR_STRUCT[k] in SPAN_KINDS and r[0].length > 80: return False
    s, p, z = get_one_prof('r', k); z = np.array(z, float)
    if len(z) < 2: return False
    grade = float(np.max(np.abs(np.diff(z) / np.maximum(np.diff(s), 1e-6))))
    if grade <= DECK_GRADE + 0.015: return False
    z0, z1 = float(z[0]), float(z[-1])
    if abs(z0 - z1) < 1.2: return False
    low_end = 0 if z0 < z1 else -1
    high_z, low_z = (z1, z0) if low_end == 0 else (z0, z1)
    target = high_z - r[0].length * DECK_GRADE if high_z > low_z else high_z + r[0].length * DECK_GRADE
    if abs(target - low_z) < 0.4: return False
    if low_end == 0: set_road_prof(k, target, high_z)
    else: set_road_prof(k, high_z, target)
    for j, e in near_road_ends(roads, k, low_end):
        if get_one_road(j)[1] > 1: continue
        far = -1 if e == 0 else 0
        zg_far = float(H.height(*road_end_xy(j, far))) + 0.35
        drop = get_one_road(j)[0].length * DECK_GRADE
        z_far = max(zg_far, target - drop) if target > zg_far else min(zg_far, target + drop)
        if e == 0: set_road_prof(j, target, z_far)
        else: set_road_prof(j, z_far, target)
    return True
def extend_steep_ramps(nodes):
    roads = road_end_index()
    for _ in range(48):
        changed = False
        for k in get_all_roads():
            if extend_one_steep_ramp(k, roads): changed = True
        if not changed: break
def align_bridge_decks():
    nodes = road_nodes()
    lift_named_approaches(); lift_deck_links(nodes); grow_deck_ramps(nodes)
    align_parallel_decks(); stitch_prof_nodes(nodes); grow_deck_ramps(nodes)
    extend_steep_ramps(nodes); ramp_open_landings(nodes); stitch_prof_nodes(nodes)

def level_one_suspension_road(i, line, lo, hi, target, name):
    r = get_one_road(i)
    if not r[4] or r[1] > 1 or ('r', i) not in H.PROF: return
    if road_name(i) != name or r[0].distance(line) > 60: return
    s, p, z = get_one_prof('r', i); zn = np.array(z, float)
    stations = np.array([line.project(shapely.Point(float(q[0]), float(q[1]))) for q in p])
    inside = (stations >= lo - 6) & (stations <= hi + 6); zn[inside] = target
    for n, cs in enumerate(stations):
        if inside[n]: continue
        if cs < lo and lo - cs < 90:
            t = (lo - cs) / 90; zn[n] = target * (1 - t) + float(z[n]) * t
        elif cs > hi and cs - hi < 90:
            t = (cs - hi) / 90; zn[n] = target * (1 - t) + float(z[n]) * t
    H.PROF[('r', i)][2] = zn
