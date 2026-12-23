"""Bake a city into quantized binary tiles for the renderer, from worldwide data: OpenStreetMap, Overture Maps and
open elevation tiles. Adapted from the bake in github.com/seanhorgan/living-kerry and living-dublin (MIT).
The place comes from cities/<CITY>/city.json; what only a local knows comes from the optional bake.json and
areas.geojson beside it (see docs/NEW_CITY.md).

  web/public/city/
    meta.json                     frame constants, tile list, labels, areas
    height.bin                    int16 (1/16 m) terrain grid
    g/{x}_{y}.bin                 ground, 1 km
    f/{x}_{y}.bin                 ground, 4 km far LOD
    b/{x}_{y}.bin  m/  l/         buildings: full, mid, far (4 km)
    t/{x}_{y}.bin                 trees + street lights
"""
import sys, os, json, struct, pickle, gzip, math, time, collections, traceback, re
import numpy as np, shapely, mapbox_earcut as earcut
from shapely.geometry import box, Polygon
from shapely import STRtree
from scipy import ndimage
from rasterio.features import rasterize
from rasterio.transform import Affine
from multiprocessing import Pool
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from geo import *

GEO, OUT = sys.argv[1], sys.argv[2]
# what only someone local knows, all optional: {"fresh": [names of dammed or fresh water], "dense": [area names], "landmarks": [[regex, style, tint]]}
BAKE = json.load(open(os.path.join(CITY_DIR, 'bake.json'), encoding='utf8')) if os.path.exists(os.path.join(CITY_DIR, 'bake.json')) else {}
ONLY = sys.argv[3] if len(sys.argv) > 3 else ''
# ONLY=i/n bakes one slice of the tile grid and writes keep lists for far buildings.
# ONLY=finish writes far tiles, height, meta and places from those slices.
CHUNK = None
if ONLY == 'finish': CHUNK = 'finish'
elif ONLY and '/' in ONLY:
    a, b = ONLY.split('/', 1); CHUNK = (int(a), int(b))
    if not (0 <= CHUNK[0] < CHUNK[1]): raise SystemExit('chunk must be i/n with 0 <= i < n')
Q = 16.0
for d in 'gfbmlt': os.makedirs(f'{OUT}/{d}', exist_ok=True)
MAT = {k: i for i, k in enumerate(['land', 'park', 'wood', 'grass', 'pitch', 'cemetery', 'golf', 'beach', 'wetland', 'rock', 'residential', 'commercial', 'industrial', 'campus', 'railyard', 'construction', 'parking', 'plaza', 'aerodrome', 'apron', 'pier', 'seawall', 'track', 'playground', 'scrub', 'reserve', 'pool', 'sidewalk', 'footpath', 'service', 'street', 'avenue', 'highway', 'runway', 'taxiway', 'rail', 'breakwater', 'water', 'deckside', 'busway', 'concourse', 'bridge', 'span'])}
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:6.1f}]', *a, flush=True)

# ------------------------------------------------------------------ inputs
L = pickle.load(open(GEO + '/osm/layers.pkl', 'rb'))
import duckdb
con = duckdb.connect()
ov = con.execute(f"select subtype, class, name, is_salt, wkb from '{GEO}/overture/water.parquet' where subtype not in ('physical','human_made')").fetchall()
ocean = [to_local(shapely.from_wkb(bytes(r[4]))) for r in ov if r[0] == 'ocean']
ocean = [g if g.is_valid else g.buffer(0) for g in ocean]
inland = [(g, n) for g, w, n, s, td in L['water'] if g.area > 200 and w not in ('wastewater',)]
big_ocean = shapely.union_all(ocean) if ocean else Polygon()
shapely.prepare(big_ocean)
piers = [g for g, k, fl in L['pier'] if fl != 'yes' and g.area > 20]
log('water', len(ocean), len(inland), 'piers', len(piers))

# height grid: smooth DTM from Terrarium, water filled from nearest shore
dtm = np.load(GEO + '/ras/dtm10f.npy'); H10, W10 = dtm.shape; N_END = (TY1 + 1) * TILE
T10 = Affine(10, 0, GX0, 0, -10, N_END)
wet_geoms = [g for g in ocean + [g for g, _ in inland] if not g.is_empty]
wet = rasterize([(g, 1) for g in wet_geoms], out_shape=dtm.shape, transform=T10, dtype='u1', all_touched=True).astype(bool) if wet_geoms else np.zeros(dtm.shape, bool)
pier_r = rasterize([(g, 1) for g in piers], out_shape=dtm.shape, transform=T10, dtype='u1').astype(bool) if piers else np.zeros_like(wet)
wet &= ~pier_r
dtm[pier_r & (dtm < 2.2)] = 2.6
if wet.any() and (~wet).any():
    idx = ndimage.distance_transform_edt(wet, return_distances=False, return_indices=True)
    land10 = dtm[idx[0], idx[1]]
else:
    land10 = dtm.copy()
land10 = ndimage.gaussian_filter(land10, 0.9)
land10 = np.maximum(land10, 1.15)
gx = GX0 + np.arange(GW) * CELL; gn = GN0 + np.arange(GH) * CELL
HG = ndimage.map_coordinates(land10, np.meshgrid((N_END - gn) / 10 - .5, (gx - GX0) / 10 - .5, indexing='ij'), order=1, mode='nearest').astype('f4')
HG = np.round(HG * Q) / Q
LOWG = ndimage.minimum_filter(ndimage.gaussian_filter(HG, 1), 13); LOWG = ndimage.gaussian_filter(LOWG, 4)
log('height grid', HG.shape, float(HG.min()), float(HG.max()))
def bil(G, x, n):
    fx = np.clip((np.asarray(x) - GX0) / CELL, 0, GW - 1.001); fn = np.clip((np.asarray(n) - GN0) / CELL, 0, GH - 1.001)
    i, j = fx.astype(int), fn.astype(int); a, b = fx - i, fn - j
    return (G[j, i] * (1 - a) + G[j, i + 1] * a) * (1 - b) + (G[j + 1, i] * (1 - a) + G[j + 1, i + 1] * a) * b
def height(x, n): return bil(HG, x, n)

# water levels: lakes, ponds and anything the city lists as fresh stay level; water open to the sea follows the tide
def water_level(g):
    b = shapely.get_coordinates(g.exterior if g.geom_type == 'Polygon' else g.geoms[0].exterior); h = height(b[:, 0], b[:, 1]) if len(b) else np.array([2.])
    p10, p60 = np.percentile(h, [8, 60]); return float(p10), float(p60)
FRESH = ('Lake', 'Pond', 'Reservoir', 'Lough', 'Loch', 'Lac ', 'Lago') + tuple(BAKE.get('fresh', []))
def fresh(n): return any(k in (n or '') for k in FRESH)
W_ITEMS = []
for g, n in inland:
    for p in shapely.get_parts(g):
        lo, hi = water_level(p); tidal = False
        if not big_ocean.is_empty and lo < 2.2 and p.area > 3000 and p.distance(big_ocean) < 15:
            tidal = p.buffer(10).intersection(big_ocean).area > 20
        lvl = None if (hi - lo > 5 and p.area > 60000) else max(0.6, lo - 0.5)
        W_ITEMS.append((p, lvl, tidal and not fresh(n), n))
names = [w[3] for w in W_ITEMS if w[2]]; log('tidal inland polys', len(names), [x for x in names if x][:20])
wt_geo = [w[0] for w in W_ITEMS]
ocean_parts = [p for g in ocean for p in shapely.get_parts(g)]
wt_tree, oc_tree, pier_tree = STRtree(wt_geo), STRtree(ocean_parts), STRtree(piers)
area_order = ['residential', 'commercial', 'industrial', 'campus', 'aerodrome', 'railyard', 'cemetery', 'reserve', 'park', 'golf', 'wetland', 'wood', 'scrub', 'grass', 'beach', 'rock', 'construction', 'parking', 'apron', 'plaza', 'track', 'pitch', 'playground', 'pool']
AREAS = sorted([(p, c) for g, c, n, s in L['area'] for p in shapely.get_parts(g) if p.geom_type == 'Polygon' and p.area > 20], key=lambda a: (area_order.index(a[1]), -a[0].area))
ar_tree = STRtree([a[0] for a in AREAS])
log('areas', len(AREAS))

# ------------------------------------------------------------------ roads
WIDTH = {0: 3.7, 1: 3.6, 2: 3.5, 3: 3.4, 4: 3.2, 5: 3.0, 6: 2.8, 7: 3.0, 8: 2.0, 9: 2.4}
DEFL = {0: 2, 1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 1, 7: 2, 8: 1, 9: 1}
def lanes(s, d):
    try: return max(1, min(6, int(float(s.split(';')[0]))))
    except Exception: return d
ROADS = []
BR_STRUCT = []
for row in L['road']:
    g, c, link, br, tn, ly, name, ln, ow, svc, ref, sw, hw, ms, lit = row[:15]
    bstruct = row[15] if len(row) > 15 else ''
    if tn: continue
    one = ow in ('yes', '1', '-1')
    d = 1 if link else (DEFL[c] if (not one or c in (0,)) else max(1, DEFL[c] - (1 if c > 3 else 0)))
    n = lanes(ln, d); w = n * WIDTH[c]
    if c == 5: w = max(w, 4.8 if one else 6.4); w += 1.4 if not one else 1.8
    if c in (2, 3, 4) and not link: w += 1.4
    if c == 0 or c == 1: w += 2.0
    if c == 6: w = 3.0 if svc in ('driveway', 'parking_aisle', 'alley', 'drive-through') else 4.2
    if c == 8: w = 2.4 if hw in ('cycleway',) else 1.8
    if c == 7: w = 5.0
    mat = {0: 'highway', 1: 'highway', 2: 'avenue', 3: 'avenue', 4: 'street', 5: 'street', 6: 'service', 7: 'plaza', 8: 'footpath', 9: 'footpath'}[c]
    if hw == 'busway': mat = 'busway'
    try: lyr = int(float(ly))
    except Exception: lyr = 0
    if hw == 'footway' and g.length < 4: continue
    ROADS.append((g, c, MAT[mat], w, br, lyr, one, n, name, link, lit))
    BR_STRUCT.append(bstruct if br else '')
_spans = [(g, st, nm) for g, st, nm in L.get('bridge_span', []) if st and g is not None and not g.is_empty]
if _spans:
    _stree = STRtree([g for g, _, _ in _spans])
    for i, r in enumerate(ROADS):
        if not r[4] or BR_STRUCT[i]: continue
        best = None
        for j in _stree.query(r[0].buffer(36), predicate='intersects'):
            d = r[0].distance(_spans[j][0])
            if d <= 36 and (best is None or d < best[0]): best = (d, _spans[j][1])
        if best: BR_STRUCT[i] = best[1]
rd_tree = STRtree([r[0] for r in ROADS])
RAILS = [(g, k, br, tn, n, s) for g, k, br, tn, ly, n, s, u in L['rail'] if not tn]
rl_tree = STRtree([r[0] for r in RAILS])
RUN = [(g, k, (float(w) if w.replace('.', '').isdigit() else (45 if k == 'runway' else 22))) for g, k, r, w in L['runway']]
rn_tree = STRtree([r[0] for r in RUN])
log('roads', len(ROADS), 'rails', len(RAILS), 'runways', len(RUN))

# bridge deck profiles: clearance above filled terrain/water. Long water spans keep ship clearance
# even when OSM layer is 1 (Golden Gate). Ocean tiles that carry a deck are kept so the span can cross the strait.
WET = shapely.union_all([g for g in ocean_parts + wt_geo if not g.is_empty]) if (ocean_parts or wt_geo) else Polygon()
if not WET.is_empty: shapely.prepare(WET)
def wet_at(x, n):
    if WET.is_empty: return np.zeros(np.shape(x), bool)
    return shapely.contains_xy(WET, x, n)
def bridge_ground(x, n):
    # Water, or a LiDAR hit on the deck just off the shore, sits at the tide line.
    wet = wet_at(x, n)
    if np.isscalar(x) or np.ndim(x) == 0:
        h = float(height(x, n))
        if bool(wet): return 1.15
        if h > 24 and not WET.is_empty and shapely.Point(float(x), float(n)).distance(WET) < 36: return 1.15
        return h
    x = np.asarray(x, float); n = np.asarray(n, float); wet = np.asarray(wet, bool)
    out = np.array(height(x, n), float)
    if WET.is_empty: return out
    near = (~wet) & (out > 24) & (shapely.distance(shapely.points(x, n), WET) < 36)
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
    p = shapely.get_coordinates(shapely.line_interpolate_point(g, s)); zg = height(p[:, 0], p[:, 1])
    if not br: return s, p, zg
    wet = wet_at(p[:, 0], p[:, 1]); clr = deck_clearance(ll, lyr, float(wet.mean()) if len(wet) else 0.0, cl)
    if cl <= 1 and ll > 180 and len(wet) and float(wet.mean()) > 0.12:
        zg = bridge_ground(p[:, 0], p[:, 1])
        return s, p, np.full(m, float(np.median(zg[wet])) + clr)
    zg = np.where(wet, bridge_ground(p[:, 0], p[:, 1]), zg)
    u = s / max(ll, 1e-6); ramp = np.sin(np.clip(u, 0, 1) * math.pi)
    z = zg + np.maximum(0.7, clr * np.where(wet, np.maximum(ramp, 0.88), ramp))
    if m > 4: z = ndimage.gaussian_filter1d(z, 1.15, mode='nearest')
    return s, p, z
def key(c): return (round(c[0] * 4), round(c[1] * 4))
PROF = {}; NODES = collections.defaultdict(list); LEVEL = set()
for i, r in enumerate(ROADS):
    if r[4]:
        s, p, z = profile(r[0], True, r[1], r[5]); PROF[('r', i)] = [s, p, z]
        if r[1] <= 1 and r[0].length > 180 and len(z) and float(np.ptp(z)) < 0.05: LEVEL.add(('r', i))
        NODES[key(p[0])].append(('r', i, 0)); NODES[key(p[-1])].append(('r', i, -1))
for i, r in enumerate(RAILS):
    if r[2]:
        s, p, z = profile(r[0], True, 2, 1); PROF[('t', i)] = [s, p, z]
        NODES[key(p[0])].append(('t', i, 0)); NODES[key(p[-1])].append(('t', i, -1))
ground_nodes = set()
for r in ROADS:
    if not r[4]:
        for c in (r[0].coords[0], r[0].coords[-1]): ground_nodes.add(key(c))
for r in RAILS:
    if not r[2]:
        for c in (r[0].coords[0], r[0].coords[-1]): ground_nodes.add(key(c))
NH = {}
for k, ends in NODES.items():
    zs = [PROF[(t, i)][2][e] for t, i, e in ends]; zg = float(height(k[0] / 4, k[1] / 4))
    joined = len(ends) > 1
    NH[k] = zg + 0.35 if (k in ground_nodes or not joined) else float(np.max(zs))
for (t, i), (s, p, z) in PROF.items():
    a, b = NH[key(p[0])], NH[key(p[-1])]; LN = max(s[-1], 1e-6)
    da, db = a - z[0], b - z[-1]; R = min(LN / 2, 90)
    z = z + da * np.clip(1 - s / R, 0, 1) + db * np.clip(1 - (LN - s) / R, 0, 1)
    if len(z) > 5: z = ndimage.gaussian_filter1d(z, 1.4, mode='nearest'); z[0], z[-1] = a, b
    elif LN < 40: z = np.interp(s, [0, LN], [a, b])
    if (t, i) not in LEVEL and LN > 180 and min(a, b) > 20:
        z = np.interp(s, [0, LN], [a, b])
    PROF[(t, i)][2] = z
def deck_z(g, tag, k, c):
    s, _, z = PROF[(tag, k)]
    return np.interp([shapely.line_locate_point(g, shapely.points(q)) for q in c], s, z)
def snap_walk_decks():
    cars = [i for i, r in enumerate(ROADS) if r[4] and r[1] <= 1 and ('r', i) in PROF]
    if not cars: return
    tree = STRtree([ROADS[i][0] for i in cars])
    for i, r in enumerate(ROADS):
        if not r[4] or r[1] < 6 or ('r', i) not in PROF: continue
        g = r[0]; j = int(tree.nearest(g)); ck = cars[j]
        if g.distance(ROADS[ck][0]) > 24: continue
        s, p, z = PROF[('r', i)]
        PROF[('r', i)][2] = deck_z(ROADS[ck][0], 'r', ck, p)
snap_walk_decks()
def bridges_in(bx):
    for tag, tree in (('r', rd_tree), ('t', rl_tree)):
        for k in tree.query(bx, predicate='intersects'):
            if (tag, k) in PROF: return True
    return False
log('bridges', sum(1 for k in PROF if k[0] == 'r'), sum(1 for k in PROF if k[0] == 't'))

# ------------------------------------------------------------------ mesh helpers
class Mesh:
    def __init__(s): s.v = []; s.a = []; s.i = []; s.n = 0
    def add(s, xyz, attr, idx):
        s.v.append(xyz); s.a.append(attr); s.i.append(np.asarray(idx, 'i8').reshape(-1) + s.n); s.n += len(xyz)
    def arrays(s, ox, on):
        if not s.n: return None
        v = np.concatenate(s.v); a = np.concatenate(s.a); i = np.concatenate(s.i).astype('u4')
        p = np.empty((len(v), 4), 'i2'); p[:, 0] = np.clip(np.round((v[:, 0] - ox) * Q), -32767, 32767); p[:, 1] = np.clip(np.round(v[:, 2] * Q), -32767, 32767)
        p[:, 2] = np.clip(np.round(-(v[:, 1] - on) * Q), -32767, 32767); p[:, 3] = np.clip(v[:, 3], -32767, 32767)
        return p, a.astype('u1'), i
def write(path, head, secs):
    body = b''; tab = {}
    for k, a in secs.items():
        if a is None: continue
        b = np.ascontiguousarray(a).tobytes(); tab[k] = [len(body), a.size, a.dtype.str[1:], int(a.shape[-1]) if a.ndim > 1 else 1]; body += b + b'\0' * (-len(b) % 4)
    h = json.dumps({**head, 's': tab}, separators=(',', ':'), ensure_ascii=True).encode(); h += b' ' * (-len(h) % 4)
    d = struct.pack('<4sI', b'LBT1', len(h)) + h + body
    with open(path + '.gz', 'wb') as f: f.write(gzip.compress(d, 6))
def secs(prefix, mesh, ox, on):
    r = mesh.arrays(ox, on)
    if r is None: return {}
    p, a, i = r
    if len(p) < 65536: i = i.astype('u2')
    return {prefix + 'p': p, prefix + 'a': a, prefix + 'i': i}
def tri_poly(p):
    ext = np.asarray(p.exterior.coords)[:-1, :2]; rings = [ext] + [np.asarray(r.coords)[:-1, :2] for r in p.interiors]
    v = np.concatenate(rings); e = np.cumsum([len(r) for r in rings]).astype('u4')
    return v, earcut.triangulate_float64(v, e).reshape(-1, 3)
def polys(g):
    if g is None or g.is_empty: return
    for p in shapely.get_parts(g):
        if p.geom_type == 'Polygon' and p.area > 0.05: yield p
        elif p.geom_type == 'GeometryCollection': yield from polys(p)
def grid_cells(x0, n0, size, k):
    s = size / k; i, j = np.meshgrid(np.arange(k), np.arange(k)); i, j = i.ravel(), j.ravel()
    return shapely.box(x0 + i * s, n0 + j * s, x0 + (i + 1) * s, n0 + (j + 1) * s)
def drape(mesh, g, cells, ctree, mat, hf, rnd=0):
    for p in polys(g):
        hit = ctree.query(p, predicate='intersects')
        if not len(hit): continue
        shapely.prepare(p)
        full = shapely.contains_properly(p, cells[hit])
        for c in hit[full]:
            v = shapely.get_coordinates(cells[c])[:4]; z = hf(v[:, 0], v[:, 1])
            mesh.add(np.column_stack([v, z, np.zeros(4)]), np.tile([mat, 128, 0, rnd], (4, 1)), [0, 1, 2, 0, 2, 3])
        for q in shapely.intersection(p, cells[hit[~full]]):
            for r in polys(q):
                try: v, t = tri_poly(r)
                except Exception: continue
                if not len(t): continue
                A = v[t]; cr = (A[:, 1, 0] - A[:, 0, 0]) * (A[:, 2, 1] - A[:, 0, 1]) - (A[:, 1, 1] - A[:, 0, 1]) * (A[:, 2, 0] - A[:, 0, 0])
                t = np.where((cr < 0)[:, None], t[:, ::-1], t)
                mesh.add(np.column_stack([v, hf(v[:, 0], v[:, 1]), np.zeros(len(v))]), np.tile([mat, 128, 0, rnd], (len(v), 1)), t)
def densify(c, step):
    d = np.hypot(*np.diff(c, axis=0).T); n = np.maximum(1, np.ceil(d / step).astype(int)); out = [c[0]]
    for k in range(len(d)):
        for j in range(1, n[k] + 1): out.append(c[k] + (c[k + 1] - c[k]) * (j / n[k]))
    return np.asarray(out)
def ribbon(mesh, c, w, mat, z, info=0, cap=True, along0=0.0, skirt=0.0, skmat=None):
    if len(c) < 2: return
    d = np.diff(c, axis=0); ln = np.hypot(d[:, 0], d[:, 1]); ok = ln > 0.02
    if not ok.all():
        keep = np.concatenate([[True], ok]); c, z = c[keep], z[keep]
        if len(c) < 2: return
        d = np.diff(c, axis=0); ln = np.hypot(d[:, 0], d[:, 1])
    u = d / ln[:, None]; nrm = np.column_stack([-u[:, 1], u[:, 0]]); a = np.vstack([nrm[:1], nrm]); b = np.vstack([nrm, nrm[-1:]])
    m = a + b; ml = np.hypot(m[:, 0], m[:, 1]); m = np.where(ml[:, None] < 0.3, b, m / np.maximum(ml, 1e-6)[:, None])
    k = np.clip(1 / np.maximum((m * b).sum(1), 0.5), 1, 1.8)[:, None]; hw = w / 2
    l, r = c + m * hw * k, c - m * hw * k; s = along0 + np.concatenate([[0], np.cumsum(ln)]); sv = np.mod(s, 8000) * 4
    if s[-1] - s[0] < 8000 and sv[-1] < sv[0]: sv = s * 4 - (s[0] // 8000) * 32000
    N = len(c); w8 = min(255, int(round(w * 4)))
    v = np.empty((2 * N, 4)); v[0::2, :2] = l; v[1::2, :2] = r; v[0::2, 2] = v[1::2, 2] = z; v[0::2, 3] = v[1::2, 3] = sv
    at = np.empty((2 * N, 4)); at[:] = [mat, 0, w8, info]; at[0::2, 1] = 0; at[1::2, 1] = 255
    i = np.arange(N - 1) * 2; idx = np.column_stack([i + 1, i + 3, i, i, i + 3, i + 2])
    mesh.add(v, at, idx)
    if cap:
        for e, sg in ((0, -1), (N - 1, 1)):
            dirv = u[0 if e == 0 else -1] * sg; nv = np.array([-dirv[1], dirv[0]]); th = np.linspace(0, math.pi, 5)
            pts = c[e] + hw * (np.outer(np.cos(th), nv) * -1 + np.outer(np.sin(th), dirv)); V = np.column_stack([pts, np.full(5, z[e]), np.full(5, sv[e])])
            ac = np.tile([mat, 128, w8, info], (5, 1)); ac[:, 1] = np.clip(127.5 - 127.5 * np.cos(th) * 1, 0, 255)
            mesh.add(V, ac, [0, 1, 2, 0, 2, 3, 0, 3, 4])
    if skirt:
        for side, sg in ((l, 1), (r, -1)):
            V = np.empty((2 * N, 4)); V[0::2, :2] = V[1::2, :2] = side; V[0::2, 2] = z + (0.75 if skmat is not None else 0); V[1::2, 2] = z - skirt; V[:, 3] = 0
            A = np.tile([skmat if skmat is not None else MAT['deckside'], 128, 0, 0], (2 * N, 1)); j = np.arange(N - 1) * 2
            I = np.column_stack([j, j + 1, j + 2, j + 1, j + 3, j + 2]) if sg > 0 else np.column_stack([j, j + 2, j + 1, j + 1, j + 2, j + 3]); mesh.add(V, A, I)
        V = np.empty((2 * N, 4)); V[0::2, :2] = l; V[1::2, :2] = r; V[0::2, 2] = V[1::2, 2] = z - skirt; V[:, 3] = 0
        mesh.add(V, np.tile([MAT['deckside'], 128, 0, 0], (2 * N, 1)), np.column_stack([i, i + 3, i + 1, i, i + 2, i + 3]))
def clip_lines(g, bx):
    r = shapely.intersection(g, bx)
    for p in shapely.get_parts(r):
        if p.geom_type == 'LineString' and p.length > 0.1: yield p
        elif p.geom_type in ('MultiLineString', 'GeometryCollection'): yield from clip_lines(p, bx)
def land_water(bx, simp=0):
    oc = shapely.union_all([shapely.intersection(ocean_parts[k], bx) for k in oc_tree.query(bx, predicate='intersects')] or [Polygon()])
    wt, tid = [], []
    for k in wt_tree.query(bx, predicate='intersects'):
        q = shapely.intersection(wt_geo[k], bx)
        if q.is_empty: continue
        (tid if W_ITEMS[k][2] else wt).append((q, k))
    oc = shapely.union_all([oc] + [q for q, _ in tid]); inl = shapely.union_all([q for q, _ in wt] or [Polygon()])
    pr = shapely.union_all([shapely.intersection(piers[k], bx) for k in pier_tree.query(bx, predicate='intersects')] or [Polygon()])
    if simp: oc, inl = oc.simplify(simp), inl.simplify(simp); oc = oc if oc.is_valid else oc.buffer(0); inl = inl if inl.is_valid else inl.buffer(0)
    land = bx.difference(oc).difference(inl)
    return land, oc, inl, wt, pr
def skirt_edges(mesh, g, bx, hf, depth, mat):
    x0, n0, x1, n1 = bx.bounds
    for p in polys(g):
        for r in [p.exterior] + list(p.interiors):
            c = np.asarray(shapely.geometry.polygon.orient(Polygon(r)).exterior.coords)[:, :2]
            if r is not p.exterior: c = c[::-1]
            m = (c[1:] + c[:-1]) / 2; e = 0.02
            on = (abs(m[:, 0] - x0) < e) | (abs(m[:, 0] - x1) < e) | (abs(m[:, 1] - n0) < e) | (abs(m[:, 1] - n1) < e)
            k = np.where(~on)[0]
            if not len(k): continue
            a, b = c[k], c[k + 1]; za, zb = hf(a[:, 0], a[:, 1]), hf(b[:, 0], b[:, 1]); n = len(k); V = np.empty((4 * n, 4)); V[:, 3] = 0
            V[0::4] = np.column_stack([a, za, 0 * za]); V[1::4] = np.column_stack([b, zb, 0 * zb]); V[2::4] = np.column_stack([a, za - depth, 0 * za]); V[3::4] = np.column_stack([b, zb - depth, 0 * zb])
            o = np.arange(n) * 4; mesh.add(V, np.tile([mat, 128, 0, 0], (4 * n, 1)), np.column_stack([o, o + 2, o + 1, o + 1, o + 2, o + 3]))

SPAN_KINDS = {'suspension', 'cable-stayed', 'self-anchored_suspension', 'simple-suspension'}
def span_mat(name):
    return MAT['span'] if re.search(r'golden gate', name or '', re.I) else MAT['bridge']
def beam(mesh, pts, rad, mat):
    pts = np.asarray(pts, float)
    if len(pts) < 2: return
    V, I, n = [], [], 0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]; d = b - a; ln = float(np.linalg.norm(d))
        if ln < 0.04: continue
        t = d / ln; up = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.92 else np.array([1.0, 0.0, 0.0])
        s = np.cross(t, up); s /= np.linalg.norm(s) + 1e-9; u = np.cross(s, t); u /= np.linalg.norm(u) + 1e-9
        corners = (a + s * rad + u * rad, a - s * rad + u * rad, a - s * rad - u * rad, a + s * rad - u * rad, b + s * rad + u * rad, b - s * rad + u * rad, b - s * rad - u * rad, b + s * rad - u * rad)
        V.extend([[p[0], p[1], p[2], 0] for p in corners])
        for f in range(4):
            i0, i1 = n + f, n + (f + 1) % 4; I += [i0, i1, i0 + 4, i1, i1 + 4, i0 + 4]
        n += 8
    if V: mesh.add(np.array(V), np.tile([mat, 128, 0, 0], (len(V), 1)), I)
def extrude_mesh(mesh, g, z0, z1, mat):
    for p in polys(g):
        if p.is_empty or p.area < 0.4: continue
        v, idx = extrude(keep_shape(p, 0.35), z0, z1, 1.0)
        mesh.add(np.column_stack([v, np.zeros(len(v))]), np.tile([mat, 128, 0, 0], (len(v), 1)), idx)
def parabola(a, b, za, zb, zmid, n=28):
    out = []
    for i in range(n + 1):
        t = i / n; sag = (za + zb) * 0.5 - zmid
        out.append([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, (1 - t) * za + t * zb - 4 * sag * t * (1 - t)])
    return np.array(out)
def cable_zmid(za, zb, zd, main):
    # Main spans hang to the deck. Backstays stay on the chord from tower to anchorage.
    if main: return zd + 2.4
    return (za + zb) * 0.5 - 3.5
def cable_z(pts, p):
    d = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]); return float(pts[int(np.argmin(d)), 2])
def in_tile(x, y, x0, n0, pad=2):
    return x0 - pad <= x < x0 + TILE + pad and n0 - pad <= y < n0 + TILE + pad

def ground_tile(tx, ty):
    x0, n0 = tx * TILE, ty * TILE; bx = box(x0, n0, x0 + TILE, n0 + TILE)
    if not bx.intersects(LIMIT): return None
    land, oc, inl, wt, pr = land_water(bx)
    hasland = not land.is_empty and land.area > 1 or pr.area > 1
    if not hasland and inl.area < 1 and not bridges_in(bx): return None
    cells = grid_cells(x0, n0, TILE, 32); ct = STRtree(cells)
    base, ov_, st, wa = Mesh(), Mesh(), Mesh(), Mesh()
    if hasland:
        drape(base, land, cells, ct, MAT['land'], height)
        skirt_edges(base, land, bx, height, 7, MAT['seawall'])
    po = pr.difference(land).buffer(0)
    pz = lambda x, n: np.maximum(height(x, n), 2.5)
    if not po.is_empty: drape(base, po, cells, ct, MAT['pier'], pz); skirt_edges(base, po, bx, pz, 1.6, MAT['pier'])
    for q, k in wt:
        lvl = W_ITEMS[k][1]; hf = (lambda x, n, l=lvl: np.full(np.shape(x), l)) if lvl is not None else (lambda x, n: np.maximum(bil(LOWG, x, n) - 0.4, 0.75))
        drape(wa, q.buffer(0), cells, ct, MAT['water'], hf)
    seen_land = land if land.area < TILE * TILE - 1 else None
    byc = collections.defaultdict(list)
    for k in ar_tree.query(bx, predicate='intersects'): byc[AREAS[k][1]].append(k)
    for c in area_order:
        for k in sorted(byc.get(c, [])):
            q = shapely.intersection(AREAS[k][0], bx)
            if seen_land is not None and not q.is_empty: q = shapely.intersection(q, seen_land)
            drape(ov_, q, cells, ct, MAT[c], height, rnd=k % 256)
    rk = [k for k in rd_tree.query(bx.buffer(20), predicate='intersects')]
    surf = sorted([k for k in rk if not ROADS[k][4]], key=lambda k: (-ROADS[k][1], k))
    def pieces(k):
        g = ROADS[k][0]
        for p in clip_lines(g, bx.buffer(0.01)):
            c = densify(shapely.get_coordinates(p)[:, :2], 24); s0 = float(shapely.line_locate_point(g, shapely.points(c[0]))); yield c, s0
    P = {k: list(pieces(k)) for k in surf}
    for k in surf:
        _, cl, mat, w, _, _, one, nl, _, link, _ = ROADS[k]
        if cl in (2, 3, 4, 5) and not link:
            for c, s0 in P[k]: ribbon(ov_, c, w + (3.6 if cl < 5 else 2.6), MAT['sidewalk'], height(c[:, 0], c[:, 1]))
    for k in surf:
        _, cl, mat, w, _, _, one, nl, _, link, _ = ROADS[k]; info = min(nl, 15) | (16 if one else 0) | (32 if link else 0)
        for c, s0 in P[k]: ribbon(ov_, c, w, mat, height(c[:, 0], c[:, 1]), info, along0=s0)
    for k in rn_tree.query(bx.buffer(40), predicate='intersects'):
        g, kd, w = RUN[k]
        if kd == 'taxiway':
            for p in clip_lines(g, bx): c = densify(shapely.get_coordinates(p)[:, :2], 24); ribbon(ov_, c, w, MAT['taxiway'], height(c[:, 0], c[:, 1]))
    for k in rn_tree.query(bx.buffer(40), predicate='intersects'):
        g, kd, w = RUN[k]
        if kd == 'runway':
            for p in clip_lines(g, bx): c = densify(shapely.get_coordinates(p)[:, :2], 24); ribbon(ov_, c, max(w, 30), MAT['runway'], height(c[:, 0], c[:, 1]), 0, cap=False, along0=float(shapely.line_locate_point(g, shapely.points(c[0]))))
    for k in rl_tree.query(bx, predicate='intersects'):
        g, kd, br, tn, nm, sv = RAILS[k]
        if br: continue
        for p in clip_lines(g, bx): c = densify(shapely.get_coordinates(p)[:, :2], 24); ribbon(ov_, c, 3.0, MAT['rail'], height(c[:, 0], c[:, 1]), 1 if kd in ('light_rail', 'tram') else 0, cap=False, along0=float(shapely.line_locate_point(g, shapely.points(c[0]))))
    for tag, arr, tree in (('r', ROADS, rd_tree), ('t', RAILS, rl_tree)):
        for k in tree.query(bx.buffer(8), predicate='intersects'):
            if (tag, k) not in PROF: continue
            g = arr[k][0]
            if tag == 'r': w, mat, info = ROADS[k][3], ROADS[k][2], min(ROADS[k][7], 15) | (16 if ROADS[k][6] else 0); cl = ROADS[k][1]
            else: w, mat, info, cl = 3.6, MAT['rail'], 0, 2
            sw_ = cl in (2, 3, 4, 5) and tag == 'r'
            bmat = span_mat(ROADS[k][8] if tag == 'r' else '') if tag == 'r' and (BR_STRUCT[k] or ROADS[k][4]) else MAT['deckside']
            for piece in clip_lines(g, bx.buffer(0.4)):
                c = densify(shapely.get_coordinates(piece)[:, :2], 16)
                if len(c) < 2: continue
                z = deck_z(g, tag, k, c)
                ribbon(st, c, w + (2.4 if sw_ else 0.8), MAT['sidewalk'] if sw_ else bmat, z - 0.06, cap=False, skirt=1.2 if cl < 6 else 0.5, skmat=bmat if cl < 6 else None)
                ribbon(st, c, w, mat, z + 0.05, info, cap=False)
                zg = height(c[:, 0], c[:, 1]); up = z - zg
                open_span = tag == 'r' and BR_STRUCT[k] in SPAN_KINDS and ROADS[k][0].length > 180
                if cl < 6 or tag == 't':
                    for j in range(2, len(c) - 2, 4 if cl > 1 else 5):
                        if up[j] > 4.5 and not (open_span and (bool(wet_at(c[j][0], c[j][1])) or up[j] > 12)):
                            d = c[min(j + 1, len(c) - 1)] - c[max(j - 1, 0)]; d = d / (np.hypot(*d) + 1e-9); o = np.array([-d[1], d[0]])
                            for off in ([0] if w < 9 else [-w * .3, w * .3]):
                                q = c[j] + o * off; r = 0.8; V = []
                                for sx, sn in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                                    e = q + d * r * sx + o * r * sn; V += [[e[0], e[1], min(zg[j], z[j] - 1.2) - 4.5, 0], [e[0], e[1], z[j] - 1.0, 0]]
                                I = []
                                for f in range(4): a_, b_ = f * 2, ((f + 1) % 4) * 2; I += [a_, b_, a_ + 1, b_, b_ + 1, a_ + 1]
                                st.add(np.array(V), np.tile([bmat, 128, 0, 0], (8, 1)), I)
                    if tag == 'r' and ROADS[k][4] and cl <= 1:
                        for side in (-1, 1):
                            rail = []
                            for j in range(len(c)):
                                d = c[min(j + 1, len(c) - 1)] - c[max(j - 1, 0)]; d = d / (np.hypot(*d) + 1e-9); o = np.array([-d[1], d[0]])
                                q = c[j] + o * side * (w * 0.5 + 0.35); rail.append([q[0], q[1], z[j] + 1.05])
                            beam(st, rail, 0.07, bmat)
    emit_bridge_detail(st, bx, x0, n0)
    S_ = {**secs('b', base, x0 + 500, n0 + 500), **secs('o', ov_, x0 + 500, n0 + 500), **secs('s', st, x0 + 500, n0 + 500), **secs('w', wa, x0 + 500, n0 + 500)}
    if not S_: return None
    write(f'{OUT}/g/{tx}_{ty}.bin', {}, S_)
    return (tx, ty, base.n, ov_.n, st.n)

def far_tile(tx, ty):
    SZ = 4000; x0, n0 = tx * SZ, ty * SZ; bx = box(x0, n0, x0 + SZ, n0 + SZ)
    if not bx.intersects(LIMIT): return None
    bx = bx.intersection(LIMIT)
    land, oc, inl, wt, pr = land_water(bx, 6)
    if land.is_empty and inl.is_empty and not bridges_in(bx): return None
    cells = grid_cells(x0, n0, SZ, 32); ct = STRtree(cells); base, ov_, wa = Mesh(), Mesh(), Mesh()
    drape(base, land, cells, ct, MAT['land'], height); skirt_edges(base, land, bx, height, 7, MAT['seawall'])
    for q, k in wt:
        if q.area < 3000: continue
        lvl = W_ITEMS[k][1]; hf = (lambda x, n, l=lvl: np.full(np.shape(x), l)) if lvl is not None else (lambda x, n: np.maximum(bil(LOWG, x, n) - 0.4, 0.75))
        drape(wa, q.simplify(5).buffer(0), cells, ct, MAT['water'], hf)
    byc = collections.defaultdict(list)
    for k in ar_tree.query(bx, predicate='intersects'):
        if AREAS[k][0].area > 4000 and AREAS[k][1] not in ('parking', 'pitch', 'track', 'playground', 'pool') or AREAS[k][0].area > 15000: byc[AREAS[k][1]].append(k)
    for c in area_order:
        for k in byc.get(c, []):
            g = AREAS[k][0].simplify(8); q = shapely.intersection(g if g.is_valid else g.buffer(0), bx); q = shapely.intersection(q, land); drape(ov_, q, cells, ct, MAT[c], height, rnd=k % 256)
    for k in sorted(rd_tree.query(bx, predicate='intersects'), key=lambda k: -ROADS[k][1]):
        g, cl, mat, w, br, ly, one, nl, _, link, _ = ROADS[k]
        if cl > 4: continue
        for p in clip_lines(g.simplify(4), bx):
            c = densify(shapely.get_coordinates(p)[:, :2], 125); z = height(c[:, 0], c[:, 1])
            if ('r', k) in PROF: z = np.maximum(z, deck_z(g, 'r', k, c))
            ribbon(ov_, c, w + (2.5 if cl < 4 else 1.0), mat, z, min(nl, 15) | (16 if one else 0), cap=False)
    for k in rl_tree.query(bx, predicate='intersects'):
        if RAILS[k][0].length < 40 or RAILS[k][5]: continue
        for p in clip_lines(RAILS[k][0].simplify(4), bx): c = densify(shapely.get_coordinates(p)[:, :2], 125); ribbon(ov_, c, 4, MAT['rail'], height(c[:, 0], c[:, 1]), 0, cap=False)
    for k in rn_tree.query(bx, predicate='intersects'):
        g, kd, w = RUN[k]
        for p in clip_lines(g, bx): c = densify(shapely.get_coordinates(p)[:, :2], 125); ribbon(ov_, c, w, MAT[kd], height(c[:, 0], c[:, 1]), 0, cap=False)
    S_ = {**secs('b', base, x0 + 2000, n0 + 2000), **secs('o', ov_, x0 + 2000, n0 + 2000), **secs('w', wa, x0 + 2000, n0 + 2000)}
    if not S_: return None
    write(f'{OUT}/f/{tx}_{ty}.bin', {}, S_)
    return (tx, ty, base.n, ov_.n)

# ------------------------------------------------------------------ buildings, areas, trees & lights
LIMIT = box(X0, N0, X1, N1)
STY = {k: i for i, k in enumerate(['wood', 'brick', 'brownstone', 'stone', 'concrete', 'glass', 'industrial', 'civic', 'structure', 'modern'])}
# named areas, drawn by someone local in cities/<id>/areas.geojson (polygons with a "name"). Without the file the
# 2.5 km about the centre is one area named after the city, so a first bake still has a lit, built-up middle.
areas_path = os.path.join(CITY_DIR, 'areas.geojson')
HOODS = []
if os.path.exists(areas_path):
  for f in json.load(open(areas_path, encoding='utf8'))['features']:
      g = to_local(shapely.geometry.shape(f['geometry'])); g = g if g.is_valid else g.buffer(0)
      HOODS.append((f['properties'].get('name') or '?', g))
else:
    HOODS.append((CITY['name'], shapely.Point(0, 0).buffer(2500)))
HTREE = STRtree([g for _, g in HOODS])
# areas built up enough for town streets and lamps: the city's list, or every named area
TOWNS = set(BAKE.get('dense') or [n for n, _ in HOODS])

def parse_num(s):
    m = re.search(r'[\d.]+', str(s or ''))
    return float(m.group(0)) if m else None

# OSM buildings lookup for heights, levels, names, and building type
OB = []
for g, btype, nm, ht, lv, rs in L.get('osm_building', []):
    h = parse_num(ht)
    fl = parse_num(lv)
    if h is None and fl: h = fl * 3.2 + 1.2
    OB.append((g, g.representative_point(), btype or '', nm or '', h, fl, rs or ''))
OTREE = STRtree([x[0] for x in OB]) if OB else None
# Large venues are often unnamed on the building outline; the name sits on a part or a stadium POI
# Stadium POIs often sit on the leisure area, a few dozen metres off the seating bowl
PN = [(g, tags.get('name')) for g, tags in L.get('part', []) if tags.get('name')]
PTREE = STRtree([g for g, _ in PN]) if PN else None
PART = []
for g, tags in L.get('part', []):
    ph = parse_num(tags.get('height')); fl = parse_num(tags.get('building:levels')); mh = parse_num(tags.get('min_height')) or 0.0
    if ph is None and fl: ph = fl * 3.2 + 1.2
    PART.append((g, tags.get('name') or '', ph, mh, tags.get('building:part') or ''))
PART_TREE = STRtree([p[0] for p in PART]) if PART else None
STAD = [(shapely.Point(x, y), n) for x, y, k, v, n, *_ in L.get('poi', []) if v == 'stadium' and n]
STREE = STRtree([p for p, _ in STAD]) if STAD else None

rows = con.execute(f"select height, num_floors, min_height, roof_shape, subtype, class, has_parts, name, wkb from '{GEO}/overture/building.parquet'").fetchall()
bg = shapely.from_wkb([bytes(r[8]) for r in rows]) if rows else np.array([], dtype=object)
if len(bg):
    bg = shapely.transform(bg, lambda c: np.column_stack(fwd(c[:, 0], c[:, 1])))
cent = shapely.get_coordinates(shapely.centroid(bg)) if len(bg) else np.zeros((0, 2))
bt = np.floor(cent / TILE).astype(int) if len(bg) else np.zeros((0, 2), int)
BYT = collections.defaultdict(list)
for k, (a, b) in enumerate(bt): BYT[(int(a), int(b))].append(k)
BAREA = shapely.area(bg) if len(bg) else np.zeros(0)
log('overture buildings', len(rows), 'osm buildings', len(OB), 'areas', len(HOODS))

def load_bridge_spans():
    cand = [k for k, r in enumerate(ROADS) if r[4] and r[1] <= 1 and BR_STRUCT[k] in SPAN_KINDS and r[0].length > 180]
    keep = []
    for k in sorted(cand, key=lambda i: -ROADS[i][0].length):
        g = ROADS[k][0]
        if any(g.distance(ROADS[j][0]) < 30 for j in keep): continue
        keep.append(k)
    return keep
def load_bridge_towers(spans):
    pieces = []
    for g, tags in L.get('part', []):
        if tags.get('tower:type') != 'bridge' and not (tags.get('man_made') == 'tower' and 'bridge' in (tags.get('tower:type') or '')): continue
        ph = parse_num(tags.get('height')); mh = parse_num(tags.get('min_height')) or 0.0
        if not ph or ph < 4: continue
        pieces.append((g, ph, mh))
    seed = [p[0] for p in pieces]
    if seed:
        stree = STRtree(seed)
        for g, tags in L.get('part', []):
            if tags.get('tower:type') == 'bridge': continue
            ph = parse_num(tags.get('height')); mh = parse_num(tags.get('min_height')) or 0.0
            if not ph or ph < 4: continue
            if any(g.distance(seed[j]) < 18 for j in stree.query(g.buffer(18), predicate='intersects')): pieces.append((g, ph, mh))
    clusters = []
    for g, ph, mh in pieces:
        c = g.centroid; hit = None
        for clu in clusters:
            if math.hypot(c.x - clu['x'], c.y - clu['y']) < 36: hit = clu; break
        if hit is None:
            hit = {'x': c.x, 'y': c.y, 'top': 0.0, 'pieces': [], 'mat': MAT['bridge']}; clusters.append(hit)
        z0 = float(bridge_ground(c.x, c.y))
        hit['pieces'].append((g, z0 + mh, z0 + ph)); hit['top'] = max(hit['top'], z0 + ph)
        hit['x'] = (hit['x'] + c.x) * 0.5; hit['y'] = (hit['y'] + c.y) * 0.5
    span_geoms = [ROADS[k][0] for k in spans]
    stree = STRtree(span_geoms) if span_geoms else None
    if stree is not None:
        for k, g in enumerate(bg):
            h = rows[k][0]
            if not h or h < 90 or BAREA[k] > 3500 or BAREA[k] < 40: continue
            x, n = cent[k]
            near = stree.query(shapely.Point(x, n).buffer(42), predicate='intersects')
            if not len(near): continue
            if any(math.hypot(x - c['x'], n - c['y']) < 40 for c in clusters): continue
            z0 = float(bridge_ground(x, n)); nm = rows[k][7] or ''
            clusters.append({'x': float(x), 'y': float(n), 'top': z0 + float(h), 'pieces': [(g, z0, z0 + float(h))], 'mat': span_mat(nm), 'solid': True})
    for clu in clusters:
        if stree is None: continue
        j = stree.nearest(shapely.Point(clu['x'], clu['y']))
        if span_geoms[j].distance(shapely.Point(clu['x'], clu['y'])) < 55:
            clu['mat'] = span_mat(ROADS[spans[j]][8])
    return clusters
def load_bridge_masses(spans):
    span_geoms = [ROADS[k][0] for k in spans]
    if not span_geoms: return []
    stree = STRtree(span_geoms); out = []
    for g, _bt, nm, ht, _lv, _rs in L.get('osm_building', []):
        if not re.search(r'\b(anchor|anchorage|pylon)\b', nm or '', re.I): continue
        c = g.centroid; j = int(stree.nearest(shapely.Point(c.x, c.y)))
        if span_geoms[j].distance(shapely.Point(c.x, c.y)) > 140: continue
        k = spans[j]; p = span_geoms[j].interpolate(span_geoms[j].project(shapely.Point(c.x, c.y)))
        z0 = float(bridge_ground(c.x, c.y)); deck = float(deck_z(span_geoms[j], 'r', k, np.array([[p.x, p.y]]))[0])
        tagged = parse_num(ht)
        if tagged and tagged > 2: top = z0 + tagged
        elif re.search(r'pylon', nm or '', re.I): top = max(z0 + 28.0, deck + 16.0)
        else: top = max(z0 + 18.0, deck + 2.5)
        kind = 'pylon' if re.search(r'pylon', nm or '', re.I) else 'anchorage'
        out.append({'g': g, 'z0': z0, 'z1': top, 'mat': span_mat(ROADS[k][8]), 'kind': kind})
    return out
def load_bridge_arches():
    out, seen = [], set()
    for g, _st, nm in L.get('bridge_span', []):
        if not re.search(r'\barch\b', nm or '', re.I) or g is None or g.is_empty: continue
        key = (round(g.centroid.x), round(g.centroid.y))
        if key in seen: continue
        seen.add(key)
        coords = shapely.get_coordinates(g)[:, :2]
        poly = Polygon(coords) if len(coords) >= 4 else g.buffer(10)
        if not poly.is_valid: poly = poly.buffer(0)
        if poly.is_empty or poly.area < 40: continue
        out.append((poly, nm or ''))
    return out
def bridge_tower_building(g, h, x, n):
    if TOWER_TREE is not None:
        for j in TOWER_TREE.query(shapely.Point(x, n).buffer(28), predicate='intersects'):
            if math.hypot(x - BRIDGE_TOWERS[j]['x'], n - BRIDGE_TOWERS[j]['y']) < 28: return True
    if MASS_TREE is None: return False
    for j in MASS_TREE.query(g, predicate='intersects'):
        if g.intersection(BRIDGE_MASSES[j]['g']).area > min(g.area, BRIDGE_MASSES[j]['g'].area) * 0.35: return True
    return False
def span_side(g, s, side, off):
    p = g.interpolate(s); q0, q1 = g.interpolate(max(0, s - 4)), g.interpolate(min(g.length, s + 4))
    d = np.array([q1.x - q0.x, q1.y - q0.y]); d /= np.hypot(*d) + 1e-9
    o = np.array([-d[1], d[0]]) * side * off
    return np.array([p.x + o[0], p.y + o[1]])
SPAN_CHAIN = {}
def span_chain(k):
    if k in SPAN_CHAIN: return SPAN_CHAIN[k]
    name = (ROADS[k][8] or '').strip().lower()
    parts = [k]; coords = [tuple(map(float, c)) for c in ROADS[k][0].coords]
    seed0, seed1 = coords[0], coords[-1]
    def near_tower(pt):
        return any(math.hypot(pt[0] - tw['x'], pt[1] - tw['y']) < 48 for tw in BRIDGE_TOWERS)
    def grow(at_start):
        end = coords[0] if at_start else coords[-1]; best = None
        for j, r in enumerate(ROADS):
            if j in parts or not r[4] or r[1] > 1 or r[0].length < 20 or r[0].length > 900: continue
            if (r[8] or '').strip().lower() != name or not name: continue
            if BR_STRUCT[j] and BR_STRUCT[j] not in SPAN_KINDS: continue
            cs = [tuple(map(float, c)) for c in r[0].coords]
            d0 = math.hypot(cs[0][0] - end[0], cs[0][1] - end[1]); d1 = math.hypot(cs[-1][0] - end[0], cs[-1][1] - end[1])
            d = min(d0, d1)
            if d < 4 and (best is None or d < best[0]): best = (d, j, cs, d0 <= d1)
        return best
    while near_tower(seed0):
        hit = grow(True)
        if not hit: break
        _, j, cs, start_near = hit
        coords = (cs[::-1][:-1] if start_near else cs[:-1]) + coords; parts.append(j)
    while near_tower(seed1):
        hit = grow(False)
        if not hit: break
        _, j, cs, start_near = hit
        coords = coords + (cs[1:] if start_near else cs[::-1][1:]); parts.append(j)
    line = shapely.LineString(coords)
    for m in BRIDGE_MASSES:
        if m.get('kind') != 'anchorage': continue
        c = m['g'].centroid
        if line.distance(shapely.Point(c.x, c.y)) < 8: continue
        d0 = math.hypot(coords[0][0] - c.x, coords[0][1] - c.y); d1 = math.hypot(coords[-1][0] - c.x, coords[-1][1] - c.y)
        if d0 < 90 and d0 <= d1: coords = [(float(c.x), float(c.y))] + coords
        elif d1 < 90: coords = coords + [(float(c.x), float(c.y))]
        line = shapely.LineString(coords)
    SPAN_CHAIN[k] = (line, parts)
    return SPAN_CHAIN[k]
def chain_deck(parts, x, y):
    pt = shapely.Point(x, y); j = min(parts, key=lambda i: ROADS[i][0].distance(pt))
    gj = ROADS[j][0]; p = gj.interpolate(gj.project(pt))
    return float(deck_z(gj, 'r', j, np.array([[p.x, p.y]]))[0])
def span_cable_range(line, towers):
    s0, s1 = towers[0][0], towers[-1][0]; left, right = [], []
    for m in BRIDGE_MASSES:
        if m.get('kind') != 'anchorage': continue
        c = m['g'].centroid; pt = shapely.Point(c.x, c.y)
        if line.distance(pt) > 90: continue
        s = float(line.project(pt))
        if s < s0 - 40: left.append(s)
        elif s > s1 + 40: right.append(s)
    lo = max(left) if left else 0.0; hi = min(right) if right else float(line.length)
    left_p, right_p = [], []
    for m in BRIDGE_MASSES:
        if m.get('kind') != 'pylon': continue
        c = m['g'].centroid; pt = shapely.Point(c.x, c.y)
        if line.distance(pt) > 80: continue
        s = float(line.project(pt))
        if s0 - 520 < s < s0 - 180: left_p.append(s)
        elif s1 + 180 < s < s1 + 520: right_p.append(s)
    if left_p and right_p:
        lo, hi = max(left_p), min(right_p)
    left, right = s0 - lo, hi - s1
    if left > 40 and right > 40 and abs(left - right) > 24:
        side = min(left, right); lo, hi = s0 - side, s1 + side
    return lo, hi
def span_cable_nodes(line, towers, lo, hi):
    stations = [(float(s), tw) for s, tw in towers]
    for m in BRIDGE_MASSES:
        if m.get('kind') != 'anchorage': continue
        c = m['g'].centroid; pt = shapely.Point(c.x, c.y)
        if line.distance(pt) > 90: continue
        s = float(line.project(pt))
        if not (lo + 40 < s < hi - 40): continue
        if any(abs(s - t) < 55 for t, _tw in stations): continue
        stations.append((s, None))
    stations.sort(key=lambda x: x[0])
    return [(lo, None)] + stations + [(hi, None)]
def keep_bridge_mass(mass):
    if mass.get('kind') != 'pylon': return True
    c = mass['g'].centroid; pt = shapely.Point(c.x, c.y)
    for k in SPAN_ROADS:
        if BR_STRUCT[k] not in ('suspension', 'simple-suspension'): continue
        line, _parts = span_chain(k)
        if line.distance(pt) > 90: continue
        towers = [(float(line.project(shapely.Point(tw['x'], tw['y']))), tw) for tw in BRIDGE_TOWERS if line.distance(shapely.Point(tw['x'], tw['y'])) <= 48]
        towers.sort(key=lambda x: x[0])
        if len(towers) < 2: continue
        lo, hi = span_cable_range(line, towers)
        if lo - 40 <= float(line.project(pt)) <= hi + 40: return True
    return False
def match_tower_tops(spans):
    for k in spans:
        near = [tw for tw in BRIDGE_TOWERS if ROADS[k][0].distance(shapely.Point(tw['x'], tw['y'])) <= 48]
        if len(near) < 2: continue
        tops = [tw['top'] for tw in near]
        top = max(tops)
        for tw in near:
            d = top - tw['top']
            if d <= 0: continue
            tw['pieces'] = [(g, z0, z1 + d) for g, z0, z1 in tw['pieces']]; tw['top'] = top
def level_suspension_decks():
    for k in SPAN_ROADS:
        if BR_STRUCT[k] not in ('suspension', 'simple-suspension'): continue
        line, parts = span_chain(k); towers = []
        for tw in BRIDGE_TOWERS:
            pt = shapely.Point(tw['x'], tw['y'])
            if line.distance(pt) <= 48: towers.append((float(line.project(pt)), tw))
        towers.sort(key=lambda x: x[0])
        if len(towers) < 2: continue
        lo, hi = span_cable_range(line, towers)
        if hi - lo < 200: continue
        mid = line.interpolate((towers[0][0] + towers[-1][0]) * 0.5); target = chain_deck(parts, mid.x, mid.y)
        name = (ROADS[k][8] or '').strip().lower()
        for i, r in enumerate(ROADS):
            if not r[4] or r[1] > 1 or ('r', i) not in PROF: continue
            if (r[8] or '').strip().lower() != name or r[0].distance(line) > 60: continue
            s, p, z = PROF[('r', i)]; zn = np.array(z, float)
            stations = np.array([line.project(shapely.Point(float(q[0]), float(q[1]))) for q in p])
            inside = (stations >= lo - 6) & (stations <= hi + 6); zn[inside] = target
            for n, cs in enumerate(stations):
                if inside[n]: continue
                if cs < lo and lo - cs < 90:
                    t = (lo - cs) / 90; zn[n] = target * (1 - t) + float(z[n]) * t
                elif cs > hi and cs - hi < 90:
                    t = (cs - hi) / 90; zn[n] = target * (1 - t) + float(z[n]) * t
            PROF[('r', i)][2] = zn
def raise_bridge_pylons():
    for m in BRIDGE_MASSES:
        if m.get('kind') != 'pylon': continue
        c = m['g'].centroid; decks = []
        for k in SPAN_ROADS:
            if BR_STRUCT[k] not in ('suspension', 'simple-suspension'): continue
            line, parts = span_chain(k)
            if line.distance(shapely.Point(c.x, c.y)) < 90: decks.append(chain_deck(parts, c.x, c.y))
        if decks: m['z1'] = max(decks) + 12.0
def emit_truss(st, g, k, w, mat, bx, x0, n0):
    if BR_STRUCT[k] not in ('suspension', 'self-anchored_suspension', 'simple-suspension'): return
    depth, half = 7.4, w * 0.5 + 0.35
    step = 14.0; nstep = max(2, int(g.length / step))
    for side in (-1.0, 1.0):
        upper, lower = [], []
        for i in range(nstep + 1):
            s = g.length * i / nstep; xy = span_side(g, s, side, half)
            zd = float(deck_z(g, 'r', k, np.array([[g.interpolate(s).x, g.interpolate(s).y]]))[0])
            upper.append([xy[0], xy[1], zd - 0.35]); lower.append([xy[0], xy[1], zd - depth])
        for i in range(nstep):
            if not in_tile(upper[i][0], upper[i][1], x0, n0, 16) and not in_tile(upper[i + 1][0], upper[i + 1][1], x0, n0, 16): continue
            beam(st, [upper[i], upper[i + 1]], 0.16, mat); beam(st, [lower[i], lower[i + 1]], 0.18, mat)
            beam(st, [upper[i], lower[i]], 0.09, mat)
            beam(st, [upper[i], lower[i + 1]] if i % 2 == 0 else [lower[i], upper[i + 1]], 0.08, mat)
def emit_sas_cable(st, g, k, w, mat, bx, x0, n0, towers):
    s_tw, tw = towers[0]
    if any(ROADS[j][0].length > g.length and ROADS[j][0].distance(shapely.Point(tw['x'], tw['y'])) < 48 for j in SPAN_ROADS if j != k): return
    right, left = span_side(g, s_tw, 1.0, 1.0), span_side(g, s_tw, -1.0, 1.0)
    side = 1.0 if math.hypot(right[0] - tw['x'], right[1] - tw['y']) <= math.hypot(left[0] - tw['x'], left[1] - tw['y']) else -1.0
    off = max(4.0, g.distance(shapely.Point(tw['x'], tw['y'])))
    def sas_end(direction):
        s = s_tw; last = s_tw
        while True:
            nxt = s + direction * 16.0
            if nxt < 0 or nxt > g.length or abs(nxt - s_tw) > 900: break
            p = g.interpolate(nxt); zd = float(deck_z(g, 'r', k, np.array([[p.x, p.y]]))[0]); zg = float(height(p.x, p.y))
            if zd - zg < 10 and not bool(wet_at(p.x, p.y)): break
            s = nxt; last = nxt
        return last
    nodes = [sas_end(-1.0), s_tw, sas_end(1.0)]
    for s0, s1 in zip(nodes, nodes[1:]):
        if s1 - s0 < 40: continue
        aa, bb = span_side(g, s0, side, off), span_side(g, s1, side, off)
        pa, pb = g.interpolate(s0), g.interpolate(s1)
        za = float(deck_z(g, 'r', k, np.array([[pa.x, pa.y]]))[0]) + 1.2
        zb = float(deck_z(g, 'r', k, np.array([[pb.x, pb.y]]))[0]) + 1.2
        if abs(s0 - s_tw) < 1: za = tw['top'] - 1.5
        if abs(s1 - s_tw) < 1: zb = tw['top'] - 1.5
        pm = g.interpolate((s0 + s1) * 0.5); zd = float(deck_z(g, 'r', k, np.array([[pm.x, pm.y]]))[0])
        pts = parabola(aa, bb, za, zb, cable_zmid(za, zb, zd, False), max(8, int((s1 - s0) / 28)))
        if bx.buffer(20).intersects(shapely.LineString(pts[:, :2])): beam(st, pts, 0.32, mat)
        for s in np.arange(s0 + 16, s1 - 8, 18):
            cable = span_side(g, float(s), side, off)
            if not in_tile(cable[0], cable[1], x0, n0, 24): continue
            zc = cable_z(pts, cable)
            pj = g.interpolate(float(s)); zdj = float(deck_z(g, 'r', k, np.array([[pj.x, pj.y]]))[0])
            beam(st, [[cable[0], cable[1], zc], [pj.x, pj.y, zdj + 0.4]], 0.055, mat)
def emit_arches(st, bx):
    for poly, nm in BRIDGE_ARCHES:
        if not poly.intersects(bx.buffer(8)): continue
        rect = poly.minimum_rotated_rectangle
        rc = list(rect.exterior.coords); e0 = np.array(rc[1]) - np.array(rc[0]); e1 = np.array(rc[2]) - np.array(rc[1])
        axis = e0 if np.hypot(*e0) >= np.hypot(*e1) else e1; axis = axis / (np.hypot(*axis) + 1e-9)
        across = np.array([-axis[1], axis[0]]); c = np.array([poly.centroid.x, poly.centroid.y])
        half_l = max(np.hypot(*e0), np.hypot(*e1)) * 0.5; half_w = min(np.hypot(*e0), np.hypot(*e1)) * 0.42
        deck = None
        for k in rd_tree.query(poly.buffer(24), predicate='intersects'):
            if ROADS[k][4] and ROADS[k][1] <= 1: deck = k; break
        mat = span_mat(ROADS[deck][8] if deck is not None else nm)
        pts_n = max(10, int(half_l / 6))
        for side in (-1.0, 1.0):
            rib, posts = [], []
            for i in range(pts_n + 1):
                t = i / pts_n; along = (t - 0.5) * 2 * half_l
                xy = c + axis * along + across * side * half_w
                if deck is None: zd = float(height(xy[0], xy[1])) + 28
                else:
                    p = ROADS[deck][0].interpolate(ROADS[deck][0].project(shapely.Point(xy[0], xy[1])))
                    zd = float(deck_z(ROADS[deck][0], 'r', deck, np.array([[p.x, p.y]]))[0])
                rise = 34.0 * math.sin(math.pi * t)
                rib.append([xy[0], xy[1], zd - 1.4 - (34.0 - rise)])
                if 0 < i < pts_n and i % 2 == 0: posts.append((xy, zd, rib[-1][2]))
            if bx.buffer(16).intersects(shapely.LineString([(p[0], p[1]) for p in rib])): beam(st, rib, 0.55, mat)
            for xy, zd, zr in posts: beam(st, [[xy[0], xy[1], zr], [xy[0], xy[1], zd - 0.6]], 0.16, mat)
def emit_bridge_detail(st, bx, x0, n0):
    for tw in BRIDGE_TOWERS:
        if not bx.buffer(30).intersects(shapely.Point(tw['x'], tw['y'])): continue
        for g, z0, z1 in tw['pieces']:
            if g.intersects(bx.buffer(4)): extrude_mesh(st, shapely.intersection(g, bx.buffer(8)), z0, z1, tw['mat'])
    for mass in BRIDGE_MASSES:
        if mass['g'].intersects(bx.buffer(4)) and keep_bridge_mass(mass):
            extrude_mesh(st, shapely.intersection(mass['g'], bx.buffer(8)), mass['z0'], mass['z1'], mass['mat'])
    emit_arches(st, bx)
    for k in SPAN_ROADS:
        g = ROADS[k][0]; w = ROADS[k][3]; mat = span_mat(ROADS[k][8])
        line, parts = span_chain(k)
        if not line.intersects(bx.buffer(40)): continue
        for j in parts: emit_truss(st, ROADS[j][0], j, ROADS[j][3], mat, bx, x0, n0)
        towers = []
        for tw in BRIDGE_TOWERS:
            pt = shapely.Point(tw['x'], tw['y'])
            if line.distance(pt) > 48: continue
            towers.append((line.project(pt), tw))
        towers.sort(key=lambda x: x[0])
        if BR_STRUCT[k] == 'self-anchored_suspension' and len(towers) == 1:
            emit_sas_cable(st, g, k, w, mat, bx, x0, n0, towers); continue
        if len(towers) < 2: continue
        lo, hi = span_cable_range(line, towers)
        off = max(w * 0.5 + 4.2, 11.0)
        nodes = span_cable_nodes(line, towers, lo, hi)
        for side in (-1.0, 1.0):
            for (s0, a), (s1, b) in zip(nodes, nodes[1:]):
                if s1 - s0 < 40: continue
                pa, pb = line.interpolate(s0), line.interpolate(s1)
                aa, bb = span_side(line, s0, side, off), span_side(line, s1, side, off)
                za = a['top'] - 1.5 if a else chain_deck(parts, pa.x, pa.y) + 1.2
                zb = b['top'] - 1.5 if b else chain_deck(parts, pb.x, pb.y) + 1.2
                mid_s = (s0 + s1) * 0.5; pm = line.interpolate(mid_s)
                zd = chain_deck(parts, pm.x, pm.y)
                pts = parabola(aa, bb, za, zb, cable_zmid(za, zb, zd, bool(a and b)), max(8, int((s1 - s0) / 28)))
                if bx.buffer(20).intersects(shapely.LineString(pts[:, :2])): beam(st, pts, 0.28, mat)
                if a or b:
                    for s in np.arange(s0 + 16, s1 - 8, 18):
                        sp = span_side(line, float(s), side, off)
                        if not in_tile(sp[0], sp[1], x0, n0, 8): continue
                        zd = chain_deck(parts, sp[0], sp[1])
                        beam(st, [[sp[0], sp[1], zd + 0.4], [sp[0], sp[1], cable_z(pts, sp)]], 0.055, mat)
            if BR_STRUCT[k] == 'cable-stayed':
                for s, tw in towers:
                    top = np.array([tw['x'], tw['y'], tw['top'] - 2])
                    for ds in range(-220, 221, 28):
                        ss = min(g.length, max(0, s + ds))
                        if abs(ss - s) < 20: continue
                        q = g.interpolate(ss); sp = span_side(g, ss, side, off)
                        zd = float(deck_z(g, 'r', k, np.array([[q.x, q.y]]))[0])
                        if bx.buffer(12).intersects(shapely.LineString([(top[0], top[1]), (sp[0], sp[1])])):
                            beam(st, [top, [sp[0], sp[1], zd + 0.6]], 0.08, mat)

def hood_at(x, n):
    r = HTREE.query(shapely.points(x, n), predicate='within'); return HOODS[r[0]][0] if len(r) else ''

def style(hood, h, area, cls, sub, rnd):
    if cls in ('industrial', 'warehouse', 'factory', 'hangar', 'farm_auxiliary', 'barn', 'cowshed', 'shed') or sub == 'industrial' or sub == 'agricultural': return 'industrial'
    if cls in ('church', 'cathedral', 'chapel', 'abbey', 'castle', 'civic', 'government', 'library', 'museum', 'courthouse', 'university', 'college', 'school', 'hospital', 'public', 'train_station') or sub in ('civic', 'religious', 'education', 'medical'):
        return 'stone' if cls in ('church', 'cathedral', 'chapel', 'abbey', 'castle', 'courthouse', 'museum') else ('modern' if h > 16 and rnd < .4 else 'civic')
    if h > 22: return 'modern' if rnd < .5 else ('glass' if rnd < .8 else 'stone')
    if hood in TOWNS:
        if area > 1200 and h < 13: return 'industrial' if rnd < .4 else 'modern'
        if h > 11: return 'stone' if rnd < .45 else ('brick' if rnd < .75 else 'modern')
        return 'wood' if rnd < .55 else ('stone' if rnd < .82 else 'brick')
    if area > 900 and h < 11: return 'industrial' if rnd < .7 else 'concrete'
    if h < 12 and area < 450: return 'wood' if rnd < .88 else 'stone'
    return 'stone' if rnd < .5 else ('modern' if rnd < .8 else 'brick')

# Named landmarks get their own materials (tints: 3 white steeple or tower, 9 white structure): bake.json "landmarks"
# tint is a shader code, not a colour: a hex string used to crash the tile and drop every building on it
def load_landmarks(rows):
    out = []
    for i, row in enumerate(rows or []):
        if not isinstance(row, (list, tuple)) or len(row) != 3: raise SystemExit(f'bake.json landmarks[{i}] must be [regex, style, tint]')
        p, sty, tint = row
        if sty not in STY: raise SystemExit(f'bake.json landmarks[{i}] style {sty!r} is not one of {", ".join(STY)}')
        if not isinstance(tint, int) or isinstance(tint, bool) or not 0 <= tint <= 9: raise SystemExit(f'bake.json landmarks[{i}] tint must be an integer 0-9, not {tint!r}')
        out.append((re.compile(p, re.I), sty, tint))
    return out
LANDMARKS = load_landmarks(BAKE.get('landmarks', []))
def landmark(nm):
    for rx, sty, tint in LANDMARKS:
        if rx.search(nm or ''): return sty, tint
    return None
SPAN_ROADS = load_bridge_spans()
BRIDGE_TOWERS = load_bridge_towers(SPAN_ROADS)
match_tower_tops(SPAN_ROADS)
BRIDGE_MASSES = load_bridge_masses(SPAN_ROADS)
level_suspension_decks()
snap_walk_decks()
raise_bridge_pylons()
BRIDGE_ARCHES = load_bridge_arches()
TOWER_TREE = STRtree([shapely.Point(t['x'], t['y']) for t in BRIDGE_TOWERS]) if BRIDGE_TOWERS else None
MASS_TREE = STRtree([m['g'] for m in BRIDGE_MASSES]) if BRIDGE_MASSES else None
log('bridge spans', len(SPAN_ROADS), 'towers', len(BRIDGE_TOWERS), 'masses', len(BRIDGE_MASSES), 'arches', len(BRIDGE_ARCHES))

def venue_hit(g, bcls):
    if bcls in ('stadium', 'arena', 'grandstand'): return True
    if STREE is None: return False
    for j in STREE.query(g.buffer(90), predicate='intersects'):
        if g.distance(STAD[j][0]) <= 90: return True
    return False
def venue_name(g):
    if STREE is None: return ''
    best = None
    for j in STREE.query(g.buffer(90), predicate='intersects'):
        d = float(g.distance(STAD[j][0]))
        if d > 90: continue
        if best is None or d < best[0]: best = (d, STAD[j][1])
    return best[1] if best else ''
def detail_parts(g, area):
    if PART_TREE is None: return []
    out = []
    for j in PART_TREE.query(g, predicate='intersects'):
        pg, pn, ph, mh, pk = PART[j]
        if pg.area > area * 0.7: continue
        if g.intersection(pg).area < 20: continue
        out.append((pg, pn, ph, mh, pk))
    return out
def keep_shape(p, tol):
    s = p.simplify(tol)
    if s.geom_type != 'Polygon' or not s.is_valid or (p.interiors and not s.interiors): return p
    return s
def osm_overlap(g, j):
    og = OB[j][0]
    try: ov = g.intersection(og).area
    except Exception: return 0.0
    return ov if ov >= min(40.0, 0.22 * min(g.area, og.area)) else 0.0

def rnd01(x, n): return (math.sin(x * 12.9898 + n * 78.233) * 43758.5453) % 1.0
class BMesh:
    def __init__(s): s.p = []; s.a = []; s.i = []; s.n = 0
    def add(s, v, base, sty, rnd, idx, top, ox, on, tint=0):
        q = np.empty((len(v), 4), 'i2'); q[:, 0] = np.clip(np.round((v[:, 0] - ox) * Q), -32767, 32767); q[:, 1] = np.clip(np.round(v[:, 2] * Q), -32767, 32767)
        q[:, 2] = np.clip(np.round(-(v[:, 1] - on) * Q), -32767, 32767); q[:, 3] = np.clip(np.round((v[:, 2] - base) * 8), -32767, 32767)
        a = np.tile(np.array([sty, int(rnd * 255), min(255, int(round(top - base))), tint], 'u1'), (len(v), 1))
        s.p.append(q); s.a.append(a); s.i.append(np.asarray(idx, 'i8').reshape(-1) + s.n); s.n += len(v)
    def secs(s, pre=''):
        if not s.n: return {}
        i = np.concatenate(s.i).astype('u4'); i = i.astype('u2') if s.n < 65536 else i
        return {pre + 'p': np.concatenate(s.p), pre + 'a': np.concatenate(s.a), pre + 'i': i}
def extrude(p, z0, z1, below=4.0):
    ext = [np.asarray(shapely.geometry.polygon.orient(p).exterior.coords)[:-1, :2]] + [np.asarray(r.coords)[:-1, :2] for r in shapely.geometry.polygon.orient(p).interiors]
    V, I, n = [], [], 0
    for r in ext:
        k = len(r); V.append(np.column_stack([r, np.full(k, z0 - below)])); V.append(np.column_stack([r, np.full(k, z1)])); j = (np.arange(k) + 1) % k; a = np.arange(k)
        I.append(np.column_stack([n + a, n + j, n + k + a, n + j, n + k + j, n + k + a])); n += 2 * k
    v = np.concatenate(ext); t = earcut.triangulate_float64(v, np.cumsum([len(r) for r in ext]).astype('u4')).reshape(-1, 3)
    if len(t):
        A = v[t]; cr = (A[:, 1, 0] - A[:, 0, 0]) * (A[:, 2, 1] - A[:, 0, 1]) - (A[:, 1, 1] - A[:, 0, 1]) * (A[:, 2, 0] - A[:, 0, 0]); t = np.where((cr < 0)[:, None], t[:, ::-1], t)
        V.append(np.column_stack([v, np.full(len(v), z1)])); I.append(t + n)
    return np.concatenate(V), np.concatenate([x.reshape(-1) for x in I])
def obb(p):
    r = shapely.minimum_rotated_rectangle(p)
    if r.geom_type != 'Polygon': return None
    c = np.asarray(shapely.geometry.polygon.orient(r).exterior.coords)[:4, :2]; a, b = np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))
    if a < b: c = np.roll(c, -1, axis=0); a, b = b, a
    return c, a, b, r.area
def gable(c, z0, eave, ridge, hip, below=4.0):
    m1, m2 = (c[1] + c[2]) / 2, (c[3] + c[0]) / 2; d = m2 - m1; m1, m2 = m1 + d * hip, m2 - d * hip
    V = np.array([[*q, z0 - below] for q in c] + [[*q, eave] for q in c] + [[*m1, ridge], [*m2, ridge]])
    I = []
    for k in range(4): j = (k + 1) % 4; I += [k, j, 4 + k, j, 4 + j, 4 + k]
    I += [4, 5, 8, 4, 8, 9, 6, 7, 9, 6, 9, 8, 5, 6, 8, 7, 4, 9]
    return V, np.array(I)

# Index OSM tree nodes & lamps by tile
OSM_TREES = collections.defaultdict(list)
for x, y, lt, ht in L.get('tree', []):
    h = parse_num(ht) or (7.5 + rnd01(x, y) * 6.5)
    OSM_TREES[(int(x // TILE), int(y // TILE))].append((x, y, float(np.clip(h, 3.0, 26.0))))

LIGHTS = collections.defaultdict(list)
for x, y in L.get('lamp', []):
    LIGHTS[(int(x // TILE), int(y // TILE))].append((x, y))
# Supplement lamps along lit or town-centre streets so built-up areas glow at night
for g, cl, mat, w, br, lyr, one, nl, name, link, lit in ROADS:
    if cl > 5 or link or g.length < 15: continue
    is_lit = (lit == 'yes')
    if not is_lit:
        mp = g.interpolate(0.5, normalized=True)
        h_name = hood_at(mp.x, mp.y)
        is_lit = (cl <= 5 and h_name in TOWNS)
    if not is_lit: continue
    step = 44.0 if cl <= 3 else 56.0
    for s in np.arange(step * 0.5, g.length, step):
        pt = g.interpolate(float(s))
        LIGHTS[(int(pt.x // TILE), int(pt.y // TILE))].append((float(pt.x), float(pt.y)))
LIGHTS = {k: np.array(v[:1200]) for k, v in LIGHTS.items()}

# Canopy areas for organic tree synthesis in woods, parks & nature reserves 
CANOPY_DENSITY = {'wood': 18.0, 'park': 28.0, 'reserve': 34.0, 'golf': 48.0, 'scrub': 42.0, 'cemetery': 38.0}

def building_tile(tx, ty):
    x0, n0 = tx * TILE, ty * TILE; ox, on = x0 + 500, n0 + 500; bx = box(x0, n0, x0 + TILE, n0 + TILE)
    B, M = BMesh(), BMesh(); names = {}; info = []; tall = []
    bld_geoms = []
    def emit_mid(foot, z0, top, sty, r, tint=0):
        o = obb(foot)
        if o is None: return
        c, a, b, ar = o
        if foot.interiors:
            v, i = extrude(keep_shape(foot, 2.5), z0, top, 3)
        elif foot.area / max(ar, 1) > 0.72 or foot.area < 350: v, i = extrude(Polygon(c), z0, top, 3)
        else:
            s = foot.simplify(2.5)
            if not s.is_valid or s.geom_type != 'Polygon': s = Polygon(c)
            v, i = extrude(Polygon(s.exterior), z0, top, 3)
        M.add(v, z0, sty, r, i, top, ox, on, tint); tall.append((v, z0, sty, r, i, top, foot.area, tint))
    def rec(x_0, n_0, x_1, n_1, z0, top, name):
        k = 0
        if name: k = names.setdefault(name, len(names) + 1)
        info.append([round((x_0 - ox) * 4), round((n_0 - on) * 4), round((x_1 - ox) * 4), round((n_1 - on) * 4), round(z0 * 4), round(top * 4), k])

    ks = BYT.get((tx, ty), [])
    for k in ks:
        hgt, fl, minh, rs, sub, cls, parts, name, _ = rows[k]; g = bg[k]; x, n = cent[k]
        if BAREA[k] < 12: continue
        if bridge_tower_building(g, hgt, x, n): continue
        bld_geoms.append(g)
        osm_h, osm_fl, osm_nm, osm_ty = None, None, '', ''
        if OTREE is not None:
            hits = OTREE.query(g, predicate='intersects')
            best_nm, best_ov = '', 0.0
            for j in hits:
                ov = osm_overlap(g, j)
                if ov <= 0: continue
                _, _, bt_, nm_, h_, fl_, _ = OB[j]
                if nm_ and ov > best_ov: best_nm, best_ov = nm_, ov
                if bt_ and bt_ != 'yes' and not osm_ty: osm_ty = bt_
                if h_ and (osm_h is None or h_ > osm_h): osm_h = h_
                if fl_ and (osm_fl is None or fl_ > osm_fl): osm_fl = fl_
            if best_nm: osm_nm = best_nm
        if not (name or osm_nm):
            osm_nm = venue_name(g)
        if not osm_nm and PTREE is not None:
            best = None
            for j in PTREE.query(g, predicate='intersects'):
                ov = g.intersection(PN[j][0]).area
                if ov <= 0: continue
                score = (1 if landmark(PN[j][1]) else 0, ov)
                if best is None or score > best[0]: best = (score, PN[j][1])
            if best: osm_nm = best[1]
        nm = name or osm_nm or ''
        bcls = cls or osm_ty or ''
        h = float(hgt) if (hgt and hgt > 2) else osm_h
        floors = fl or osm_fl
        if h is None and floors: h = float(floors) * 3.2 + 1.2
        hood = hood_at(x, n)
        if h is None:
            if re.search(r'windmill|lighthouse', nm, re.I): h = 21.0
            elif re.search(r'cathedral|church|abbey', nm + ' ' + bcls, re.I): h = 19.0
            elif re.search(r'castle', nm + ' ' + bcls, re.I): h = 16.0
            elif bcls in ('stadium', 'arena', 'grandstand'): h = 28.0
            elif bcls in ('hospital', 'university', 'college', 'hotel'): h = 14.0
            elif bcls in ('industrial', 'warehouse', 'retail', 'supermarket', 'commercial'): h = 7.5 if BAREA[k] < 1200 else 9.5
            elif hood in TOWNS and BAREA[k] > 260: h = 9.8
            elif BAREA[k] < 45: h = 3.4
            elif BAREA[k] < 240: h = 6.8 + rnd01(x, n) * 2.2
            else: h = 8.0
        venue = venue_hit(g, bcls)
        if venue:
            floor_h = 16.0 if bcls == 'grandstand' else 28.0
            large = BAREA[k] >= (2000 if bcls == 'grandstand' else 8000)
            if h is None or (large and h < floor_h): h = floor_h
        h = float(np.clip(h, 2.6, 120)); r = rnd01(x, n)
        lm = landmark(nm)
        for p in polys(g):
            c = shapely.get_coordinates(p); z0 = float(height(c[:, 0], c[:, 1]).min()); area = p.area
            sty_name, tint = lm if lm else (style(hood, h, area, bcls, sub or '', r), 0)
            sty = STY[sty_name]; o = obb(p)
            if o is None: continue
            rec(*p.bounds, z0, z0 + h, nm)
            pitched = (sty in (0, 1, 3) and area < 500 and o[3] and area / o[3] > 0.58 and 4.0 < h < 14.5 and o[2] > 3.8 and tint == 0)
            if pitched:
                rise = min(o[2] * .38, h * .38, 3.6) * (0.65 + r * .35); rise = min(rise, max(1.0, h - 2.6)); hip = 0.0 if r < .65 else min(.28, o[2] / o[1] * .38)
                ps = p.simplify(0.6)
                if area / o[3] > 0.82: v, t = gable(o[0], z0, z0 + h - rise, z0 + h, hip)
                else:
                    v, t = extrude(ps if ps.geom_type == 'Polygon' and ps.is_valid else p, z0, z0 + h - rise); v1, t1 = gable(o[0] * .86 + o[0].mean(0) * .14, z0, z0 + h - rise - .1, z0 + h, hip, 0); t = np.concatenate([t, t1 + len(v)]); v = np.concatenate([v, v1])
                B.add(v, z0, sty, r, t, z0 + h, ox, on, tint)
            else:
                ps = keep_shape(p, 0.35)
                v, t = extrude(ps, z0, z0 + h); B.add(v, z0, sty, r, t, z0 + h, ox, on, tint)
            emit_mid(p, z0, z0 + (h if sty else h * .9), sty, r, tint)
        if venue:
            sty_name, tint = lm if lm else ('modern', 0)
            sty = STY[sty_name]
            for pg, pn, ph, mh, pk in detail_parts(g, BAREA[k]):
                top_h = ph if ph and ph > 2 else (h + 6 if pk == 'roof' else h)
                base_h = mh if mh and mh > 0 else (h if pk == 'roof' else 0.0)
                if top_h <= base_h: top_h = base_h + 4
                for pp in polys(pg):
                    c = shapely.get_coordinates(pp); z0 = float(height(c[:, 0], c[:, 1]).min())
                    rec(*pp.bounds, z0 + base_h, z0 + top_h, pn or nm)
                    v, t = extrude(keep_shape(pp, 0.35), z0 + base_h, z0 + top_h); B.add(v, z0 + base_h, sty, r, t, z0 + top_h, ox, on, tint)
                    emit_mid(pp, z0 + base_h, z0 + top_h, sty, r, tint)

    out = None
    if B.n:
        nl = [''] * (len(names) + 1)
        for k, v in names.items(): nl[v] = k
        write(f'{OUT}/b/{tx}_{ty}.bin', {'names': nl}, {**B.secs(), 'info': np.clip(np.array(info), -32767, 32767).astype('i2')})
        if M.n: write(f'{OUT}/m/{tx}_{ty}.bin', {}, M.secs())
        out = (tx, ty, B.n, M.n)

    # ---- trees: OSM tree nodes + organic woodland/park canopy scatter
    pts_list = []
    for px, py, ph in OSM_TREES.get((tx, ty), []):
        pts_list.append((px - x0, py - n0, ph))
    canopy_hits = [k for k in ar_tree.query(bx, predicate='intersects') if AREAS[k][1] in CANOPY_DENSITY]
    if canopy_hits:
        kill = list(bld_geoms)
        kill += [shapely.intersection(ocean_parts[k], bx) for k in oc_tree.query(bx, predicate='intersects')]
        kill += [wt_geo[k] for k in wt_tree.query(bx, predicate='intersects')]
        kill += [ROADS[k][0].buffer(ROADS[k][3] / 2 + 2.5) for k in rd_tree.query(bx, predicate='intersects') if ROADS[k][1] <= 5]
        kill += [RUN[k][0].buffer(RUN[k][2] / 2 + 30) for k in rn_tree.query(bx, predicate='intersects')]
        kill += [RAILS[k][0].buffer(5) for k in rl_tree.query(bx, predicate='intersects')]
        kill += [AREAS[k][0] for k in ar_tree.query(bx, predicate='intersects') if AREAS[k][1] in ('aerodrome', 'pitch', 'apron', 'beach', 'parking')]
        T4 = Affine(4, 0, x0, 0, -4, n0 + TILE)
        bm = rasterize([(g, 1) for g in kill if not g.is_empty], out_shape=(250, 250), transform=T4, dtype='u1').astype(bool) if kill else np.zeros((250, 250), bool)
        rng = np.random.default_rng((tx + 500) * 1009 + ty + 500)
        for k in canopy_hits:
            poly, cls = AREAS[k]; step = CANOPY_DENSITY[cls]
            q = shapely.intersection(poly, bx)
            if q.is_empty or q.area < step * step * 0.4: continue
            shapely.prepare(q)
            bx0, bn0, bx1, bn1 = q.bounds
            xs = np.arange(bx0 + step * 0.5, bx1, step); ys = np.arange(bn0 + step * 0.5, bn1, step)
            if not len(xs) or not len(ys): continue
            gx_, gy_ = np.meshgrid(xs, ys); gx_, gy_ = gx_.ravel(), gy_.ravel()
            gx_ += rng.uniform(-step * 0.38, step * 0.38, len(gx_))
            gy_ += rng.uniform(-step * 0.38, step * 0.38, len(gy_))
            inside = shapely.contains_xy(q, gx_, gy_)
            gx_, gy_ = gx_[inside], gy_[inside]
            if not len(gx_): continue
            cc = np.clip(((gx_ - x0) / 4).astype(int), 0, 249)
            rr = np.clip(((n0 + TILE - gy_) / 4).astype(int), 0, 249)
            ok = ~bm[rr, cc]
            gx_, gy_ = gx_[ok], gy_[ok]
            for px, py in zip(gx_, gy_):
                th = (8.5 if cls == 'wood' else 6.5 if cls != 'scrub' else 4.2) + rng.uniform(0, 6.5 if cls == 'wood' else 4.0)
                pts_list.append((float(px - x0), float(py - n0), float(th)))
                if len(pts_list) >= 3200: break
            if len(pts_list) >= 3200: break

    pts = np.array(pts_list, 'f4') if pts_list else np.zeros((0, 3), 'f4')
    tr = np.zeros((len(pts), 4), 'i2')
    if len(pts):
        z = height(pts[:, 0] + x0, pts[:, 1] + n0)
        tr[:, 0] = np.clip(np.round((pts[:, 0] - 500) * Q), -32767, 32767)
        tr[:, 1] = np.clip(np.round(z * Q), -32767, 32767)
        tr[:, 2] = np.clip(np.round(-(pts[:, 1] - 500) * Q), -32767, 32767)
        tr[:, 3] = np.clip(np.round(pts[:, 2] * 10), 20, 350)
        tr = tr[np.random.default_rng((tx + 100) * 1000 + ty + 100).permutation(len(tr))]
    li = LIGHTS.get((tx, ty)); la = np.zeros((0, 4), 'i2')
    if li is not None and len(li):
        z = height(li[:, 0], li[:, 1]); la = np.zeros((len(li), 4), 'i2')
        la[:, 0] = np.clip(np.round((li[:, 0] - ox) * Q), -32767, 32767)
        la[:, 1] = np.clip(np.round(z * Q), -32767, 32767)
        la[:, 2] = np.clip(np.round(-(li[:, 1] - on) * Q), -32767, 32767)
    if len(tr) or len(la): write(f'{OUT}/t/{tx}_{ty}.bin', {}, {'t': tr if len(tr) else None, 'l': la if len(la) else None})
    keep = [t for t in tall if t[5] - t[1] > 10 or t[6] > 320]
    return (tx, ty, B.n, M.n, len(tr), len(la), keep)

def tile_ids(kind):
    d = f'{OUT}/{kind}'
    if not os.path.isdir(d): return []
    out = []
    for name in os.listdir(d):
        if not name.endswith('.bin.gz'): continue
        x, y = name[:-7].split('_'); out.append((int(x), int(y)))
    return out
def keep_path(tx, ty): return f'{OUT}/.keep/{tx}_{ty}.pkl'
def job_done(job):
    k, tx, ty = job
    if k == 'g': p = f'{OUT}/g/{tx}_{ty}.bin.gz'
    elif k == 'f': p = f'{OUT}/f/{tx}_{ty}.bin.gz'
    else: p = keep_path(tx, ty)
    return os.path.exists(p) and os.path.getsize(p) > 0
def in_chunk(tx, ty, n, i, far=False):
    if far:
        x0, y0 = math.floor(TX0 / 4), math.floor(TY0 / 4)
        return ((tx - x0) * 64 + (ty - y0)) % n == i
    return ((tx - TX0) * (TY1 - TY0 + 1) + (ty - TY0)) % n == i
def write_far(far, man, tot):
    for (tx, ty), items in far.items():
        B = BMesh(); ox, on = tx * 4000 + 2000, ty * 4000 + 2000
        for v, z0, sty, r, i, top, a, tint in items: B.add(v, z0, sty, r, i, top, ox, on, tint)
        if B.n: write(f'{OUT}/l/{tx}_{ty}.bin', {}, B.secs()); man['l'].append((tx, ty)); tot['lv'] += B.n
def write_meta(man):
    HG16 = np.round(HG * Q).astype('<i2')
    open(f'{OUT}/height.bin.gz', 'wb').write(gzip.compress(HG16.tobytes(), 6))
    places = [dict(n=n, k=k, x=round(x), y=round(y)) for x, y, k, n, pop in L['place'] if k in ('city', 'town', 'suburb', 'neighbourhood', 'village', 'hamlet', 'quarter', 'island', 'islet', 'locality', 'square')]
    poi = [dict(n=n, k=f'{k}={v}', x=round(x), y=round(y), a=round(a), w=1 if wd else 0) for x, y, k, v, n, wd, a, oid in L['poi'] if X0 < x < X1 and N0 < y < N1]
    hd = [dict(n=n, x=round(g.representative_point().x), y=round(g.representative_point().y), a=round(g.area), r=[[round(a), round(b)] for a, b in max(polys(g), key=lambda p: p.area).simplify(12).exterior.coords]) for n, g in HOODS]
    st = {}
    for g, c, m, w, br, ly, one, nl, name, link, _lit in ROADS:
        if name and c <= 5:
            p = g.interpolate(.5, normalized=True); k = (name, round(p.x / 2500), round(p.y / 2500))
            if k not in st or g.length > st[k][2]: st[k] = (round(p.x), round(p.y), g.length)
    json.dump(dict(lat0=LAT0, lon0=LON0, mLat=M_LAT, mLon=M_LON, tile=TILE, cell=CELL, gx0=GX0, gn0=GN0, gw=GW, gh=GH, mats=list(MAT), styles=list(STY), tiles=man, hoods=hd, built=time.strftime('%Y-%m-%d'), city=CITY_ID), open(f'{OUT}/meta.json', 'w'), separators=(',', ':'))
    json.dump(dict(places=places, poi=poi, streets=[[k[0], v[0], v[1]] for k, v in st.items()]), open(f'{OUT}/places.json', 'w'), separators=(',', ':'))

def run(job):
    k, tx, ty = job
    try:
        r = {'g': ground_tile, 'f': far_tile, 'b': building_tile}[k](tx, ty)
        if k == 'b' and isinstance(CHUNK, tuple):
            os.makedirs(f'{OUT}/.keep', exist_ok=True)
            pickle.dump([] if r is None else r[6], open(keep_path(tx, ty), 'wb'), protocol=4)
        return k, r
    except Exception: print('ERR', job, traceback.format_exc()[-900:], flush=True); return k, 'fail'

if __name__ == '__main__':
    man = {'g': [], 'f': [], 'b': [], 'm': [], 'l': [], 't': []}; far = collections.defaultdict(list); tot = collections.Counter(); bad = 0
    if CHUNK == 'finish':
        missing = [(tx, ty) for tx in range(TX0, TX1 + 1) for ty in range(TY0, TY1 + 1) if not (os.path.exists(keep_path(tx, ty)) and os.path.getsize(keep_path(tx, ty)) > 0)]
        if missing: raise SystemExit(f'bake finish missing {len(missing)} keep lists, first {missing[0]}')
        man['g'] = tile_ids('g'); man['f'] = tile_ids('f'); man['b'] = tile_ids('b'); man['m'] = tile_ids('m'); man['t'] = tile_ids('t')
        if not man['b']: raise SystemExit('bake produced no building vertices: check the Overture clip against geo.py')
        for tx in range(TX0, TX1 + 1):
            for ty in range(TY0, TY1 + 1):
                far[(math.floor(tx / 4), math.floor(ty / 4))] += pickle.load(open(keep_path(tx, ty), 'rb'))
        write_far(far, man, tot)
        write_meta(man)
        for name in os.listdir(f'{OUT}/.keep'): os.remove(f'{OUT}/.keep/{name}')
        os.rmdir(f'{OUT}/.keep')
        log('done', {k: len(v) for k, v in man.items()})
        raise SystemExit(0)
    jobs = []
    rng = [(tx, ty) for tx in range(TX0, TX1 + 1) for ty in range(TY0, TY1 + 1)]
    if ONLY == 'core': rng = [(x, y) for x, y in rng if -14 <= x <= 14 and -12 <= y <= 12]
    if isinstance(CHUNK, tuple):
        i, n = CHUNK
        rng = [(x, y) for x, y in rng if in_chunk(x, y, n, i)]
    jobs += [('b', *t) for t in rng] + [('g', *t) for t in rng]
    fr = sorted({(math.floor(x / 4), math.floor(y / 4)) for x, y in rng})
    if isinstance(CHUNK, tuple):
        i, n = CHUNK
        fr = [(x, y) for x, y in sorted({(math.floor(tx / 4), math.floor(ty / 4)) for tx in range(TX0, TX1 + 1) for ty in range(TY0, TY1 + 1)}) if in_chunk(x, y, n, i, far=True)]
    jobs += [('f', *t) for t in fr]
    if isinstance(CHUNK, tuple): jobs = [j for j in jobs if not job_done(j)]
    jobs.sort(key=lambda j: (abs(j[1]) + abs(j[2])) * (4 if j[0] == 'f' else 1))
    ncpu = int(os.environ['BAKE_NCPU']) if os.environ.get('BAKE_NCPU') else min(16, max(4, (os.cpu_count() or 8) - 1))
    log('jobs', len(jobs), 'ncpu', ncpu, 'only', ONLY or 'all')
    if jobs:
        with Pool(ncpu) as p:
            for c, (k, r) in enumerate(p.imap_unordered(run, jobs, chunksize=2)):
                if c % 500 == 0: log(c, '/', len(jobs), dict(tot))
                if r == 'fail': bad += 1; continue
                if r is None: continue
                if k == 'g': man['g'].append(r[:2]); tot['gbase'] += r[2]; tot['gover'] += r[3]
                elif k == 'f': man['f'].append(r[:2]); tot['fover'] += r[3]
                else:
                    tx, ty, bn, mn, tn, ln, keep = r; tot['bv'] += bn; tot['mv'] += mn; tot['trees'] += tn; tot['lamps'] += ln
                    if bn: man['b'].append((tx, ty))
                    if mn: man['m'].append((tx, ty))
                    if tn or ln: man['t'].append((tx, ty))
                    far[(math.floor(tx / 4), math.floor(ty / 4))] += keep
    # A skipped tile used to leave a hole in the city: ground stayed, buildings vanished, and the bake still succeeded.
    if bad: raise SystemExit(f'bake failed on {bad} tiles')
    if isinstance(CHUNK, tuple):
        i, n = CHUNK
        missing = [(tx, ty) for tx, ty in rng if not (os.path.exists(keep_path(tx, ty)) and os.path.getsize(keep_path(tx, ty)) > 0)]
        if missing: raise SystemExit(f'chunk {ONLY} missing {len(missing)} keep lists, first {missing[0]}')
        log('chunk done', ONLY, dict(tot), 'keep', len(os.listdir(f'{OUT}/.keep')) if os.path.isdir(f'{OUT}/.keep') else 0)
        raise SystemExit(0)
    write_far(far, man, tot)
    # A place always has buildings. Zero vertices means the Overture clip or the frame transform is
    # wrong, and an empty city ships silently otherwise.
    if not tot['bv']:
        raise SystemExit('bake produced no building vertices: check the Overture clip against geo.py')
    write_meta(man)
    log('done', dict(tot), {k: len(v) for k, v in man.items()})
