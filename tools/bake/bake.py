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
import features
from features import stadium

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
rd_tree = STRtree([r[0] for r in ROADS])
PROF = {}; DECK_LINK = set(); SPAN_KINDS = set(); SPAN_ROADS = []
def deck_z(g, tag, k, c):
    raise RuntimeError('deck_z is installed by features.prepare')
def span_mat(name):
    return MAT['bridge']
RAILS = [(row[0], row[1], row[2], row[3], row[5], row[6]) for row in L['rail'] if not row[3]]
rl_tree = STRtree([r[0] for r in RAILS])
RUN = [(g, k, (float(w) if w.replace('.', '').isdigit() else (45 if k == 'runway' else 22))) for g, k, r, w in L['runway']]
rn_tree = STRtree([r[0] for r in RUN])
log('roads', len(ROADS), 'rails', len(RAILS), 'runways', len(RUN))

WET = shapely.union_all([g for g in ocean_parts + wt_geo if not g.is_empty]) if (ocean_parts or wt_geo) else Polygon()
if not WET.is_empty: shapely.prepare(WET)
def wet_at(x, n):
    if WET.is_empty: return np.zeros(np.shape(x), bool)
    return shapely.contains_xy(WET, x, n)
def bridges_in(bx):
    for tag, tree in (('r', rd_tree), ('t', rl_tree)):
        for k in tree.query(bx, predicate='intersects'):
            if (tag, k) in PROF: return True
    return False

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
    features.emit_overlay(sys.modules[__name__], ov_, bx, cells, ct, height, seen_land)
    rk = [k for k in rd_tree.query(bx.buffer(20), predicate='intersects')]
    surf = sorted([k for k in rk if ('r', k) not in PROF], key=lambda k: (-ROADS[k][1], k))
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
                    if tag == 'r' and cl <= 1 and (ROADS[k][4] or k in DECK_LINK):
                        for side in (-1, 1):
                            rail = []
                            for j in range(len(c)):
                                d = c[min(j + 1, len(c) - 1)] - c[max(j - 1, 0)]; d = d / (np.hypot(*d) + 1e-9); o = np.array([-d[1], d[0]])
                                q = c[j] + o * side * (w * 0.5 + 0.35); rail.append([q[0], q[1], z[j] + 1.05])
                            beam(st, rail, 0.07, bmat)
    features.emit_ground(sys.modules[__name__], st, bx, x0, n0)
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
    features.emit_overlay(sys.modules[__name__], ov_, bx, cells, ct, height, land)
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
def oriented_rect(p):
    if p is None or p.is_empty: return None
    h = p.convex_hull
    if h.geom_type != 'Polygon' or h.area <= 1e-8: return None
    pts = np.asarray(h.exterior.coords)[:-1, :2]
    if len(pts) < 3: return None
    best = None
    for i in range(len(pts)):
        d = pts[(i + 1) % len(pts)] - pts[i]; ln = float(np.hypot(d[0], d[1]))
        if ln < 1e-9: continue
        u = d / ln; v = np.array([-u[1], u[0]]); pu, pv = pts @ u, pts @ v
        umin, umax, vmin, vmax = float(pu.min()), float(pu.max()), float(pv.min()), float(pv.max())
        area = (umax - umin) * (vmax - vmin)
        if best is None or area < best[0]:
            best = (area, np.array([u * umin + v * vmin, u * umax + v * vmin, u * umax + v * vmax, u * umin + v * vmax]))
    if best is None: return None
    return Polygon(best[1])
def obb(p):
    r = oriented_rect(p)
    if r is None: return None
    c = np.asarray(shapely.geometry.polygon.orient(r).exterior.coords)[:4, :2]; a, b = np.hypot(*(c[1] - c[0])), np.hypot(*(c[2] - c[1]))
    if a < b: c = np.roll(c, -1, axis=0); a, b = b, a
    return c, a, b, r.area
features.prepare(sys.modules[__name__])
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
            osm_nm = stadium.venue_name(g)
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
        is_roof = bcls == 'roof' or cls == 'roof' or osm_ty == 'roof'
        venue = stadium.venue_hit(g, bcls) and not is_roof
        if venue:
            floor_h = 16.0 if bcls == 'grandstand' else 28.0
            large = BAREA[k] >= (2000 if bcls == 'grandstand' else 8000)
            if h is None or (large and h < floor_h): h = floor_h
        base = float(minh) if (minh and float(minh) > 0) else 0.0
        host = stadium.roof_host(g) if is_roof else None
        if is_roof:
            if host and host[1] > 2 and base <= 0: base = host[1]
            elif base <= 0: base = max(0.0, float(h or 4) - 1.6)
            g = stadium.clip_roof(g, host[2] if host else None)
        h = float(np.clip(h if h is not None else base + 2.6, 2.6, 120))
        if h <= base: h = min(120.0, base + 1.6)
        r = rnd01(x, n)
        if features.skip_building(sys.modules[__name__], g, h, nm, x, n): continue
        bld_geoms.append(g)
        lm = landmark(nm)
        outdoor = venue and not stadium.indoor_venue(nm, bcls)
        for p in polys(g):
            if outdoor: p = stadium.open_bowl(p, nm, bcls)
            c = shapely.get_coordinates(p); z0 = float(height(c[:, 0], c[:, 1]).min()); area = p.area
            sty_name, tint = lm if lm else (style(hood, h, area, bcls, sub or '', r), 0)
            sty = STY[sty_name]; o = obb(p)
            if o is None: continue
            rec(*p.bounds, z0 + base, z0 + h, nm)
            pitched = (not is_roof and sty in (0, 1, 3) and area < 500 and o[3] and area / o[3] > 0.58 and 4.0 < h < 14.5 and o[2] > 3.8 and tint == 0 and base <= 0)
            if pitched:
                rise = min(o[2] * .38, h * .38, 3.6) * (0.65 + r * .35); rise = min(rise, max(1.0, h - 2.6)); hip = 0.0 if r < .65 else min(.28, o[2] / o[1] * .38)
                ps = p.simplify(0.6)
                if area / o[3] > 0.82: v, t = gable(o[0], z0, z0 + h - rise, z0 + h, hip)
                else:
                    v, t = extrude(ps if ps.geom_type == 'Polygon' and ps.is_valid else p, z0, z0 + h - rise); v1, t1 = gable(o[0] * .86 + o[0].mean(0) * .14, z0, z0 + h - rise - .1, z0 + h, hip, 0); t = np.concatenate([t, t1 + len(v)]); v = np.concatenate([v, v1])
                B.add(v, z0, sty, r, t, z0 + h, ox, on, tint)
            else:
                ps = keep_shape(p, 0.35)
                v, t = extrude(ps, z0 + base, z0 + h); B.add(v, z0 + base, sty, r, t, z0 + h, ox, on, tint)
            emit_mid(p, z0 + base, z0 + (h if sty else h * .9), sty, r, tint)
        if venue:
            sty_name, tint = lm if lm else ('modern', 0)
            sty = STY[sty_name]
            bowl = g
            if outdoor:
                punched = [stadium.open_bowl(p, nm, bcls) for p in polys(g)]
                if punched: bowl = shapely.union_all(punched)
            for pg, pn, ph, mh, pk in stadium.detail_parts(bowl, BAREA[k]):
                top_h = ph if ph and ph > 2 else (h + 6 if pk == 'roof' else h)
                base_h = mh if mh and mh > 0 else (h if pk == 'roof' else 0.0)
                if top_h <= base_h: top_h = base_h + 4
                for pp in polys(pg):
                    c = shapely.get_coordinates(pp); z0 = float(height(c[:, 0], c[:, 1]).min())
                    rec(*pp.bounds, z0 + base_h, z0 + top_h, pn or nm)
                    v, t = extrude(keep_shape(pp, 0.35), z0 + base_h, z0 + top_h); B.add(v, z0 + base_h, sty, r, t, z0 + top_h, ox, on, tint)
                    emit_mid(pp, z0 + base_h, z0 + top_h, sty, r, tint)

    features.emit_buildings(sys.modules[__name__], tx, ty, B, M, rec, tall, bld_geoms, ox, on)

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
def clip_half(poly, axis, bound, keep_ge):
    if len(poly) == 0: return []
    out = []; prev = poly[-1]; prev_in = prev[axis] >= bound if keep_ge else prev[axis] <= bound
    for cur in poly:
        cur_in = cur[axis] >= bound if keep_ge else cur[axis] <= bound
        if cur_in != prev_in:
            den = cur[axis] - prev[axis]
            t = 0.0 if abs(den) < 1e-12 else (bound - prev[axis]) / den
            out.append(prev + (cur - prev) * t)
        if cur_in: out.append(cur)
        prev, prev_in = cur, cur_in
    return out
def clip_far_tri(tri, xmin, nmin, xmax, nmax):
    poly = [tri[0], tri[1], tri[2]]
    poly = clip_half(poly, 0, xmin, True); poly = clip_half(poly, 0, xmax, False)
    poly = clip_half(poly, 1, nmin, True); poly = clip_half(poly, 1, nmax, False)
    clean = []
    for p in poly:
        if not clean or np.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-4 or abs(p[2] - clean[-1][2]) > 1e-3: clean.append(p)
    if len(clean) >= 2 and np.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) < 1e-4 and abs(clean[0][2] - clean[-1][2]) < 1e-3: clean.pop()
    return clean
def write_far(far, man, tot):
    # int16 at 1/16 m only reaches 2048 m from the tile centre. A building on a 4 km edge can stick out past that and clamp into a straight wall.
    split = collections.defaultdict(list)
    for items in far.values():
        for item in items:
            v = item[0]
            for ftx in range(math.floor(float(v[:, 0].min()) / 4000), math.floor(float(v[:, 0].max()) / 4000) + 1):
                for fty in range(math.floor(float(v[:, 1].min()) / 4000), math.floor(float(v[:, 1].max()) / 4000) + 1):
                    split[(ftx, fty)].append(item)
    for (tx, ty), items in split.items():
        B = BMesh(); ox, on = tx * 4000 + 2000, ty * 4000 + 2000
        xmin, nmin, xmax, nmax = tx * 4000, ty * 4000, tx * 4000 + 4000, ty * 4000 + 4000
        for v, z0, sty, r, i, top, a, tint in items:
            vv, ii = [], []
            for tri in np.asarray(i, 'i8').reshape(-1, 3):
                poly = clip_far_tri(v[tri], xmin, nmin, xmax, nmax)
                if len(poly) < 3: continue
                base = len(vv); vv.extend(poly)
                for k in range(1, len(poly) - 1): ii += [base, base + k, base + k + 1]
            if len(vv) >= 3: B.add(np.asarray(vv), z0, sty, r, ii, top, ox, on, tint)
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
