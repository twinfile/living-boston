"""Bake Greater Boston into quantized binary tiles for the renderer.

  web/public/city/
    meta.json                     frame constants, tile list, labels, places
    height.bin                    int16 (1/16 m) terrain grid
    g/{x}_{y}.bin                 ground, 1 km
    f/{x}_{y}.bin                 ground, 4 km far LOD
    b/{x}_{y}.bin  m/  l/         buildings: full, mid, far (4 km)
    t/{x}_{y}.bin                 trees + street lights
"""
import sys, os, json, struct, pickle, gzip, math, time, collections, traceback, re
import numpy as np, shapely, mapbox_earcut as earcut
from shapely.geometry import box, Polygon, LineString
from shapely import STRtree
from scipy import ndimage
from rasterio.features import rasterize
from rasterio.transform import Affine
from multiprocessing import Pool
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from geo import *

GEO, OUT = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3] if len(sys.argv) > 3 else ''
Q = 16.0
for d in 'gfbmlt': os.makedirs(f'{OUT}/{d}', exist_ok=True)
MAT = {k: i for i, k in enumerate(['land', 'park', 'wood', 'grass', 'pitch', 'cemetery', 'golf', 'beach', 'wetland', 'rock', 'residential', 'commercial', 'industrial', 'campus', 'railyard', 'construction', 'parking', 'plaza', 'aerodrome', 'apron', 'pier', 'seawall', 'track', 'playground', 'scrub', 'reserve', 'pool', 'sidewalk', 'footpath', 'service', 'street', 'avenue', 'highway', 'runway', 'taxiway', 'rail', 'breakwater', 'water', 'deckside', 'busway', 'concourse'])}
t0 = time.time()
def log(*a): print(f'[{time.time() - t0:6.1f}]', *a, flush=True)

# ------------------------------------------------------------------ inputs
L = pickle.load(open(GEO + '/osm/layers.pkl', 'rb'))
import duckdb
con = duckdb.connect()
ov = con.execute(f"select subtype, class, name, is_salt, wkb from '{GEO}/overture/water.parquet' where subtype not in ('physical','human_made')").fetchall()
ocean = [to_local(shapely.from_wkb(bytes(r[4]))) for r in ov if r[0] == 'ocean']
ocean = [g if g.is_valid else g.buffer(0) for g in ocean]
inland = [(g, n) for g, w, n, s, td in L['water'] if g.area > 250 and w not in ('wastewater',)]
big_ocean = shapely.union_all(ocean)
shapely.prepare(big_ocean)
piers = [g for g, k, fl in L['pier'] if fl != 'yes' and g.area > 30]
log('water', len(ocean), len(inland), 'piers', len(piers))

# height grid: smooth DTM, water filled from nearest shore
dtm = np.load(GEO + '/ras/dtm10f.npy'); H10, W10 = dtm.shape; N_END = (TY1 + 1) * TILE
T10 = Affine(10, 0, GX0, 0, -10, N_END)
wet = rasterize([(g, 1) for g in ocean + [g for g, _ in inland] if not g.is_empty], out_shape=dtm.shape, transform=T10, dtype='u1', all_touched=True).astype(bool)
pier_r = rasterize([(g, 1) for g in piers], out_shape=dtm.shape, transform=T10, dtype='u1').astype(bool) if piers else np.zeros_like(wet)
wet &= ~pier_r
dtm[pier_r & (dtm < 2.2)] = 2.6
idx = ndimage.distance_transform_edt(wet, return_distances=False, return_indices=True)
land10 = dtm[idx[0], idx[1]]
land10 = ndimage.gaussian_filter(land10, 0.9)
land10 = np.maximum(land10, 1.15)
gx = GX0 + np.arange(GW) * CELL; gn = GN0 + np.arange(GH) * CELL
HG = ndimage.map_coordinates(land10, np.meshgrid((N_END - gn) / 10 - .5, (gx - GX0) / 10 - .5, indexing='ij'), order=1, mode='nearest').astype('f4')  # [row=north, col=east]
HG = np.round(HG * Q) / Q
LOWG = ndimage.minimum_filter(ndimage.gaussian_filter(HG, 1), 13); LOWG = ndimage.gaussian_filter(LOWG, 4)
log('height grid', HG.shape, HG.min(), HG.max())
def bil(G, x, n):
    fx = np.clip((np.asarray(x) - GX0) / CELL, 0, GW - 1.001); fn = np.clip((np.asarray(n) - GN0) / CELL, 0, GH - 1.001)
    i, j = fx.astype(int), fn.astype(int); a, b = fx - i, fn - j
    return (G[j, i] * (1 - a) + G[j, i + 1] * a) * (1 - b) + (G[j + 1, i] * (1 - a) + G[j + 1, i + 1] * a) * b
def height(x, n): return bil(HG, x, n)
HAG = np.load(GEO + '/ras/hag2.npy', mmap_mode='r')
def hag_at(x, n):
    c = np.clip(((np.asarray(x) - GX0) / 2).astype(int), 0, HAG.shape[1] - 1); r = np.clip(((N_END - np.asarray(n)) / 2).astype(int), 0, HAG.shape[0] - 1)
    v = HAG[r, c].astype('f4') / 10; return np.where(v > 6000, np.nan, v)

# water levels
def water_level(g):
    b = shapely.get_coordinates(g.exterior if g.geom_type == 'Polygon' else g.geoms[0].exterior); h = height(b[:, 0], b[:, 1]) if len(b) else np.array([2.])
    p10, p60 = np.percentile(h, [8, 60]); return float(p10), float(p60)
W_ITEMS = []
for g, n in inland:
    for p in shapely.get_parts(g):
        lo, hi = water_level(p); tidal = False
        if lo < 2.2 and p.area > 3000 and p.distance(big_ocean) < 12: tidal = p.intersection(big_ocean.buffer(12) if False else p.buffer(0)).area > 0 and p.buffer(8).intersection(big_ocean).area > 20
        lvl = None if (hi - lo > 5 and p.area > 60000) else lo - 0.5
        W_ITEMS.append((p, lvl, tidal, n))
names = [w[3] for w in W_ITEMS if w[2]]; log('tidal inland polys', len(names), [x for x in names if x][:20])
# the dammed Charles and Mystic basins are never tidal
def fresh(n): return any(k in (n or '') for k in ('Charles River', 'Mystic Lake', 'Muddy River', 'Pond', 'Reservoir', 'Leverett'))
W_ITEMS = [(p, (0.75 if n == 'Charles River' and (lvl is not None or True) and height(*p.representative_point().coords[0]) < 6 else lvl), tidal and not fresh(n), n) for p, lvl, tidal, n in W_ITEMS]
wt_geo = [w[0] for w in W_ITEMS]
ocean_parts = [p for g in ocean for p in shapely.get_parts(g)]
wt_tree, oc_tree, pier_tree = STRtree(wt_geo), STRtree(ocean_parts), STRtree(piers)
area_order = ['residential', 'commercial', 'industrial', 'campus', 'aerodrome', 'railyard', 'cemetery', 'reserve', 'park', 'golf', 'wetland', 'wood', 'scrub', 'grass', 'beach', 'rock', 'construction', 'parking', 'apron', 'plaza', 'track', 'pitch', 'playground', 'pool']
AREAS = sorted([(p, c) for g, c, n, s in L['area'] for p in shapely.get_parts(g) if p.geom_type == 'Polygon' and p.area > 20], key=lambda a: (area_order.index(a[1]), -a[0].area))
ar_tree = STRtree([a[0] for a in AREAS])
log('areas', len(AREAS))

# ------------------------------------------------------------------ roads
WIDTH = {0: 3.7, 1: 3.6, 2: 3.5, 3: 3.4, 4: 3.4, 5: 3.2, 6: 3.0, 7: 3.0, 8: 2.0, 9: 2.4}
DEFL = {0: 3, 1: 2, 2: 3, 3: 2, 4: 2, 5: 2, 6: 1, 7: 2, 8: 1, 9: 1}
def lanes(s, d):
    try: return max(1, min(8, int(float(s.split(';')[0]))))
    except Exception: return d
ROADS = []
for row in L['road']:
    g, c, link, br, tn, ly, name, ln, ow, svc, ref, sw, hw, ms, _tl = row[:15]
    if tn: continue
    one = ow in ('yes', '1', '-1')
    d = 1 if link else (DEFL[c] if (not one or c in (0,)) else max(1, DEFL[c] - (1 if c > 3 else 0)))
    n = lanes(ln, d); w = n * WIDTH[c]
    if c == 5: w = max(w, 5.0 if one else 7.2) ; w += 1.8 if not one else 2.2
    if c in (2, 3, 4) and not link: w += 1.5
    if c == 0 or c == 1: w += 2.2
    if c == 6: w = 3.2 if svc in ('driveway', 'parking_aisle', 'alley', 'drive-through') else 4.4
    if c == 8: w = 2.4 if hw in ('cycleway',) else 1.8
    if c == 7: w = 5
    mat = {0: 'highway', 1: 'highway', 2: 'avenue', 3: 'avenue', 4: 'street', 5: 'street', 6: 'service', 7: 'plaza', 8: 'footpath', 9: 'footpath'}[c]
    if hw == 'busway': mat = 'busway'
    try: lyr = int(float(ly))
    except Exception: lyr = 0
    if hw == 'footway' and g.length < 4: continue
    ROADS.append((g, c, MAT[mat], w, br, lyr, one, n, name, link))
rd_tree = STRtree([r[0] for r in ROADS])
RAILS = [(g, k, br, tn, n, s) for g, k, br, tn, ly, n, s, u in L['rail'] if not tn]
rl_tree = STRtree([r[0] for r in RAILS])
RUN = [(g, k, (float(w) if w.replace('.', '').isdigit() else (45 if k == 'runway' else 22))) for g, k, r, w in L['runway']]
rn_tree = STRtree([r[0] for r in RUN])
log('roads', len(ROADS), 'rails', len(RAILS))

# bridge deck profiles: LiDAR first returns over decks, median filtered, tied to neighbours
def profile(g, br):
    ll = g.length; m = max(2, int(math.ceil(ll / 8)) + 1); s = np.linspace(0, ll, m)
    p = shapely.get_coordinates(shapely.line_interpolate_point(g, s)); z = height(p[:, 0], p[:, 1])
    if not br: return s, p, z
    d = (p[min(1, m - 1)] - p[0]) if m < 3 else np.gradient(p, axis=0); d = np.broadcast_to(d, p.shape); nn = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    o = np.column_stack([-d[:, 1], d[:, 0]]) / nn
    S = np.stack([hag_at(p[:, 0] + o[:, 0] * k, p[:, 1] + o[:, 1] * k) for k in (-3, -1.5, 0, 1.5, 3)])
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore')
        h = np.nanmedian(S, axis=0)
    h = np.where(np.isfinite(h), h, np.nan)
    if np.isfinite(h).sum() == 0: h[:] = 0
    else:
        bad = ~np.isfinite(h); h[bad] = np.interp(s[bad], s[~bad], h[~bad])
    h = ndimage.median_filter(h, size=9, mode='nearest') if m > 4 else np.full(m, np.median(h))
    h = np.clip(h, 0, 62)
    return s, p, z + h
NODES = collections.defaultdict(list)
BR = [i for i, r in enumerate(ROADS) if r[4]]
BRR = [i for i, r in enumerate(RAILS) if r[2]]
PROF = {}
def key(c): return (round(c[0] * 4), round(c[1] * 4))
for tag, idxs, arr in (('r', BR, ROADS), ('t', BRR, RAILS)):
    for i in idxs:
        s, p, z = profile(arr[i][0], True); PROF[(tag, i)] = [s, p, z]
        NODES[key(p[0])].append((tag, i, 0)); NODES[key(p[-1])].append((tag, i, -1))
# reconcile heights at shared nodes; where a bridge meets the ground, meet the ground
ground_nodes = set()
for r in ROADS:
    if not r[4]:
        for c in (r[0].coords[0], r[0].coords[-1]): ground_nodes.add(key(c))
for r in RAILS:
    if not r[2]:
        for c in (r[0].coords[0], r[0].coords[-1]): ground_nodes.add(key(c))
NH = {}
for k, ends in NODES.items():
    zs = [PROF[(t, i)][2][e] for t, i, e in ends]; x, n = k[0] / 4, k[1] / 4; zg = float(height(x, n))
    NH[k] = zg if (k in ground_nodes) else float(np.median(zs))
for (t, i), (s, p, z) in PROF.items():
    a, b = NH[key(p[0])], NH[key(p[-1])]; LN = max(s[-1], 1e-6)
    da, db = a - z[0], b - z[-1]; R = min(LN / 2, 90)
    z = z + da * np.clip(1 - s / R, 0, 1) + db * np.clip(1 - (LN - s) / R, 0, 1)
    if len(z) > 5: z = ndimage.gaussian_filter1d(z, 1.6, mode='nearest'); z[0], z[-1] = a, b
    if len(z) <= 5: z = np.interp(s, [0, LN], [a, b]) if LN < 40 else z
    PROF[(t, i)][2] = z
log('bridges', len(BR), len(BRR))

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
    """secs: name -> ndarray. 4-byte aligned."""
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
    """Triangulate polygon g over terrain cells."""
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
                # earcut may emit either winding; force CCW seen from above
                A = v[t]; cr = (A[:, 1, 0] - A[:, 0, 0]) * (A[:, 2, 1] - A[:, 0, 1]) - (A[:, 1, 1] - A[:, 0, 1]) * (A[:, 2, 0] - A[:, 0, 0])
                t = np.where((cr < 0)[:, None], t[:, ::-1], t)
                mesh.add(np.column_stack([v, hf(v[:, 0], v[:, 1]), np.zeros(len(v))]), np.tile([mat, 128, 0, rnd], (len(v), 1)), t)
def densify(c, step):
    d = np.hypot(*np.diff(c, axis=0).T); n = np.maximum(1, np.ceil(d / step).astype(int)); out = [c[0]]
    for k in range(len(d)):
        for j in range(1, n[k] + 1): out.append(c[k] + (c[k + 1] - c[k]) * (j / n[k]))
    return np.asarray(out)
def ribbon(mesh, c, w, mat, z, info=0, cap=True, along0=0.0, skirt=0.0, skmat=None):
    """c: (k,2) centreline, z: (k,) heights. across stored 0..255, along in 1/4 m."""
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
    """Vertical faces along every shore edge that is not a tile edge."""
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
def coarse(g):  # height function for the far LOD, sampled on 125 m nodes so neighbours agree
    return lambda x, n: height(x, n)

def ground_tile(tx, ty):
    x0, n0 = tx * TILE, ty * TILE; bx = box(x0, n0, x0 + TILE, n0 + TILE)
    if not bx.intersects(LIMIT): return None
    land, oc, inl, wt, pr = land_water(bx)
    hasland = not land.is_empty and land.area > 1 or pr.area > 1
    if not hasland and inl.area < 1: return None
    cells = grid_cells(x0, n0, TILE, 32); ct = STRtree(cells)
    base, ov_, st, wa = Mesh(), Mesh(), Mesh(), Mesh()
    drape(base, land, cells, ct, MAT['land'], height)
    skirt_edges(base, land, bx, height, 7, MAT['seawall'])
    po = pr.difference(land).buffer(0)
    pz = lambda x, n: np.maximum(height(x, n), 2.5)
    if not po.is_empty: drape(base, po, cells, ct, MAT['pier'], pz); skirt_edges(base, po, bx, pz, 1.6, MAT['pier'])
    for q, k in wt:
        lvl = W_ITEMS[k][1]; hf = (lambda x, n, l=lvl: np.full(np.shape(x), l)) if lvl is not None else (lambda x, n: np.maximum(bil(LOWG, x, n) - 0.4, 0.75))
        drape(wa, q.buffer(0), cells, ct, MAT['water'], hf)
    # overlays, painter's order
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
            c = densify(shapely.get_coordinates(p)[:, :2], 24); s0 = float(shapely.line_locate_point(g, shapely.points(c[0])));  yield c, s0
    P = {k: list(pieces(k)) for k in surf}
    for k in surf:   # sidewalk casings under everything
        _, cl, mat, w, _, _, one, nl, _, link = ROADS[k]
        if cl in (2, 3, 4, 5) and not link:
            for c, s0 in P[k]: ribbon(ov_, c, w + (4.4 if cl < 5 else 3.4), MAT['sidewalk'], height(c[:, 0], c[:, 1]))
    for k in surf:
        _, cl, mat, w, _, _, one, nl, _, link = ROADS[k]; info = min(nl, 15) | (16 if one else 0) | (32 if link else 0)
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
    # elevated structures, assigned to the tile containing their midpoint
    for tag, arr, tree in (('r', ROADS, rd_tree), ('t', RAILS, rl_tree)):
        for k in tree.query(bx, predicate='intersects'):
            if (tag, k) not in PROF: continue
            s, p, z = PROF[(tag, k)]; m = p[len(p) // 2]
            if not (x0 <= m[0] < x0 + TILE and n0 <= m[1] < n0 + TILE): continue
            if tag == 'r': w, mat, info = ROADS[k][3], ROADS[k][2], min(ROADS[k][7], 15) | (16 if ROADS[k][6] else 0); cl = ROADS[k][1]
            else: w, mat, info, cl = 3.6, MAT['rail'], 0, 2
            sw_ = cl in (2, 3, 4, 5) and tag == 'r'
            ribbon(st, p, w + (3.0 if sw_ else 0.8), MAT['sidewalk'] if sw_ else MAT['deckside'], z - 0.06, cap=False, skirt=1.3 if cl < 6 else 0.5, skmat=MAT['deckside'] if cl < 6 else None)
            ribbon(st, p, w, mat, z + 0.05, info, cap=False)
            zg = height(p[:, 0], p[:, 1]); up = z - zg
            if cl < 6 or tag == 't':
                for j in range(3, len(p) - 3, 4 if cl > 1 else 5):
                    if up[j] > 4.5 and up[j] < 30:
                        d = p[j + 1] - p[j - 1]; d = d / (np.hypot(*d) + 1e-9); o = np.array([-d[1], d[0]])
                        for off in ([0] if w < 9 else [-w * .3, w * .3]):
                            q = p[j] + o * off; r = 0.8; V = []
                            for sx, sn in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                                e = q + d * r * sx + o * r * sn; V += [[e[0], e[1], zg[j] - 5, 0], [e[0], e[1], z[j] - 1.0, 0]]
                            I = []
                            for f in range(4): a_, b_ = f * 2, ((f + 1) % 4) * 2; I += [a_, b_, a_ + 1, b_, b_ + 1, a_ + 1]
                            st.add(np.array(V), np.tile([MAT['deckside'], 128, 0, 0], (8, 1)), I)
    S_ = {**secs('b', base, x0 + 500, n0 + 500), **secs('o', ov_, x0 + 500, n0 + 500), **secs('s', st, x0 + 500, n0 + 500), **secs('w', wa, x0 + 500, n0 + 500)}
    if not S_: return None
    write(f'{OUT}/g/{tx}_{ty}.bin', {}, S_)
    return (tx, ty, base.n, ov_.n, st.n)

def far_tile(tx, ty):
    SZ = 4000; x0, n0 = tx * SZ, ty * SZ; bx = box(x0, n0, x0 + SZ, n0 + SZ)
    if not bx.intersects(LIMIT): return None
    bx = bx.intersection(LIMIT)
    land, oc, inl, wt, pr = land_water(bx, 6)
    if land.is_empty and inl.is_empty: return None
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
        g, cl, mat, w, br, ly, one, nl, _, link = ROADS[k]
        if cl > 5: continue
        for p in clip_lines(g.simplify(4), bx):
            c = densify(shapely.get_coordinates(p)[:, :2], 125); z = height(c[:, 0], c[:, 1])
            if ('r', k) in PROF: s, pp, zz = PROF[('r', k)]; z = np.maximum(z, np.interp([shapely.line_locate_point(g, shapely.points(q)) for q in c], s, zz))
            ribbon(ov_, c, w + (2.5 if cl < 5 else 1.0), mat, z, min(nl, 15) | (16 if one else 0), cap=False)
    for k in rl_tree.query(bx, predicate='intersects'):
        if RAILS[k][0].length < 40 or RAILS[k][5]: continue
        for p in clip_lines(RAILS[k][0].simplify(4), bx): c = densify(shapely.get_coordinates(p)[:, :2], 125); ribbon(ov_, c, 4, MAT['rail'], height(c[:, 0], c[:, 1]), 0, cap=False)
    for k in rn_tree.query(bx, predicate='intersects'):
        g, kd, w = RUN[k]
        for p in clip_lines(g, bx): c = densify(shapely.get_coordinates(p)[:, :2], 125); ribbon(ov_, c, w, MAT[kd], height(c[:, 0], c[:, 1]), 0, cap=False)
    S_ = {**secs('b', base, x0 + 2000, n0 + 2000), **secs('o', ov_, x0 + 2000, n0 + 2000), **secs('w', wa, x0 + 2000, n0 + 2000)}
    # int16/16 covers ±2047 m; the 4 km tile spans ±2000
    if not S_: return None
    write(f'{OUT}/f/{tx}_{ty}.bin', {}, S_)
    return (tx, ty, base.n, ov_.n)

# ------------------------------------------------------------------ buildings
LIMIT = box(X0, N0, X1, N1)
STY = {k: i for i, k in enumerate(['wood', 'brick', 'brownstone', 'stone', 'concrete', 'glass', 'industrial', 'civic', 'structure', 'modern'])}
hoods = json.load(open(GEO + '/misc/hoods.geojson'))
HOODS = []
for f in hoods['features']:
    g = to_local(shapely.geometry.shape(f['geometry'])); g = g if g.is_valid else g.buffer(0); HOODS.append((f['properties'].get('name') or f['properties'].get('Name') or f['properties'].get('neighborhood') or '?', g))
HTREE = STRtree([g for _, g in HOODS]); BOSTON = shapely.union_all([g for _, g in HOODS]); shapely.prepare(BOSTON)
BRICK = {'Back Bay', 'South End', 'Beacon Hill', 'North End', 'Charlestown', 'Bay Village', 'Leather District', 'Chinatown', 'Fenway', 'Longwood', 'Mission Hill', 'West End'}
I3S = pickle.load(open(GEO + '/i3s_tiles.pkl', 'rb'))
camb = json.load(open(GEO + '/misc/cambridge_buildings.geojson'))
CB = []
for f in camb['features']:
    p = f['properties']
    if f['geometry'] and p.get('TOP_GL') and p['TOP_GL'] > 1.5:
        g = to_local(shapely.geometry.shape(f['geometry'])); CB.append((g if g.is_valid else g.buffer(0), float(p['TOP_GL'])))
CTREE = STRtree([c[0].representative_point() for c in CB])
rows = con.execute(f"select height, num_floors, min_height, roof_shape, subtype, class, has_parts, name, wkb from '{GEO}/overture/building.parquet'").fetchall()
bg = shapely.from_wkb([bytes(r[8]) for r in rows]); bg = shapely.transform(bg, lambda c: np.column_stack(fwd(c[:, 0], c[:, 1])))
cent = shapely.get_coordinates(shapely.centroid(bg)); bt = np.floor(cent / TILE).astype(int); BYT = collections.defaultdict(list)
for k, (a, b) in enumerate(bt): BYT[(int(a), int(b))].append(k)
BAREA = shapely.area(bg)
NB = [(g.representative_point(), n, b, g.area) for g, n, b, h, wd in L['named_building']]; NBT = STRtree([x[0] for x in NB])
log('overture buildings', len(rows), 'cambridge', len(CB), 'hoods', len(HOODS))
DEF_NAME = set(['', '<Null>', 'None'])
def hood_at(x, n):
    r = HTREE.query(shapely.points(x, n), predicate='within'); return HOODS[r[0]][0] if len(r) else ''
def style(hood, h, area, cls, sub, rnd):
    if cls in ('industrial', 'warehouse', 'factory', 'hangar') or sub == 'industrial': return 'industrial'
    if cls in ('church', 'cathedral', 'chapel', 'civic', 'government', 'library', 'museum', 'courthouse', 'university', 'college', 'school', 'hospital') or sub in ('civic', 'religious', 'education', 'medical'):
        return 'glass' if h > 60 and rnd < .4 else ('brick' if rnd < .5 else 'civic')
    if h > 70: return 'glass' if rnd < .62 else ('concrete' if rnd < .8 else 'stone')
    if h > 28: return 'brick' if (hood in BRICK and rnd < .55) else ('modern' if rnd < .45 else 'concrete' if rnd < .65 else 'brick' if rnd < .85 else 'glass')
    if hood in ('South Boston Waterfront',): return 'modern' if rnd < .6 else 'glass' if rnd < .8 else 'brick'
    if hood in BRICK: return 'brownstone' if (hood in ('Back Bay', 'South End') and rnd < .35) else ('brick' if rnd < .93 else 'stone')
    if hood == 'Downtown': return 'stone' if rnd < .45 else 'brick' if rnd < .8 else 'concrete'
    if h < 14.5 and area < 420: return 'wood' if rnd < .9 else 'brick'
    if area > 1800 and h < 13: return 'industrial' if rnd < .6 else 'brick'
    return 'brick' if rnd < .62 else 'concrete' if rnd < .82 else 'modern'
# Named landmarks in the City's model get the material they are known for. (pattern, style, tint)
# tints, read by the building shader: 1 gilded dome · 2 mirror glass · 3 white steeple · 5 ballpark green · 6 lit sign · 9 white structure
LANDMARKS = [(re.compile(p, re.I), sty, tint) for p, sty, tint in [
    (r'john hancock tower', 'glass', 2), (r'^1 dalton|millennium tower|115 winthrop square', 'glass', 0), (r'prudential redevelopment', 'modern', 0),
    (r'^state house$', 'brick', 1), (r'old north church|park street church', 'brick', 3), (r'custom house$|^60 state st|^1 lincoln st|^100 federal st|boston public library|quincy market|christian science church|south station|museum of fine arts', 'stone', 0),
    (r'trinity church|old south church', 'brownstone', 0), (r'faneuil hall|old state house|symphony hall|rowes wharf|old south meeting house|old city hall', 'brick', 0),
    (r'^city hall$|john f\. kennedy building|^28 state st', 'concrete', 0), (r'fenway park', 'industrial', 5), (r'citgo sign', 'modern', 6), (r'zakim', 'structure', 9)]]
def landmark(nm):
    for rx, sty, tint in LANDMARKS:
        if rx.search(nm or ''): return sty, tint
    return None
def cluster(v, f, g):
    """Vertex-cluster simplification: keeps silhouettes and setbacks at a fraction of the triangles."""
    key = np.round(v / g).astype('i8'); u, inv_ = np.unique(key, axis=0, return_inverse=True); inv_ = inv_.reshape(-1); cnt = np.bincount(inv_, minlength=len(u)).astype('f8')
    nv = np.column_stack([np.bincount(inv_, weights=v[:, k], minlength=len(u)) / cnt for k in range(3)]); nv[:, 2] = np.where(np.bincount(inv_, weights=(v[:, 2] <= v[:, 2].min() + .01), minlength=len(u)) > 0, v[:, 2].min(), nv[:, 2])
    f2 = inv_[f]; ok = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2]); f2 = f2[ok]
    if len(f2) < 4 or len(f2) > .9 * len(f): return v, f
    _, ui = np.unique(np.sort(f2, axis=1), axis=0, return_index=True); return nv, f2[np.sort(ui)].astype('i4')
def rnd01(x, n): return (math.sin(x * 12.9898 + n * 78.233) * 43758.5453) % 1.0
class BMesh:
    def __init__(s): s.p = []; s.a = []; s.i = []; s.n = 0; s.info = []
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
def gable(c, z0, eave, ridge, hip, below=4.0):
    m1, m2 = (c[1] + c[2]) / 2, (c[3] + c[0]) / 2; d = m2 - m1; m1, m2 = m1 + d * hip, m2 - d * hip
    V = np.array([[*q, z0 - below] for q in c] + [[*q, eave] for q in c] + [[*m1, ridge], [*m2, ridge]])
    I = []
    for k in range(4): j = (k + 1) % 4; I += [k, j, 4 + k, j, 4 + j, 4 + k]
    I += [4, 5, 8, 4, 8, 9, 6, 7, 9, 6, 9, 8, 5, 6, 8, 7, 4, 9]
    return V, np.array(I)
def building_tile(tx, ty):
    x0, n0 = tx * TILE, ty * TILE; ox, on = x0 + 500, n0 + 500; B, M = BMesh(), BMesh(); names = {}; info = []; tall = []
    mask = np.zeros((520, 520), bool); T = Affine(2, 0, x0 - 20, 0, -2, n0 + TILE + 20)
    def emit_mid(foot, z0, top, sty, r, tint=0):
        o = obb(foot)
        if o is None: return
        c, a, b, ar = o
        if foot.area / max(ar, 1) > 0.72 or foot.area < 350: v, i = extrude(Polygon(c), z0, top, 3)
        else:
            s = foot.simplify(2.5)
            if not s.is_valid or s.geom_type != 'Polygon': s = Polygon(c)
            v, i = extrude(Polygon(s.exterior), z0, top, 3)
        M.add(v, z0, sty, r, i, top, ox, on, tint); tall.append((v, z0, sty, r, i, top, foot.area, tint))
    def rec(x_0, n_0, x_1, n_1, z0, top, name):
        k = 0
        if name: k = names.setdefault(name, len(names) + 1)
        info.append([round((x_0 - ox) * 4), round((n_0 - on) * 4), round((x_1 - ox) * 4), round((n_1 - on) * 4), round(z0 * 4), round(top * 4), k])
    # official model first
    for nm, ty_, v, f in I3S.get((tx, ty), []):
        lo, hi = v.min(0), v.max(0); cx, cn = (lo[:2] + hi[:2]) / 2; z0, top = float(lo[2]), float(hi[2]); r = rnd01(cx, cn); struct_ = ty_ != 'Building'
        tri = v[f][:, :, :2]; c = ((tri - [x0 - 20, n0 - 20]) / 2)
        area2 = 0.5 * np.abs((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0])); ok = area2 > 2
        feet = shapely.polygons(tri[ok]) if ok.any() else []
        if len(feet): rasterize([(g, 1) for g in feet], out=(tmp := np.zeros((520, 520), 'u1')), transform=T, all_touched=False); mask[:] |= tmp.astype(bool)
        fa = float(min(area2.sum(), (hi[0] - lo[0]) * (hi[1] - lo[1])))
        sty = 'structure' if struct_ else style(hood_at(cx, cn), top - z0, fa, '', '', r); lm = landmark(nm); tint = 0
        if lm: sty, tint = lm
        # sink the base so nothing floats on the smoothed terrain
        v2 = v.copy(); b = v2[:, 2] < z0 + 0.35
        if not struct_: v2[b, 2] -= 4.0
        base = z0 if not struct_ else min(z0, float(height(cx, cn)))
        if np.abs(v2[:, :2] - [ox, on]).max() > 2040: continue
        B.add(v2, base, STY[sty], r, f, top, ox, on, tint); nm = '' if nm in DEF_NAME else nm
        rec(lo[0], lo[1], hi[0], hi[1], z0, top, '' if nm.isupper() and len(nm) < 3 else nm.replace('-', ' ') if struct_ else nm)
        if struct_: M.add(v2, base, STY[sty], r, f, top, ox, on, tint); tall.append((v2, base, STY[sty], r, f, top, 1e6, tint)); continue
        if top - z0 > 2.5 and fa > 20:
            if top - z0 > 26 or fa > 2200 or (len(f) > 300 and top - z0 > 14) or tint:
                # anything that shapes the skyline keeps its real form at every distance
                vs, fs_ = cluster(v2, f, 1.1 if top - z0 > 60 else 1.5) if len(f) > 120 else (v2, f)
                M.add(vs, base, STY[sty], r, fs_, top, ox, on, tint); tall.append((vs, base, STY[sty], r, fs_, top, fa, tint))
            else:
                foot = shapely.convex_hull(shapely.multipoints(v[:, :2]))
                if foot is not None and foot.geom_type == 'Polygon' and foot.area > 5: emit_mid(foot, z0, z0 + (top - z0) * .94, STY[sty], r, tint)
    ks = BYT.get((tx, ty), [])
    if ks:
        gs = [bg[k] for k in ks]; lab = rasterize([(g, i + 1) for i, g in enumerate(gs)], out_shape=(520, 520), transform=T, dtype='i4')
        r0 = int((N_END - (n0 + TILE + 20)) / 2); c0 = int((x0 - 20 - GX0) / 2); H = np.full((520, 520), 65535, 'u2')
        rr, cc = slice(max(r0, 0), min(r0 + 520, HAG.shape[0])), slice(max(c0, 0), min(c0 + 520, HAG.shape[1])); H[rr.start - r0:rr.stop - r0, cc.start - c0:cc.stop - c0] = HAG[rr, cc]
        order = np.argsort(lab, axis=None, kind='stable'); sl = lab.ravel()[order]; sh = H.ravel()[order]; sm = mask.ravel()[order]
        for i, k in enumerate(ks):
            hgt, fl, minh, rs, sub, cls, parts, name, _ = rows[k]; g = gs[i]; a, b = np.searchsorted(sl, [i + 1, i + 2]); cell = sh[a:b]; ms = sm[a:b]; x, n = cent[k]
            if BAREA[k] < 12: continue
            if len(ms) and ms.mean() > 0.22: continue           # already in the official model
            if not len(ms):
                q = int((x - x0 + 20) / 2), int((n0 + TILE + 20 - n) / 2)
                if 0 <= q[0] < 520 and 0 <= q[1] < 520 and mask[q[1], q[0]]: continue
            cell = cell[cell != 65535] / 10.0; h = None; eave = None; est = False
            if len(cell) >= 2:
                p30, p60, p92 = np.percentile(cell, [30, 60, 92]); med = cell[cell > 2.0]
                if p60 > 2.2: h = float(p92 if BAREA[k] < 350 else np.percentile(cell, 80)); eave = float(p30)
            if hgt and hgt > 2: h = float(hgt)
            else:
                cq = CTREE.query(g, predicate='contains')
                if len(cq): h = max(CB[j][1] for j in cq)
                elif fl and (h is None or h < fl * 2.4): h = fl * 3.3 + 1
            if h is None: h = 3.2 if BAREA[k] < 40 else 7.5 if BAREA[k] < 400 else 8; est = True
            h = float(np.clip(h, 2.4, 260)); r = rnd01(x, n); parts_ = list(polys(g))
            for p in parts_:
                c = shapely.get_coordinates(p); z0 = float(height(c[:, 0], c[:, 1]).min()); area = p.area; sty = STY[style(hood_at(x, n) if tx > -14 else '', h, area, cls or '', sub or '', r)]; o = obb(p)
                if o is None: continue
                rec(*p.bounds, z0, z0 + h, name or '')
                if sty == 0 and area < 420 and o[3] and area / o[3] > 0.6 and 4 < h < 14 and o[2] > 4:
                    # LiDAR gives ridge height; pitch is representative
                    rise = min(o[2] * .42, h * .42, 4.2) * (0.55 + r * .45); rise = min(rise, max(1.0, h - 2.6)); hip = 0.0 if r < .7 else min(.3, o[2] / o[1] * .4)
                    ps = p.simplify(0.6); 
                    if area / o[3] > 0.83: v, t = gable(o[0], z0, z0 + h - rise, z0 + h, hip)
                    else:
                        v, t = extrude(ps if ps.geom_type == 'Polygon' and ps.is_valid else p, z0, z0 + h - rise); v1, t1 = gable(o[0] * .86 + o[0].mean(0) * .14, z0, z0 + h - rise - .1, z0 + h, hip, 0); t = np.concatenate([t, t1 + len(v)]); v = np.concatenate([v, v1])
                    B.add(v, z0, sty, r, t, z0 + h, ox, on)
                else:
                    ps = p.simplify(0.35)
                    if ps.geom_type != 'Polygon' or not ps.is_valid: ps = p
                    v, t = extrude(ps, z0, z0 + h); B.add(v, z0, sty, r, t, z0 + h, ox, on)
                    if h > 18 and area > 250:   # plant room
                        q = p.buffer(-max(3, math.sqrt(area) * .2)); q = max(polys(q), key=lambda e: e.area, default=None)
                        if q is not None and q.area > 30: v, t = extrude(q.simplify(1), z0 + h, z0 + h + 3.2, 0.1); B.add(v, z0, sty, r, t, z0 + h, ox, on)
                emit_mid(p, z0, z0 + (h if sty else h * .88), sty, r)
        mask |= lab > 0
    out = None
    if B.n:
        nl = [''] * (len(names) + 1)
        for k, v in names.items(): nl[v] = k
        write(f'{OUT}/b/{tx}_{ty}.bin', {'names': nl}, {**B.secs(), 'info': np.clip(np.array(info), -32767, 32767).astype('i2')}); write(f'{OUT}/m/{tx}_{ty}.bin', {}, M.secs()) if M.n else None
        out = (tx, ty, B.n, M.n)
    # ---- trees from LiDAR canopy maxima
    r0 = int((N_END - (n0 + TILE)) / 2); c0 = int((x0 - GX0) / 2); pts = np.zeros((0, 3))
    if r0 >= 0 and c0 >= 0 and r0 + 500 <= HAG.shape[0] and c0 + 500 <= HAG.shape[1]:
        H = HAG[r0:r0 + 500, c0:c0 + 500].astype('f4') / 10; H[H > 6000] = 0; bm = ndimage.binary_dilation(mask[10:510, 10:510], iterations=1); bx = box(x0, n0, x0 + TILE, n0 + TILE)
        T2 = Affine(2, 0, x0, 0, -2, n0 + TILE)
        kill = [g for g in (shapely.intersection(ocean_parts[k], bx) for k in oc_tree.query(bx, predicate='intersects')) if not g.is_empty] + [wt_geo[k] for k in wt_tree.query(bx, predicate='intersects')]
        kill += [ROADS[k][0].buffer(ROADS[k][3] / 2 + 5) for k in rd_tree.query(bx, predicate='intersects') if ROADS[k][4]] + [ROADS[k][0].buffer(ROADS[k][3] / 2 + 1) for k in rd_tree.query(bx, predicate='intersects') if ROADS[k][1] < 2] + [RUN[k][0].buffer(RUN[k][2] / 2 + 30) for k in rn_tree.query(bx, predicate='intersects')] + [RAILS[k][0].buffer(4) for k in rl_tree.query(bx, predicate='intersects')] + [AREAS[k][0] for k in ar_tree.query(bx, predicate='intersects') if AREAS[k][1] in ('aerodrome', 'pitch', 'apron')]
        if kill: bm |= rasterize([(g, 1) for g in kill if not g.is_empty], out_shape=(500, 500), transform=T2, dtype='u1').astype(bool)
        H = np.where(bm, 0, H); S = ndimage.gaussian_filter(H, .8); peak = (S == ndimage.maximum_filter(S, size=5)) & (H > 3.4) & (H < 34) & (S > 1.6)
        rr, cc = np.where(peak); pts = np.column_stack([cc * 2 + 1 + (np.sin(rr * 12.9 + cc * 7.7) * .9), 1000 - (rr * 2 + 1) + (np.cos(rr * 3.3 + cc * 9.1) * .9), H[rr, cc]])
        if len(pts) > 5200: pts = pts[np.argsort((rr * 7919 + cc * 104729) % 100003)[:5200]]
    tr = np.zeros((len(pts), 4), 'i2')
    if len(pts):
        z = height(pts[:, 0] + x0, pts[:, 1] + n0); tr[:, 0] = np.round((pts[:, 0] - 500) * Q); tr[:, 1] = np.round(z * Q); tr[:, 2] = np.round(-(pts[:, 1] - 500) * Q); tr[:, 3] = np.round(pts[:, 2] * 10)
        tr = tr[np.random.default_rng((tx + 100) * 1000 + ty + 100).permutation(len(tr))]
    li = LIGHTS.get((tx, ty)); la = np.zeros((0, 4), 'i2')
    if li is not None:
        z = height(li[:, 0], li[:, 1]); la = np.zeros((len(li), 4), 'i2'); la[:, 0] = np.round((li[:, 0] - ox) * Q); la[:, 1] = np.round(z * Q); la[:, 2] = np.round(-(li[:, 1] - on) * Q)
    if len(tr) or len(la): write(f'{OUT}/t/{tx}_{ty}.bin', {}, {'t': tr if len(tr) else None, 'l': la if len(la) else None})
    keep = [t for t in tall if t[5] - t[1] > 11 or t[6] > 380]
    return (tx, ty, B.n, M.n, len(tr), len(la), keep)
import csv as _csv
LIGHTS = collections.defaultdict(list)
for r in _csv.DictReader(open(GEO + '/misc/streetlights.csv')):
    try: x, n = fwd(float(r['Long']), float(r['Lat']))
    except Exception: continue
    LIGHTS[(int(x // TILE), int(n // TILE))].append((float(x), float(n)))
LIGHTS = {k: np.array(v) for k, v in LIGHTS.items()}

def run(job):
    k, tx, ty = job
    try: return k, {'g': ground_tile, 'f': far_tile, 'b': building_tile}[k](tx, ty)
    except Exception: print('ERR', job, traceback.format_exc()[-900:], flush=True); return k, None
if __name__ == '__main__':
    jobs = []
    rng = [(tx, ty) for tx in range(TX0, TX1 + 1) for ty in range(TY0, TY1 + 1)]
    if ONLY == 'core': rng = [(x, y) for x, y in rng if -4 <= x <= 5 and -4 <= y <= 4]
    jobs += [('b', *t) for t in rng] + [('g', *t) for t in rng]
    fr = sorted({(math.floor(x / 4), math.floor(y / 4)) for x, y in rng}); jobs += [('f', *t) for t in fr]
    jobs.sort(key=lambda j: (abs(j[1]) + abs(j[2])) * (4 if j[0] == 'f' else 1))
    man = {'g': [], 'f': [], 'b': [], 'm': [], 'l': [], 't': []}; far = collections.defaultdict(list); tot = collections.Counter()
    with Pool(18) as p:
        for c, (k, r) in enumerate(p.imap_unordered(run, jobs, chunksize=1)):
            if c % 400 == 0: log(c, '/', len(jobs), dict(tot))
            if r is None: continue
            if k == 'g': man['g'].append(r[:2]); tot['gbase'] += r[2]; tot['gover'] += r[3]
            elif k == 'f': man['f'].append(r[:2]); tot['fover'] += r[3]
            else:
                tx, ty, bn, mn, tn, ln, keep = r; tot['bv'] += bn; tot['mv'] += mn; tot['trees'] += tn
                if bn: man['b'].append((tx, ty))
                if mn: man['m'].append((tx, ty))
                if tn or ln: man['t'].append((tx, ty))
                far[(math.floor(tx / 4), math.floor(ty / 4))] += keep
    for (tx, ty), items in far.items():
        B = BMesh(); ox, on = tx * 4000 + 2000, ty * 4000 + 2000
        for v, z0, sty, r, i, top, a, tint in items: B.add(v, z0, sty, r, i, top, ox, on, tint)
        if B.n: write(f'{OUT}/l/{tx}_{ty}.bin', {}, B.secs()); man['l'].append((tx, ty)); tot['lv'] += B.n
    HG16 = np.round(HG * Q).astype('<i2')
    open(f'{OUT}/height.bin.gz', 'wb').write(gzip.compress(HG16.tobytes(), 6))
    places = [dict(n=n, k=k, x=round(x), y=round(y)) for x, y, k, n, pop in L['place'] if k in ('city', 'town', 'suburb', 'neighbourhood', 'village', 'hamlet', 'quarter', 'island', 'islet', 'locality', 'square')]
    islands = []
    poi = [dict(n=n, k=f'{k}={v}', x=round(x), y=round(y), a=round(a), w=1 if wd else 0) for x, y, k, v, n, wd, a, oid in L['poi'] if X0 < x < X1 and N0 < y < N1]
    hd = [dict(n=n, x=round(g.representative_point().x), y=round(g.representative_point().y), a=round(g.area), r=[[round(a), round(b)] for a, b in max(polys(g), key=lambda p: p.area).simplify(12).exterior.coords]) for n, g in HOODS]
    st = {}
    for g, c, m, w, br, ly, one, nl, name, link in ROADS:
        if name and c <= 5:
            p = g.interpolate(.5, normalized=True); k = (name, round(p.x / 2500), round(p.y / 2500))
            if k not in st or g.length > st[k][2]: st[k] = (round(p.x), round(p.y), g.length)
    json.dump(dict(lat0=LAT0, lon0=LON0, mLat=M_LAT, mLon=M_LON, tile=TILE, cell=CELL, gx0=GX0, gn0=GN0, gw=GW, gh=GH, mats=list(MAT), styles=list(STY), tiles=man, hoods=hd, built=time.strftime('%Y-%m-%d')), open(f'{OUT}/meta.json', 'w'), separators=(',', ':'))
    json.dump(dict(places=places, poi=poi, streets=[[k[0], v[0], v[1]] for k, v in st.items()]), open(f'{OUT}/places.json', 'w'), separators=(',', ':'))
    log('done', dict(tot), {k: len(v) for k, v in man.items()})
