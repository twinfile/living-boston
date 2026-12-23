"""Open outdoor stadium bowls, sit venue roofs on their hosts, and paint the field."""
import re
import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely import STRtree

H = None
FIELDS = []
FTREE = None
PART = []
PART_TREE = None
STAD = []
STREE = None
HOST = []
HOST_TREE = None
BOWL_HOLES = []
HOLE_TREE = None
INDOOR_VENUE = re.compile(r'\b(dome|arena|forum|indoor|aquatics|velodrome|velopark)\b', re.I)

def prepare(host):
    global H, FIELDS, FTREE, PART, PART_TREE, STAD, STREE, HOST, HOST_TREE, BOWL_HOLES, HOLE_TREE
    H = host
    FIELDS = [(p, c, n or '') for g, c, n, s in host.L['area'] for p in shapely.get_parts(g) if p.geom_type == 'Polygon' and p.area > 200 and c in ('pitch', 'campus')]
    FTREE = STRtree([f[0] for f in FIELDS]) if FIELDS else None
    PART = []
    for g, tags in host.L.get('part', []):
        ph = host.parse_num(tags.get('height')); fl = host.parse_num(tags.get('building:levels')); mh = host.parse_num(tags.get('min_height')) or 0.0
        if ph is None and fl: ph = fl * 3.2 + 1.2
        PART.append((g, tags.get('name') or '', ph, mh, tags.get('building:part') or ''))
    PART_TREE = STRtree([p[0] for p in PART]) if PART else None
    STAD = [(shapely.Point(x, y), n) for x, y, k, v, n, *_ in host.L.get('poi', []) if v == 'stadium' and n]
    STREE = STRtree([p for p, _ in STAD]) if STAD else None
    HOST = [k for k, r in enumerate(host.rows) if (r[5] or '') != 'roof']
    HOST_TREE = STRtree(host.bg[HOST]) if HOST else None
    BOWL_HOLES = collect_bowl_holes()
    HOLE_TREE = STRtree(BOWL_HOLES) if BOWL_HOLES else None
    host.log('bowl openings', len(BOWL_HOLES))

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
    holes = [Polygon(r) for p in H.polys(g) for r in p.interiors]
    hole = shapely.union_all(holes) if holes else None
    for j in PART_TREE.query(g, predicate='intersects'):
        pg, pn, ph, mh, pk = PART[j]
        if pg.area > area * 0.55: continue
        # Canopy parts on a punched bowl are mapped with straight chords across the field
        if hole is not None and pk == 'roof': continue
        if hole is not None and pg.intersects(hole):
            pg = pg.difference(hole)
            if pg.is_empty: continue
            if not pg.is_valid: pg = pg.buffer(0)
            if pg.is_empty: continue
        if g.intersection(pg).area < 20: continue
        out.append((pg, pn, ph, mh, pk))
    return out
def indoor_venue(nm, bcls):
    return bcls == 'arena' or bool(INDOOR_VENUE.search(nm or ''))
def inner_field(p, nm):
    if FTREE is None: return None
    best = None
    for j in FTREE.query(p, predicate='intersects'):
        g, kind, name = FIELDS[j]
        if g.area <= 0.12 * p.area or g.area >= 0.78 * p.area: continue
        if p.intersection(g).area < 0.85 * g.area: continue
        if kind == 'campus' and not (name and (name == nm or re.search(r'stadium|ground|field', name, re.I))): continue
        if best is None or g.area > best.area: best = g
    return best
def largest_part(g):
    parts = [q for q in H.polys(g)]
    return max(parts, key=lambda q: q.area) if parts else None
def stand_depth(p):
    o = H.obb(p)
    short = min(o[1], o[2]) if o else 60.0
    return float(np.clip(short * 0.14, 16.0, 38.0))
def bowl_core(p, field):
    if field is None: return None
    core = field.intersection(p)
    if core.geom_type != 'Polygon': core = largest_part(core)
    if core is None or core.area < 400: return None
    ring = p.buffer(-10)
    # A mapped stadium outline often shares the outer wall. Shrink that outline to an opening with a stand ring.
    if not ring.contains(core):
        fitted = None; depth = stand_depth(p)
        while depth >= 12:
            cand = largest_part(core.buffer(-depth))
            if cand is not None and cand.area >= 400 and cand.area <= 0.78 * p.area and ring.contains(cand):
                fitted = cand; break
            depth -= 4
        core = fitted
    else:
        core = largest_part(core.buffer(-1.2))
    if core is None or core.geom_type != 'Polygon' or not p.contains(core.representative_point()): return None
    return core
def inset_bowl(p):
    inner = p.buffer(-stand_depth(p))
    if inner.is_empty: return None
    core = largest_part(inner)
    if core is None or core.area < 0.22 * p.area or core.area > 0.78 * p.area: return None
    return core
def open_bowl(p, nm, bcls):
    if p.interiors or p.area < 8000 or indoor_venue(nm, bcls) or bcls == 'grandstand': return p
    core = bowl_core(p, inner_field(p, nm)) or inset_bowl(p)
    if core is None: return p
    holed = Polygon(p.exterior.coords, [r.coords for r in p.interiors] + [list(core.exterior.coords)])
    return holed if holed.is_valid and holed.interiors else p
def collect_bowl_holes():
    holes = []
    for k, r in enumerate(H.rows):
        g = H.bg[k]; cls = r[5] or ''; nm = r[7] or venue_name(g)
        if H.BAREA[k] < 8000 or cls == 'roof' or not venue_hit(g, cls) or indoor_venue(nm, cls): continue
        for p in H.polys(g):
            q = p if p.interiors else open_bowl(p, nm, cls)
            holes += [Polygon(ring.coords) for ring in q.interiors]
    return holes
def emit_overlay(host, mesh, bx, cells, ct, height, land):
    if HOLE_TREE is None: return
    for j in HOLE_TREE.query(bx, predicate='intersects'):
        q = shapely.intersection(BOWL_HOLES[j], bx)
        if land is not None and not q.is_empty: q = shapely.intersection(q, land)
        host.drape(mesh, q, cells, ct, host.MAT['pitch'], height, rnd=j % 256)
def roof_host(g):
    if HOST_TREE is None: return None
    best = None
    for j in HOST_TREE.query(g, predicate='intersects'):
        k = HOST[j]; host = H.bg[k]
        ov = host.intersection(g).area
        if ov < 0.25 * g.area: continue
        hgt = H.rows[k][0]; hh = float(hgt) if (hgt and hgt > 2) else 0.0
        if best is None or ov > best[0]: best = (ov, hh, host)
    return best
def clip_roof(g, host):
    if host is None: return g
    holes = [Polygon(r) for p in H.polys(host) for r in p.interiors]
    if not holes: return g
    cut = g.difference(shapely.union_all(holes))
    return g if cut.is_empty else cut
