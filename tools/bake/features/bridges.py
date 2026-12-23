"""Parse OSM bridges, then hand decks and span detail to their modules."""
import shapely
from shapely import STRtree
from features import decks, spans, state

LAYERS = ('bridge_span',)

def wants_way(tags):
    return decks.wants_span(tags)
def wants_area(tags):
    return wants_way(tags)
def collect_way(layers, tags, geom):
    if wants_way(tags):
        layers['bridge_span'].append((geom, tags.get('bridge:structure', ''), tags.get('name', '')))
def collect_area(layers, tags, geom, oid):
    if wants_way(tags):
        line = geom.boundary if geom.geom_type != 'LineString' else geom
        layers['bridge_span'].append((line, tags.get('bridge:structure', ''), tags.get('name', '')))

def bind(host):
    state.bind(host); decks.bind(host); spans.bind(host)
def prepare(host):
    bind(host)
    host.DECK_LINK = set(); host.PROF = {}
    decks.refine_all_structs()
    decks.create_all_decks()
    decks.snap_walk_decks()
    host.SPAN_ROADS = decks.load_bridge_spans()
    host.BRIDGE_TOWERS = spans.load_bridge_towers(host.SPAN_ROADS)
    spans.match_tower_tops(host.SPAN_ROADS)
    host.BRIDGE_MASSES = spans.load_bridge_masses(host.SPAN_ROADS)
    spans.level_suspension_decks()
    decks.align_bridge_decks()
    decks.snap_walk_decks()
    spans.raise_bridge_pylons()
    host.BRIDGE_ARCHES = spans.load_bridge_arches()
    host.TOWER_TREE = STRtree([shapely.Point(t['x'], t['y']) for t in host.BRIDGE_TOWERS]) if host.BRIDGE_TOWERS else None
    host.MASS_TREE = STRtree([m['g'] for m in host.BRIDGE_MASSES]) if host.BRIDGE_MASSES else None
    host.SPAN_KINDS = state.SPAN_KINDS
    host.span_mat = decks.span_mat
    host.deck_z = decks.deck_z
    host.log('bridges', sum(1 for k in host.PROF if k[0] == 'r'), sum(1 for k in host.PROF if k[0] == 't'))
    host.log('bridge spans', len(host.SPAN_ROADS), 'towers', len(host.BRIDGE_TOWERS), 'masses', len(host.BRIDGE_MASSES), 'arches', len(host.BRIDGE_ARCHES))
def emit_ground(host, mesh, bx, x0, n0):
    bind(host)
    spans.emit_bridge_detail(mesh, bx, x0, n0)
def skip_building(host, geom, height, name, x, n):
    bind(host)
    return spans.bridge_tower_building(geom, height, x, n)
