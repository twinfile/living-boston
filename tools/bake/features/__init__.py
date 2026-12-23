"""Bake features. Add a module here when a new map object needs its own parser."""
from importlib import import_module

NAMES = ('bridges', 'wheels', 'stadium')

def get_one_module(name):
    return import_module(f'features.{name}')
def get_all_modules():
    return [get_one_module(name) for name in NAMES]
def get_many_modules(keep):
    return [mod for mod in get_all_modules() if keep(mod)]
def layer_names():
    names = []
    for mod in get_all_modules(): names.extend(getattr(mod, 'LAYERS', ()))
    return tuple(names)
def wants_way(tags):
    return any(getattr(mod, 'wants_way', lambda _t: False)(tags) for mod in get_all_modules())
def wants_area(tags):
    return any(getattr(mod, 'wants_area', lambda _t: False)(tags) for mod in get_all_modules())
def collect_node(layers, tags, x, y, oid):
    for mod in get_many_modules(lambda m: getattr(m, 'collect_node', None)):
        mod.collect_node(layers, tags, x, y, oid)
def collect_way(layers, tags, geom):
    for mod in get_many_modules(lambda m: getattr(m, 'collect_way', None)):
        mod.collect_way(layers, tags, geom)
def collect_area(layers, tags, geom, oid):
    for mod in get_many_modules(lambda m: getattr(m, 'collect_area', None)):
        mod.collect_area(layers, tags, geom, oid)
def prepare(host):
    for mod in get_many_modules(lambda m: getattr(m, 'prepare', None)):
        mod.prepare(host)
def emit_ground(host, mesh, bx, x0, n0):
    for mod in get_many_modules(lambda m: getattr(m, 'emit_ground', None)):
        mod.emit_ground(host, mesh, bx, x0, n0)
def emit_overlay(host, mesh, bx, cells, ct, height, land):
    for mod in get_many_modules(lambda m: getattr(m, 'emit_overlay', None)):
        mod.emit_overlay(host, mesh, bx, cells, ct, height, land)
def skip_building(host, geom, height, name, x, n):
    return any(mod.skip_building(host, geom, height, name, x, n) for mod in get_many_modules(lambda m: getattr(m, 'skip_building', None)))
def emit_buildings(host, tx, ty, full, mid, rec, tall, footprints, ox, on):
    for mod in get_many_modules(lambda m: getattr(m, 'emit_buildings', None)):
        mod.emit_buildings(host, tx, ty, full, mid, rec, tall, footprints, ox, on)
