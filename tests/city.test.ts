import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { ADAPTER_DIRS, loadAdapters, loadRegistry, REGISTRY_DIRS, ROOT, tilesCity, tilesDir } from '../server/src/core/load.ts';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { CENTER } from '../shared/model.ts';
import { check, CITY, ENGINE } from '../shared/city.ts';
import { phenology, sunMoon } from '../web/src/engine/sky.ts';
import { toLat, toLon, toX, toZ } from '../shared/geo.ts';
import { Path, aircraftModel, skyY, vesselModel, vesselScale } from '../web/src/live/fleet.ts';
import { Batch, MODELS } from '../web/src/live/models.ts';
import { decodeHeight, decodeTile } from '../web/src/engine/codec.ts';
import { LAYERS, layerOfEvent } from '../web/src/live/layers.ts';

describe('registry', async () => {
  const reg = loadRegistry(), ad = await loadAdapters();
  it('has unique ids and required fields', () => { expect(new Set(reg.map((r) => r.id)).size).toBe(reg.length); const bad = reg.filter((r) => !r.name || !r.provider || !r.license || !['live', 'near-real-time', 'scheduled', 'historical', 'static', 'simulated'].includes(r.class) || !['integrated', 'needs-key', 'baked', 'verified', 'restricted', 'unavailable', 'rejected'].includes(r.status)); expect(bad.map((r) => r.id)).toEqual([]); });
  it('describes every adapter', () => { const ids = new Set(reg.map((r) => r.id)); expect(ad.filter((a) => !ids.has(a.id)).map((a) => a.id)).toEqual([]); });
  it('never claims an integration that has no adapter', () => { const ids = new Set(ad.map((a) => a.id)); expect(reg.filter((r) => r.status === 'integrated' && !ids.has(r.id) && !ids.has((r.adapter ?? '').split(/[\s,\n]/)[0])).map((r) => r.id)).toEqual([]); });
  it('requires keys for everything marked needs-key', () => { expect(reg.filter((r) => r.status === 'needs-key').map((r) => r.id).filter((id) => { const a = ad.find((x) => x.id === id); return a && !a.requires?.length; })).toEqual([]); });
  it('polls no faster than every 4 seconds', () => expect(ad.filter((a) => a.poll && a.intervalMs < 4000).map((a) => a.id)).toEqual([]));
});

// The loader forgives: a feed file that fails to load, or a registry file that is not JSON, is logged and skipped so
// one bad file cannot stop a running city. Here nothing is forgiven, so such a file cannot be merged unnoticed.
describe('files', () => {
  const tsFiles = (d: string) => (existsSync(d) ? (readdirSync(d, { recursive: true }) as string[]).filter((f) => f.endsWith('.ts')).map((f) => join(d, f)) : []);
  it('loads every feed file', async () => {
    const bad: string[] = [];
    for (const d of ADAPTER_DIRS) for (const f of tsFiles(d)) { if (/(^|[\\/])_|\.test\.ts$/.test(f.slice(d.length))) continue; try { await import(pathToFileURL(f).href); } catch (e) { bad.push(`${f.slice(ROOT.length)}: ${(e as Error).message.split('\n')[0]}`); } }
    expect(bad).toEqual([]);
  });
  it('reads every registry file as JSON, a list of records', () => {
    const bad: string[] = [];
    for (const d of REGISTRY_DIRS) for (const f of existsSync(d) ? readdirSync(d).filter((x) => x.endsWith('.json')) : []) { try { const j = JSON.parse(readFileSync(join(d, f), 'utf8')); if (!f.startsWith('_') && !Array.isArray(j)) bad.push(`${f}: not a list`); } catch (e) { bad.push(`${f}: ${(e as Error).message}`); } }
    expect(bad).toEqual([]);
  });
  it('gives every feed of the city one name', async () => {
    const ids: string[] = [];
    for (const f of tsFiles(ADAPTER_DIRS[0])) { if (/(^|[\\/])_/.test(f.slice(ADAPTER_DIRS[0].length))) continue; const m = await import(pathToFileURL(f).href); for (const a of [m.default].flat().filter(Boolean)) ids.push(a.id); }
    expect(ids.filter((id, i) => ids.indexOf(id) !== i)).toEqual([]);
  });
  it('keeps the engine free of any one city: nothing in it imports from cities/', () => {
    const bad = ['server/src', 'shared', 'web/src'].flatMap((d) => tsFiles(join(ROOT, d))).filter((f) => /from\s+['"][^'"]*\/cities\//.test(readFileSync(f, 'utf8'))).map((f) => f.slice(ROOT.length));
    expect(bad).toEqual([]);
  });
  it('has a valid city file for every city in the repository', () => {
    const bad: string[] = [];
    for (const id of readdirSync(join(ROOT, 'cities'))) { const f = join(ROOT, 'cities', id, 'city.json'); if (!existsSync(f)) continue; try { check(JSON.parse(readFileSync(f, 'utf8')), id); } catch (e) { bad.push((e as Error).message); } }
    expect(bad).toEqual([]);
  });
  it('keeps landmark tints as shader codes, not colours', () => {
    const styles = new Set(['wood', 'brick', 'brownstone', 'stone', 'concrete', 'glass', 'industrial', 'civic', 'structure', 'modern']);
    const bad: string[] = [];
    for (const id of readdirSync(join(ROOT, 'cities'))) {
      const f = join(ROOT, 'cities', id, 'bake.json'); if (!existsSync(f)) continue;
      for (const [i, row] of (JSON.parse(readFileSync(f, 'utf8')).landmarks ?? []).entries()) {
        if (!Array.isArray(row) || row.length !== 3 || typeof row[0] !== 'string' || !styles.has(row[1]) || !Number.isInteger(row[2]) || row[2] < 0 || row[2] > 9) bad.push(`cities/${id}/bake.json landmarks[${i}]`);
      }
    }
    expect(bad).toEqual([]);
  });
  const cities = () => readdirSync(join(ROOT, 'cities')).filter((id) => existsSync(join(ROOT, 'cities', id, 'city.json'))).map((id) => JSON.parse(readFileSync(join(ROOT, 'cities', id, 'city.json'), 'utf8')));
  it('gives every city its own words: a title or description does not name another city here, and no two descriptions match', () => {
    const all = cities(), names = (o: any, c: any) => !c.name.toLowerCase().includes(o.name.toLowerCase()) && new RegExp(`\\b${o.name.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&')}\\b`, 'i').test(`${c.title} ${c.description}`);
    expect(all.flatMap((c) => all.filter((o) => o.id !== c.id && names(o, c)).map((o) => `cities/${c.id}/city.json: the title or description names ${o.name}`))).toEqual([]);
    expect(all.filter((c) => all.some((o) => o.id !== c.id && o.description === c.description)).map((c) => c.id)).toEqual([]);
  });
  it('keeps a maker and a signup in a city folder, never in the engine', () => {
    const words = cities().flatMap((c) => [c.by?.name, c.by?.url, c.newsletter?.action]).filter(Boolean) as string[];
    const bad = ['server/src', 'shared', 'web/src'].flatMap((d) => tsFiles(join(ROOT, d))).concat(join(ROOT, 'web/index.html'), join(ROOT, 'web/vite.config.ts')).filter((f) => { const s = readFileSync(f, 'utf8'); return words.some((w) => s.includes(w)) || /buttondown/i.test(s); }).map((f) => f.slice(ROOT.length));
    expect(bad).toEqual([]);
  });
  it('refuses a signup or a credit it cannot use', () => {
    const base = JSON.parse(readFileSync(join(ROOT, 'cities/seattle/city.json'), 'utf8')), ok = (extra: object) => { try { check({ ...base, ...extra }, 'seattle'); return true; } catch { return false; } };
    expect(ok({})).toBe(true);
    expect(ok({ by: { name: 'A Maker', url: 'https://example.org' }, home: 'https://seattle.example.org', newsletter: { action: 'https://example.org/subscribe', label: 'News', tag: 'living-seattle', credit: ['Sent by Example', 'https://example.org'] }, credit: false })).toBe(true);
    expect(ok({ by: { url: 'https://example.org' } })).toBe(false);
    expect(ok({ by: { name: 'A Maker', url: 'javascript:alert(1)' } })).toBe(false);
    expect(ok({ newsletter: { action: 'http://example.org/subscribe', label: 'News' } })).toBe(false);
    expect(ok({ newsletter: { action: 'https://example.org/subscribe' } })).toBe(false);
    expect(ok({ home: 'boston.example.org' })).toBe(false);
    expect(ok({ credit: 'no' })).toBe(false);
  });
  it('takes the three kinds of seasons and no other', () => {
    const base = JSON.parse(readFileSync(join(ROOT, 'cities/seattle/city.json'), 'utf8')), ok = (seasons: unknown) => { try { check({ ...base, seasons }, 'seattle'); return true; } catch { return false; } };
    for (const s of [undefined, 'north', 'south', 'evergreen']) expect(ok(s)).toBe(true);
    for (const s of ['tropical', 'South', true, '']) expect(ok(s)).toBe(false);
  });
  it('credits the engine and the list of cities by https addresses', () => { for (const u of [ENGINE.repo, ENGINE.world[1]]) expect(new URL(u).protocol).toBe('https:'); });
});

describe('sky', () => {
  it('knows the moon phase', () => { expect(sunMoon(Date.parse('2026-11-24T14:54:00Z')).illum).toBeGreaterThan(0.98); expect(sunMoon(Date.parse('2026-12-09T00:52:00Z')).illum).toBeLessThan(0.03); });
  // the northern values are the ones the calendar gave before a city could choose, to the last digit
  it('keeps the northern calendar as it was', () => {
    const at = (m: number, d: number) => phenology(Date.UTC(2026, m, d), 'north');
    expect(at(0, 15)).toEqual({ leaf: 0, autumn: 0, spring: 0, grass: 0 });
    expect(at(3, 25)).toEqual({ leaf: 0.12261962890625, autumn: 0, spring: 0.8819241982507289, grass: 0.8902910645226949 });
    expect(at(4, 10)).toEqual({ leaf: 0.76806640625, autumn: 0, spring: 0.8787704446453521, grass: 1 });
    expect(at(6, 1)).toEqual({ leaf: 1, autumn: 0, spring: 0, grass: 1 });
    expect(at(9, 20)).toEqual({ leaf: 1, autumn: 1, spring: 0, grass: 1 });
    expect(at(10, 15)).toEqual({ leaf: 0.3267860777529005, autumn: 1, spring: 0, grass: 0.7605125 });
    expect(at(11, 8)).toEqual({ leaf: 0, autumn: 1, spring: 0, grass: 0.16362656249999996 });
  });
  it('keeps an evergreen city green all year', () => { for (const m of [0, 3, 6, 9, 11]) expect(phenology(Date.UTC(2026, m, 8), 'evergreen')).toEqual({ leaf: 1, autumn: 0, spring: 0, grass: 1 }); });
  it('gives a southern city the northern calendar six months on', () => {
    expect(phenology(Date.UTC(2026, 0, 1), 'south')).toEqual(phenology(Date.UTC(2026, 6, 3), 'north'));
    expect(phenology(Date.UTC(2026, 3, 20), 'south')).toEqual(phenology(Date.UTC(2026, 9, 20), 'north'));
    expect(phenology(Date.UTC(2026, 0, 15), 'south').leaf).toBe(1); expect(phenology(Date.UTC(2026, 6, 15), 'south').leaf).toBe(0);
  });
});

describe('geometry', () => {
  it('round-trips coordinates', () => { const lon = CENTER.lon + 0.0553, lat = CENTER.lat + 0.0089; expect(toLon(toX(lon))).toBeCloseTo(lon, 9); expect(toLat(toZ(lat))).toBeCloseTo(lat, 9); expect(toX(CENTER.lon)).toBe(0); });
  it('projects onto a path and back', () => { const p = new Path(Float32Array.from([0, 0, 5, 0, 100, 0, 5, 1, 100, 100, 9, 0])); expect(p.len).toBe(200); const [s, d] = p.project(50, 4); expect(s).toBeCloseTo(50); expect(d).toBeCloseTo(4); const o = p.at(150, { x: 0, y: 0, z: 0, tx: 0, tz: 0, u: 0 }); expect([o.x, o.z, o.y]).toEqual([100, 50, 7]); });
  it('picks plausible aircraft', () => { expect(aircraftModel('B789')).toBe('wide'); expect(aircraftModel('A321')).toBe('narrow'); expect(aircraftModel('E75L')).toBe('regional'); expect(aircraftModel('', 'A7')).toBe('heli'); expect(skyY(200)).toBe(200); expect(skyY(10000)).toBeLessThan(2500); });
  it('scales a long vessel to its length and beam without stretching height to match', () => { const s = vesselScale('boat', 76, 13); expect(s.z).toBeCloseTo(76 / 20); expect(s.x).toBeLessThan(s.z); expect(s.y).toBeLessThan(s.z); expect(vesselScale('boat', 20).y).toBeCloseTo(1); expect(vesselScale('sail', 14).y).toBeCloseTo(1); expect(vesselScale('boat', 76, 34).x).toBeCloseTo(vesselScale('boat', 76).x); expect(vesselModel('other', 162)).toBe('container'); expect(vesselModel('pleasure', 100)).toBe('boat'); });
  it('drops the previous shadow caster when a vehicle batch grows', () => { const casters: THREE.Object3D[] = []; const b = new Batch(MODELS.boat.geo, false, new THREE.Group(), (o) => casters.push(o), (o) => { const i = casters.indexOf(o); if (i >= 0) casters.splice(i, 1); }); const m = new THREE.Matrix4(), c = new THREE.Color('#fff'); for (let i = 0; i < 33; i++) b.add(m, c, 0, 0); expect(casters).toEqual([b.mesh]); });
  it('gives every switchable event a layer', () => { expect(layerOfEvent({ kind: 'sports', source: 'x' } as any)?.id).toBe('sports'); expect(new Set(LAYERS.map((l) => l.id)).size).toBe(LAYERS.length); });
});

describe('city frame', () => {
  it.skipIf(CITY.id !== 'boston')('covers Greater Boston from Harvard to Boston Light and Logan', () => {
    const { south, west, north, east } = CITY.bounds;
    const inside = (lat: number, lon: number) => lat >= south && lat <= north && lon >= west && lon <= east;
    expect(inside(42.3736, -71.119)).toBe(true);
    expect(inside(42.32793, -70.89011)).toBe(true);
    expect(inside(42.3643, -71.0052)).toBe(true);
    expect(inside(42.3617, -71.076)).toBe(true);
    expect(inside(42.3605, -71.062)).toBe(true);
    expect(inside(42.368, -71.0635)).toBe(true);
    expect(inside(42.3725, -71.0535)).toBe(true);
    expect(inside(42.28576, -71.34702)).toBe(true);
    expect(inside(42.45664, -71.35757)).toBe(true);
    expect(inside(42.58397, -70.88389)).toBe(true);
    expect(inside(42.5943, -70.9161)).toBe(true);
    expect(inside(42.12461, -71.18441)).toBe(true);
    expect(inside(42.4700, -71.2890)).toBe(true);
    expect(inside(42.1500, -71.1490)).toBe(true);
  });
});

const city = tilesDir();
// only when tiles are installed, and only if they are this city's
describe.skipIf(!existsSync(city + '/meta.json') || tilesCity() !== CITY.id)('baked city', () => {
  const meta = existsSync(city + '/meta.json') ? JSON.parse(readFileSync(city + '/meta.json', 'utf8')) : null;
  it('lists only tiles that exist', () => { for (const k of ['g', 'b', 'm', 't', 'f', 'l']) { const have = new Set(readdirSync(`${city}/${k}`)); expect(meta.tiles[k].filter(([x, y]: number[]) => !have.has(`${x}_${y}.bin.gz`))).toEqual([]); } });
  it('decodes tiles into geometry inside their own bounds', () => { const z = gunzipSync(readFileSync(city + '/b/0_0.bin.gz')), { s } = decodeTile(z.buffer.slice(z.byteOffset, z.byteOffset + z.byteLength) as ArrayBuffer); let far = 0; for (let i = 0; i < s.p.length; i += 4) far = Math.max(far, Math.abs(s.p[i] / 16)); expect(far).toBeGreaterThan(450); expect(far).toBeLessThan(1200); expect(Math.max(...Array.from(s.i.subarray(0, 3000) as Uint16Array))).toBeLessThan(s.p.length / 4); });
});

describe('renderer portability', () => {
  const dir = ROOT + 'web/src/', src = (readdirSync(dir, { recursive: true }) as string[]).filter((f) => f.endsWith('.ts')).map((f) => readFileSync(dir + f, 'utf8')).join('\n');
  it('avoids shader features that Direct3D emulates slowly or inexactly', () => { expect(src).not.toMatch(/flat varying/); expect(src).not.toMatch(/exp2\(/); });
  it('keeps the default display mode free of extra passes', async () => { const { MODES } = await import('../web/src/engine/modes.ts'); expect(MODES.default).toEqual({ id: 'default', edges: null, overlay: false, mono: false }); for (const [id, m] of Object.entries(MODES)) { expect(m.id).toBe(id); if (m.edges) { for (const c of [...m.edges.line, ...m.edges.back]) { expect(c).toBeGreaterThanOrEqual(0); expect(c).toBeLessThanOrEqual(1); } expect(m.edges.keep).toBeLessThan(1); } } });
  it('orders quality tiers sensibly', async () => { const { SETTINGS, TIERS } = await import('../web/src/engine/device.ts'); for (let i = 1; i < TIERS.length; i++) { const a = SETTINGS[TIERS[i - 1]], b = SETTINGS[TIERS[i]]; expect(b.maxPx).toBeGreaterThan(a.maxPx); expect(b.city).toBeGreaterThan(a.city); expect(b.budget).toBeGreaterThan(a.budget); } expect(SETTINGS.high.refl && SETTINGS.high.ao).toBe(true); });
});
