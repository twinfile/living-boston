"""Check bake Python against the original living-boston style.

Functions and methods are snake_case. Classes are PascalCase. Compact helpers,
one-line defs and ';' packing stay allowed.
"""
import ast, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUNC = re.compile(r'^[a-z_][a-z0-9_]*$')
CLASS = re.compile(r'^[A-Z][A-Za-z0-9]*$')
DUNDER = re.compile(r'^__[a-z0-9_]+__$')

def py_files(root=ROOT):
    files = []
    bake = root / 'tools' / 'bake'
    if bake.is_dir(): files.extend(bake.rglob('*.py'))
    cities = root / 'cities'
    if cities.is_dir(): files.extend(cities.glob('*/bake/**/*.py'))
    dev = root / 'tools' / 'dev'
    if dev.is_dir(): files.extend(dev.glob('*.py'))
    return sorted({p for p in files if p.is_file() and '__pycache__' not in p.parts})

def check_source(src, path='<mem>'):
    errors = []
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as e:
        return [f'{path}:{e.lineno or 1}: {e.msg}']
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if DUNDER.match(node.name) or FUNC.match(node.name): continue
            errors.append(f'{path}:{node.lineno}: function {node.name} should be snake_case')
        elif isinstance(node, ast.ClassDef):
            if CLASS.match(node.name): continue
            errors.append(f'{path}:{node.lineno}: class {node.name} should be PascalCase')
    return errors

def check_file(path, root=ROOT):
    rel = path.relative_to(root) if path.is_relative_to(root) else path
    return check_source(path.read_text(encoding='utf8'), rel)

def check_tree(root=ROOT):
    errors = []
    files = py_files(root)
    if not files: errors.append(f'{root}: no bake Python files found')
    for path in files: errors.extend(check_file(path, root))
    return errors

def self_test():
    ok = check_source('def to_local(geom):\n    return geom\nclass Mesh:\n    def add(s, xyz):\n        return xyz\n')
    bad_fn = check_source('def getAllWheels():\n    return []\n')
    bad_cls = check_source('class bmesh:\n    pass\n')
    if ok: raise SystemExit('self-test: original-style sample should pass:\n' + '\n'.join(ok))
    if not any('getAllWheels' in e for e in bad_fn): raise SystemExit('self-test: camelCase function should fail')
    if not any('bmesh' in e for e in bad_cls): raise SystemExit('self-test: lowercase class should fail')

def main(argv):
    if '--self-test' in argv:
        self_test()
        if argv == ['--self-test']: return 0
    errors = check_tree()
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        print(f'{len(errors)} style error(s)', file=sys.stderr)
        return 1
    print('bake python style ok', len(py_files()), 'files')
    return 0

if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
