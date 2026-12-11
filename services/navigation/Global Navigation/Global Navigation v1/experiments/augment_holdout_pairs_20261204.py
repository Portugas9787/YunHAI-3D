"""Create a separate raw-positive pair augmentation of a completed holdout stage.

The parent is read-only. Copy its reverified two-view geometry, retain all raw
features and sampled rows, and add every missing positive raw training pair.
Old 17-source E/R/t, poses, XYZ, and old inlier counts are never read/imported.
Default prepares only; --through match explicitly runs verification afterward.
"""
import argparse
from contextlib import closing, contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import sqlite3
import struct

import prepare_holdout_20261204 as prep

MODE = 'training_raw_positive_union_v1'
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARENT = ROOT / '.cache/holdout_video7_20261204/reconstruction'
DEFAULT_OUTPUT = DEFAULT_PARENT.with_name('reconstruction_augmented')
COPIED_METADATA = ('inputs.json', 'frames.csv', 'sources.csv', 'image_hashes.json', 'preparation.complete')
PARENT_METADATA = (*COPIED_METADATA, 'pairs.complete', 'candidate_pairs.txt',
                   'matching.request.json', 'matching.complete')
SELECTION = 'all parent raw matches with rows>0, training endpoints, and no parent two_view_geometries row'


def no_sidecars(database):
    for suffix in ('-wal', '-journal'):
        path = Path(str(database)+suffix)
        if path.exists() and path.stat().st_size:
            raise ValueError('Database has an active sidecar; wait for its writer')


@contextmanager
def immutable(database):
    # mode=ro alone can still create/update -shm/-wal in a WAL database.
    no_sidecars(database)
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro&immutable=1', uri=True)) as db:
        yield db


def read_pairs(path, ids):
    pairs = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        names = line.split()
        if len(names) != 2 or any(n not in ids for n in names) or names[0] == names[1]:
            raise ValueError('Parent candidate contains a non-training/invalid image')
        a, b = sorted(ids[n] for n in names)
        pid = a*prep.PAIR_BASE+b
        if pid in pairs:
            raise ValueError('Duplicate parent candidate')
        pairs[pid] = line
    return pairs


def table_fingerprint(database, table, pair_ids=None):
    """Stream all typed columns, preserving exact BLOB bytes and feature indices."""
    if table not in ('matches', 'two_view_geometries'):
        raise ValueError('Unsupported fingerprint table')
    value, count = hashlib.sha256(), 0
    with immutable(database) as db:
        cursor = db.execute('SELECT * FROM '+table+' ORDER BY pair_id')
        value.update(json.dumps([d[0] for d in cursor.description]).encode())
        for row in cursor:
            if pair_ids is not None and row[0] not in pair_ids:
                continue
            count += 1
            for item in row:
                payload = item if isinstance(item, bytes) else json.dumps(item, allow_nan=False).encode()
                value.update(b'B' if isinstance(item, bytes) else b'J')
                value.update(struct.pack('<Q', len(payload)))
                value.update(payload)
    value.update(struct.pack('<Q', count))
    return value.hexdigest()


def inspect_parent(parent):
    """Read only: never call pending_pairs/write_matching_complete on the parent."""
    parent = Path(parent).resolve()
    no_sidecars(parent / 'database.db')
    pairmark = prep.load(parent / 'pairs.complete')
    if pairmark.get('mode') is not None:
        raise ValueError('Augmentation requires an ordinary completed holdout parent, not another augmentation')
    files = {n: prep.digest(parent/n) for n in (*PARENT_METADATA, 'database.db')}
    complete, prepared = prep.load(parent / 'matching.complete'), prep.load(parent / 'preparation.complete')
    inputs = prep.load(parent / 'inputs.json')
    for filename, key in [('inputs.json', 'inputs_sha256'), ('frames.csv', 'frames_sha256'),
                          ('sources.csv', 'sources_sha256'), ('image_hashes.json', 'image_hashes_sha256')]:
        if files[filename] != prepared[key]:
            raise ValueError('Parent preparation metadata changed: '+filename)
    with immutable(parent/'database.db') as db:
        names = dict(db.execute('SELECT image_id,name FROM images'))
    base = read_pairs(parent/'candidate_pairs.txt', {n:i for i,n in names.items()})
    if (pairmark['manifest_hash'] != inputs['manifest_hash']
            or pairmark['candidate_sha256'] != files['candidate_pairs.txt']
            or pairmark['candidate_count'] != len(base)
            or pairmark['retrieval_function_sha256'] != prep.signature(inspect.getsource(prep.geometry._make_pairs))
            or prep.signature(pairmark['pair_options']) != prep.signature(prep.PAIR_OPTIONS)):
        raise ValueError('Parent candidate hash/implementation/options changed')
    if (complete.get('manifest_hash') != inputs['manifest_hash']
            or complete.get('database_sha256') != files['database.db']
            or complete.get('candidate_sha256') != files['candidate_pairs.txt']
            or complete.get('candidate_pairs') != len(base)
            or complete.get('feature_fingerprint') != prepared['feature_fingerprint']
            or complete.get('verification_policy') != prep.verification_policy()
            or complete.get('held_out_sources') != ['video7.mp4']
            or complete.get('initialized_from_existing_model') is not False
            or inputs.get('initialized_from_existing_model') is not False
            or inputs.get('inherited_xyz') is not False or inputs.get('inherited_camera_poses') is not False
            or prep.load(parent/'matching.request.json') != prep.matching_request(parent)):
        raise ValueError('Parent is not a complete immutable training-only matching stage')
    with immutable(parent/'database.db') as db:
        sources = {r['name']:r['source'] for r in inputs['records']}
        if set(names.values()) != set(sources) or any(s == 'video7.mp4' for s in sources.values()):
            raise ValueError('Parent includes non-training image endpoints')
        attempted = {p for p, in db.execute('SELECT pair_id FROM two_view_geometries')}
        if attempted != set(base):
            raise ValueError('Parent candidate verification is incomplete or contains unattributed geometry')
        extra = {}
        for pid, in db.execute('SELECT m.pair_id FROM matches m LEFT JOIN two_view_geometries t '
                              'ON t.pair_id=m.pair_id WHERE m.rows>0 AND t.pair_id IS NULL ORDER BY m.pair_id'):
            a, b = divmod(pid, prep.PAIR_BASE)
            if a not in names or b not in names or a >= b:
                raise ValueError('Raw positive pair contains non-training/invalid endpoints')
            extra[pid] = names[a]+' '+names[b]
    return dict(parent_stage=str(parent), parent_file_sha256=files,
                parent_feature_fingerprint=prepared['feature_fingerprint'],
                parent_candidate_count=len(base), added_count=len(extra), selection_policy=SELECTION), base, extra


def raw_transition_report(stage, lineage, extra):
    """Permit COLMAP's explicit failed-new-pair clear, never a new index mapping."""
    stage = Path(stage)
    changed = []
    with immutable(stage/'database.db') as db:
        parent_uri = (Path(lineage['parent_stage'])/'database.db').resolve().as_uri()+'?mode=ro&immutable=1'
        db.execute('ATTACH DATABASE ? AS original', (parent_uri,))
        if db.execute('SELECT COUNT(*) FROM matches m LEFT JOIN original.matches p USING(pair_id) '
                      'WHERE p.pair_id IS NULL').fetchone()[0]:
            raise ValueError('Raw pair indices contain an unexpected new row')
        query = ('SELECT p.pair_id,p.rows,p.cols,p.data,m.rows,m.cols,m.data,t.rows,t.cols,t.data,t.config '
                 'FROM original.matches p LEFT JOIN matches m USING(pair_id) '
                 'LEFT JOIN two_view_geometries t USING(pair_id) ORDER BY p.pair_id')
        for pid, before_n, before_c, before_b, after_n, after_c, after_b, n, c, b, config in db.execute(query):
            if (before_n,before_c,before_b) == (after_n,after_c,after_b):
                continue
            if (pid not in extra or before_n <= 0 or before_c != 2
                    or (after_n,after_c) != (0,2) or after_b not in (None,b'')
                    or (n,c) != (0,2) or b not in (None,b'') or config not in (0,1)):
                raise ValueError('Raw pair indices/bytes changed outside a recorded failed-new-pair clear')
            changed.append(dict(pair_id=pid, kind='native_failed_pair_cleared', before_rows=before_n,
                                after_rows=0, verified_inliers=0, two_view_config=config))
    return dict(before_sha256=lineage['raw_matches_sha256'],
                after_sha256=table_fingerprint(stage/'database.db','matches'),
                changed_pair_count=len(changed),
                kinds={'native_failed_pair_cleared':len(changed)}, changed_pairs=changed,
                inherited_and_non_candidate_raw_unchanged=True)


def augmentation_completion_fields(stage):
    mark = prep.load(Path(stage)/'pairs.complete')
    _, _, extra = inspect_parent(mark['augmentation']['parent_stage'])
    return dict(augmentation_sha256=mark['augmentation_sha256'],
                raw_matches_transition=raw_transition_report(stage,mark['augmentation'],extra))


def validate_augmentation_pairs(stage, mark=None):
    stage = Path(stage)
    mark = prep.load(stage/'pairs.complete') if mark is None else mark
    if mark.get('mode') != MODE:
        raise ValueError('Unsupported candidate augmentation mode')
    lineage = mark['augmentation']
    if mark.get('augmentation_sha256') != prep.signature(lineage):
        raise ValueError('Augmentation lineage signature changed')
    parent, base, extra = inspect_parent(lineage['parent_stage'])
    for key, expected in parent.items():
        if lineage.get(key) != expected:
            raise ValueError('Augmentation parent snapshot/selection changed: '+key)
    parent_path = Path(parent['parent_stage'])
    if any(prep.digest(stage/n) != parent['parent_file_sha256'][n] for n in COPIED_METADATA):
        raise ValueError('Augmentation changed complete sampled rows or feature/source provenance')
    parentmark = prep.load(parent_path/'pairs.complete')
    if (mark.get('manifest_hash') != parentmark['manifest_hash']
            or mark.get('candidate_sha256') != prep.digest(stage/'candidate_pairs.txt')
            or mark.get('retrieval_function_sha256') != parentmark['retrieval_function_sha256']
            or prep.signature(mark.get('pair_options')) != prep.signature(parentmark['pair_options'])
            or mark.get('idf_fit_sources') != 'training_only_base_plus_historical_raw_training_pair_cache'):
        raise ValueError('Augmented candidate policy/manifest/hash changed')
    pairs = prep.pair_ids(stage, stage/'candidate_pairs.txt')
    if set(pairs) != set(base) | set(extra) or len(pairs) != mark.get('candidate_count'):
        raise ValueError('Candidate union omits a positive raw pair or adds an unrelated pair')
    transitions = raw_transition_report(stage, lineage, extra)
    if table_fingerprint(stage/'database.db', 'two_view_geometries', set(base)) != lineage['inherited_geometry_sha256']:
        raise ValueError('Inherited reverified geometry changed')
    with prep.readonly(stage/'database.db') as db:
        if {p for p, in db.execute('SELECT pair_id FROM two_view_geometries')} - set(pairs):
            raise ValueError('Augmented database contains non-candidate geometry')
    request = prep.load(stage/'matching.request.json')
    if request != prep.matching_request(stage):
        raise ValueError('Augmentation matching request/provenance changed')
    if (stage/'matching.complete').exists():
        complete = prep.load(stage/'matching.complete')
        if (complete.get('augmentation_sha256') != mark['augmentation_sha256']
                or complete.get('database_sha256') != prep.digest(stage/'database.db')
                or complete.get('candidate_sha256') != mark['candidate_sha256']
                or complete.get('candidate_pairs') != len(pairs)
                or complete.get('raw_matches_transition') != transitions):
            raise ValueError('Completed augmentation changed; refusing resume/re-sign')
    return pairs


def prepare(parent, output):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    if output.is_relative_to(parent) or parent.is_relative_to(output):
        raise ValueError('Augmentation output must be separate from its immutable parent')
    if (output/'pairs.complete').exists():
        mark = prep.load(output/'pairs.complete')
        if mark.get('augmentation', {}).get('parent_stage') != str(parent):
            raise ValueError('Existing augmentation belongs to a different parent')
        prep.validate_prepared(output)
        validate_augmentation_pairs(output, mark)
        return mark['augmentation']
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Incomplete output is preserved; use a new empty augmentation stage')
    lineage, base, extra = inspect_parent(parent)
    lineage.update(raw_matches_sha256=table_fingerprint(parent/'database.db', 'matches'),
                   inherited_geometry_sha256=table_fingerprint(parent/'database.db', 'two_view_geometries'),
                   inherited_geometry_scope='Only this completed 16-source parent, reverified under the same pre-video7 K and options',
                   historical_candidate_scope='Raw pair availability has historical candidate-selection provenance; no claim that development/candidate history never saw video7.',
                   raw_transition_policy='Unchanged raw, except newly requested pairs may be cleared to zero with an empty undefined/degenerate two-view result. All inherited/noncandidate raw and inherited two-view rows stay byte-identical.',
                   old_17_source_two_view_geometry_imported=False, old_3d_geometry_imported=False)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(parent/'database.db', output/'database.db')
    if prep.digest(output/'database.db') != lineage['parent_file_sha256']['database.db']:
        raise ValueError('Database snapshot differs from the completed parent')
    for name in COPIED_METADATA:
        shutil.copy2(parent/name, output/name)
    (output/'images').mkdir()
    for row in prep.load(parent/'inputs.json')['records']:
        source, target = parent/'images'/row['name'], output/'images'/row['name']
        try:
            target.hardlink_to(source)
        except OSError:
            shutil.copy2(source, target)
    union = dict(base)
    union.update(extra)
    (output/'candidate_pairs.txt').write_text(''.join(union[pid]+'\n' for pid in sorted(union)), encoding='utf-8')
    mark = dict(prep.load(parent/'pairs.complete'), mode=MODE, augmentation=lineage,
                augmentation_sha256=prep.signature(lineage), candidate_count=len(union),
                candidate_sha256=prep.digest(output/'candidate_pairs.txt'),
                idf_fit_sources='training_only_base_plus_historical_raw_training_pair_cache')
    prep.save_json(output/'pairs.complete', mark)
    prep.save_json(output/'matching.request.json', prep.matching_request(output))
    prep.validate_prepared(output)
    pending = prep.pending_pairs(output)
    # These comparisons also reject a parent mutation occurring during copying.
    if {n:prep.digest(parent/n) for n in lineage['parent_file_sha256']} != lineage['parent_file_sha256']:
        raise ValueError('Parent changed during augmentation preparation')
    print(f'[augment] Preserved {len(base)} attempted pairs; {len(pending)} raw-positive training pairs pending', flush=True)
    return lineage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=DEFAULT_PARENT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--through', choices=('prepare', 'match'), default='prepare')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT/'.cache').resolve()):
        raise ValueError('CLI augmentation output must be inside this project .cache')
    result = prepare(args.parent, args.output)
    if args.through == 'match':
        result = prep.match(args.output)
    summary = {k:result[k] for k in ('parent_stage','parent_candidate_count','added_count','candidate_pairs',
                                    'usable_verified_pairs','database_sha256','augmentation_sha256') if k in result}
    if 'raw_matches_transition' in result:
        summary['raw_changes'] = {k:result['raw_matches_transition'][k] for k in ('before_sha256','after_sha256','changed_pair_count','kinds')}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
