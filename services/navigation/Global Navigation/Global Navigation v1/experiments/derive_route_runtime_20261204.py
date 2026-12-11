"""Derive road roles from an accepted runtime without recomputing localization.

Only route roles, publication identity, route graph and metadata bindings change.
All feature/point/patch/tree payloads retain their exact bytes. The supplemental
NPZ gets a new frozen hash member; no features or search trees are recomputed.
New directories only, no default-map switch, no overwrite/resume/re-sign.
"""
import argparse
import copy
import gc
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import sys
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
sys.path.insert(0,str(ROOT/'experiments'))
import publish_holdout_20261204 as pub
from phone_pair_tools.sift_cache import cache_key,load_sift_cache
from phone_pair_tools.supplemental_cache import descriptor_key,_current

PAYLOADS=('world.npy','global.npy','trees.flann','views.npy','ids.npy','offsets.npy')
COPY_RUNTIME=('orb_global.npz','refill_bank.npz','reference.png','coordinates.json','query_camera.json')
DEFAULT_PARENT=ROOT/'map/all_recordings_16_holdout_video7_20261204'
DEFAULT_STAGE=ROOT/'.cache/holdout_video7_20261204/publication/reconstruction'


def progress(phase):
    print(json.dumps(dict(phase=phase)),flush=True)


def copy_exact(src,dst):
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():raise FileExistsError(dst)
    shutil.copy2(src,dst)
    if pub.digest(src)!=pub.digest(dst):raise ValueError(f'Copy differs: {src}')


def compact_pose_digest(path):
    """Hash exactly export_runtime_map's pose-only images.bin representation."""
    digest=hashlib.sha256();size=Path(path).stat().st_size
    with Path(path).open('rb') as f:
        header=f.read(8);count,=struct.unpack('<Q',header);digest.update(header)
        for _ in range(count):
            pose=f.read(64)
            if len(pose)!=64:raise ValueError('Truncated image pose')
            digest.update(pose)
            while True:
                byte=f.read(1)
                if not byte:raise ValueError('Truncated image name')
                digest.update(byte)
                if byte==b'\0':break
            count2D,=struct.unpack('<Q',f.read(8))
            if f.tell()+count2D*24>size:raise ValueError('Truncated observations')
            f.seek(count2D*24,1);digest.update(struct.pack('<Q',0))
        if f.tell()!=size:raise ValueError('Trailing image bytes')
    return digest.hexdigest()


def verify_sift(directory,frozen_sha):
    directory=Path(directory)
    sources=pub.read_json(directory/'sources.json');meta=pub.read_json(directory/'index.json')
    if meta['key']!=cache_key({n:v[:2] for n,v in sources.items()},frozen_sha):
        raise ValueError('Parent SIFT identity does not match its frozen metadata')
    if set(meta['files'])!=set(PAYLOADS):raise ValueError('Unexpected SIFT payload inventory')
    for name in PAYLOADS:
        size,_,sha=meta['files'][name]
        if (directory/name).stat().st_size!=size or pub.digest(directory/name)!=sha:
            raise ValueError(f'SIFT payload checksum mismatch: {name}')
    return sources,meta


def rebind_sift(parent_runtime,child_runtime,old_frozen_sha,new_frozen_sha):
    source=Path(parent_runtime)/'sift';target=Path(child_runtime)/'sift'
    sources,meta=verify_sift(source,old_frozen_sha)
    target.mkdir()
    for name in PAYLOADS:copy_exact(source/name,target/name)
    copy_exact(source/'sources.json',target/'sources.json')
    changed=copy.deepcopy(meta)
    changed['key']=cache_key({n:v[:2] for n,v in sources.items()},new_frozen_sha)
    pub.save_json(target/'index.json',changed)
    verify_sift(target,new_frozen_sha)
    if {k:v for k,v in changed.items() if k!='key'}!={k:v for k,v in meta.items() if k!='key'}:
        raise ValueError('SIFT rebind changed nonidentity metadata')
    return dict(old_key=meta['key'],new_key=changed['key'],payload_sha256={n:meta['files'][n][2] for n in PAYLOADS})


def rewrite_npz_frozen(src,dst,old_sha,new_sha):
    """Copy original NPY member bytes, replacing only the manifest hash scalar."""
    if Path(dst).exists():raise FileExistsError(dst)
    unchanged={}
    with zipfile.ZipFile(src) as source,zipfile.ZipFile(dst,'x') as target:
        names=source.namelist()
        if len(names)!=len(set(names)) or 'frozen_sha256.npy' not in names:
            raise ValueError('Invalid supplemental bank member inventory')
        old=np.load(io.BytesIO(source.read('frozen_sha256.npy')),allow_pickle=False)
        if old.shape!=() or str(old.item())!=old_sha:
            raise ValueError('Supplemental bank belongs to a different frozen map')
        for item in source.infolist():
            data=source.read(item.filename)
            if item.filename=='frozen_sha256.npy':
                buffer=io.BytesIO();np.save(buffer,np.array(new_sha),allow_pickle=False);data=buffer.getvalue()
            else:unchanged[item.filename]=hashlib.sha256(data).hexdigest()
            target.writestr(item,data)
    with zipfile.ZipFile(dst) as target:
        for name,sha in unchanged.items():
            if hashlib.sha256(target.read(name)).hexdigest()!=sha:
                raise ValueError('Supplemental numeric payload changed')
    return unchanged


def validate_parent(runtime,stage):
    progress('validate_parent_seal_geometry_features_and_training_manifest')
    publication=pub.read_json(stage/'publication_audit.json')
    frozen=pub.verify_frozen(stage,publication)
    pub.verify_stage(stage,publication)
    if frozen.get('publication_audit')!=publication:
        raise ValueError('Sealed frozen metadata does not bind the parent publication audit')
    for name in COPY_RUNTIME+('frozen.json','supplemental.npz'):
        if pub.digest(runtime/name)!=pub.digest(stage/name):
            raise ValueError(f'Parent runtime differs from sealed build asset: {name}')
    parent_result=pub.read_json(runtime/'publication_result.json')
    if (parent_result!=pub.read_json(stage/'publication_result.json') or
            parent_result.get('publication_input_sha256')!=publication['publication_input_sha256'] or
            parent_result.get('frozen_sha256')!=pub.digest(stage/'frozen.json')):
        raise ValueError('Parent runtime publication result is not bound to this stage')
    records=pub.read_manifest(stage/'frames.csv')
    inputs=pub.read_json(stage/'inputs.json')
    sources,hashes=pub.source_gate(pub.INVENTORY,inputs,records)
    if dict(zip([p.name for p in sources],hashes))!=publication['video_sha256']:
        raise ValueError('Original training video fingerprints changed')
    if (frozen.get('held_out_sources')!=['video7.mp4'] or frozen.get('video7_is_training') is not False or
            set(frozen['localization_sources'])!=pub.TRAINING_SOURCES):
        raise ValueError('Parent is not the complete strict sixteen-source training map')
    if (pub.digest(runtime/'sparse/0/cameras.bin')!=pub.digest(stage/'sparse/0/cameras.bin') or
            pub.digest(runtime/'sparse/0/images.bin')!=compact_pose_digest(stage/'sparse/0/images.bin')):
        raise ValueError('Runtime reference poses/cameras differ from full sealed geometry')
    prior=pub.query_prior(inputs)
    if pub.json_bytes(prior)!=(runtime/'query_camera.json').read_bytes():
        raise ValueError('Query camera prior changed')
    frozen_sha=pub.digest(runtime/'frozen.json')
    sift_sources,meta=verify_sift(runtime/'sift',frozen_sha)
    source_paths={'database.db':stage/'database.db',**{p.name:p for p in (stage/'sparse/0').glob('*.bin')}}
    if set(sift_sources)!=set(source_paths):raise ValueError('SIFT sources omit original raw/model inputs')
    for name,(size,_,sha) in sift_sources.items():
        path=source_paths[name]
        if path.stat().st_size!=size or pub.digest(path)!=sha:
            raise ValueError(f'SIFT source differs from original geometry/features: {name}')
    directory=stage/'localization_cache/sift'/meta['key'][:20]
    generation=(directory/'current').read_text(encoding='ascii').strip()
    if len(generation)!=32 or any(c not in '0123456789abcdef' for c in generation):
        raise ValueError('Invalid original SIFT generation')
    if pub.read_json(directory/generation/'index.json')!=meta:
        raise ValueError('Parent runtime SIFT index differs from its build generation')
    for name in PAYLOADS:
        if pub.digest(directory/generation/name)!=meta['files'][name][2]:
            raise ValueError('Parent build SIFT payload changed')
    graph=pub.read_json(runtime/'route_graph.json')
    if (graph.get('navigation_enabled') is not True or graph.get('geometry_status')!='passed' or
            graph.get('map_frozen_sha256')!=frozen_sha or
            graph.get('map_coordinates_sha256')!=pub.digest(runtime/'coordinates.json')):
        raise ValueError('Parent road graph was not exported from this accepted runtime')
    if any(graph.get(k)!=frozen.get(k) for k in ('route_sources','localization_sources','unknown_samples')):
        raise ValueError('Parent road roles/unknown accounting disagree')
    watched={str(p):pub.digest(p) for p in runtime.rglob('*') if p.is_file()}
    watched.update({str(stage/n):pub.digest(stage/n) for n in ('frozen.json','frozen_publication.json','publication_audit.json','publication_result.json','frames.csv','sources.csv','database.db')})
    watched.update({str(stage/'sparse/0'/n):sha for n,sha in publication['model_file_sha256'].items()})
    return publication,frozen,records,watched


def derived_metadata(parent,frozen,records,watched,route_sources):
    registered={r[0] for r in records}-{r['name'] for r in frozen['unknown_samples']}
    roles=pub.route_metadata(records,registered,route_sources)
    if roles['localization_sources']!=frozen['localization_sources'] or roles['unknown_samples']!=frozen['unknown_samples']:
        raise ValueError('Road-role change must retain every training and unknown sample')
    identity=dict(schema='route_role_derivation_v1',parent_publication_input_sha256=parent['publication_input_sha256'],
        parent_file_sha256=watched,route_roles=roles,geometry_unchanged=True,
        coordinates_unchanged=True,query_camera_unchanged=True,training_sources_unchanged=True)
    child=copy.deepcopy(parent)
    child.update(roles,publication_input_sha256=pub.signature(identity),route_derivation=identity,
        independent_validation_performed=False,default_pointer_changed=False)
    info=copy.deepcopy(frozen)
    info.update(roles,publication_input_sha256=child['publication_input_sha256'],publication_audit=child,
        route_derivation=identity,independent_validation_performed=False,
        coverage_warning='Road-role-only derivative of the accepted sixteen-source geometry. Declared route sources contribute observed camera centerlines; unobserved gaps remain disconnected. No free-space or localization-accuracy claim; video7 is excluded from training, roads and calibration.')
    return child,info,registered


def run(parent_runtime,parent_stage,stage,output,*,route_sources=None,check_only=False):
    paths=[Path(p).resolve() for p in (parent_runtime,parent_stage,stage,output)]
    parent_runtime,parent_stage,stage,output=paths
    if len(set(paths))!=4:raise ValueError('Parent and child paths must be distinct')
    final_output=output
    ready=stage.parent/'runtime-ready'
    if ready.exists():raise FileExistsError('Incomplete runtime-ready is preserved; choose a new stage')
    for child in (stage,output):
        if child.exists():raise FileExistsError('Use new output/stage directories; existing work is preserved')
        if any(child==p or child.is_relative_to(p) or p.is_relative_to(child) for p in paths if p!=child):
            raise ValueError('Parent/child stage/runtime directories must not overlap')
    parent,frozen,records,watched=validate_parent(parent_runtime,parent_stage)
    requested=route_sources if route_sources is not None else [s for s in frozen['localization_sources'] if s!='map_tv.mp4']
    if set(requested)!=(pub.TRAINING_SOURCES-{'map_tv.mp4'}):
        raise ValueError('This experiment requires exactly all fifteen training roads except map_tv.mp4')
    child,info,registered=derived_metadata(parent,frozen,records,watched,requested)
    if check_only:
        print(json.dumps(dict(checked=True,new_identity=child['publication_input_sha256'],route_sources=requested)),flush=True)
        return
    output=ready
    progress('copy_unchanged_geometry_and_seal_new_road_role_metadata')
    (stage/'sparse/0').mkdir(parents=True);output.mkdir(parents=True)
    for path in (parent_stage/'sparse/0').iterdir():
        if path.is_file():copy_exact(path,stage/'sparse/0'/path.name)
    for name in ('database.db','frames.csv',*pub.ORIGIN_FILES,'query_camera.json'):
        copy_exact(parent_stage/name,stage/name)
    (stage/'images').mkdir()
    for name in parent['cache_input_hashes']['sampled_image_sha256']:
        source=parent_stage/'images'/name;target=stage/'images'/name
        try:target.hardlink_to(source)
        except OSError:shutil.copy2(source,target)
    pub.save_json(stage/'publication_audit.json',child)
    pub.save_json(stage/'reviewed_candidate_audit.json',child['independent_audit'])
    pub.save_json(stage/'frozen.json',info)
    pub.seal_frozen(stage,child);pub.verify_frozen(stage,child)
    copy_exact(stage/'frozen.json',output/'frozen.json')
    for name in COPY_RUNTIME:copy_exact(parent_runtime/name,output/name)
    for name in ('cameras.bin','images.bin'):copy_exact(parent_runtime/'sparse/0'/name,output/'sparse/0'/name)
    new_sha=pub.digest(output/'frozen.json');old_sha=pub.digest(parent_runtime/'frozen.json')
    progress('rebind_existing_localization_assets_without_feature_or_tree_rebuild')
    binding=rebind_sift(parent_runtime,output,old_sha,new_sha)
    members=rewrite_npz_frozen(parent_runtime/'supplemental.npz',output/'supplemental.npz',old_sha,new_sha)
    shutil.copytree(parent_runtime/'supplemental',output/'supplemental',copy_function=shutil.copy2)
    # Validate native compatibility using the existing runtime loaders; never build.
    loaded=load_sift_cache(output);del loaded;gc.collect()
    with np.load(output/'supplemental.npz',allow_pickle=False) as bank:
        descriptors=np.ascontiguousarray(bank['desc'],dtype=np.float32)
    tree,path=_current(output/'supplemental',descriptor_key(descriptors),descriptors)
    del tree,descriptors;gc.collect()
    progress('build_and_validate_new_observed_road_graph')
    from builder.route_network import build_network
    graph,plan=build_network(stage,output)
    import pycolmap as pc
    rec=pc.Reconstruction(stage/'sparse/0')
    pub.geometry_gate(rec,records,[Path(r['file']) for r in info['training_sources']])
    checked=pub.validate_route_network(graph,records,registered,reconstruction=rec,
        coordinates=pub.read_json(output/'coordinates.json'),route_sources=requested)
    del rec;gc.collect()
    if not graph['navigation_enabled'] or graph['geometry_status']!='passed':
        raise ValueError('Derived road graph failed unchanged geometry guards')
    result=dict(checked,component_count=graph['component_count'],initial_plan_reachable=plan['reachable'],
        initial_plan_reason=plan['reason'],initial_plan_cost=plan['cost'],partial_coverage=info['partial_coverage'],
        training_sources=sorted(pub.TRAINING_SOURCES),held_out_sources=['video7.mp4'],
        independent_validation_performed=False,query_camera_sha256=child['query_camera_sha256'],
        frozen_sha256=new_sha,completed_solver=child['completed_solver'],
        **{k:child[k] for k in pub.ROUTE_METADATA_KEYS},
        publication_input_sha256=child['publication_input_sha256'],default_pointer_changed=False,
        publication_method='route_role_only_derivative; no new geometry or localization payload',
        parent_publication_input_sha256=parent['publication_input_sha256'])
    pub.save_json(output/'publication_result.json',result);pub.save_json(stage/'publication_result.json',result)
    progress('verify_parent_unchanged_and_child_asset_bindings')
    for path,sha in watched.items():
        if pub.digest(Path(path))!=sha:raise ValueError(f'Parent changed during derivation: {path}')
    pub.verify_stage(stage,child);pub.verify_frozen(stage,child)
    payload={n:pub.digest(output/n) for n in COPY_RUNTIME}
    payload.update({'sparse/0/'+n:pub.digest(output/'sparse/0'/n) for n in ('cameras.bin','images.bin')})
    payload.update({str(p.relative_to(output)):pub.digest(p) for p in (output/'supplemental').iterdir() if p.is_file()})
    for name,sha in payload.items():
        if sha!=pub.digest(parent_runtime/name):raise ValueError('Geometry-only runtime payload changed')
    from phone_pair_tools.map_store import read_map
    read_map(output)
    # A partial map never occupies the final runtime path. All checks above run
    # on a separate staging directory; failures preserve it for inspection.
    if final_output.exists():raise FileExistsError('Final runtime appeared during derivation')
    final_output.parent.mkdir(parents=True,exist_ok=True)
    output.rename(final_output);output=final_output
    completion=dict(phase='route_role_derivation_complete',parent_runtime=str(parent_runtime),parent_stage=str(parent_stage),
        parent_file_sha256=watched,child_publication_input_sha256=child['publication_input_sha256'],
        runtime=str(output),stage=str(stage),unchanged_runtime_payload_sha256=payload,
        unchanged_sift_payload_sha256=binding['payload_sha256'],sift_rebinding=binding,
        unchanged_supplemental_npy_member_sha256=members,
        runtime_file_sha256={str(p.relative_to(output)):pub.digest(p) for p in output.rglob('*') if p.is_file()},
        no_geometry_reconstruction=True,no_feature_extraction=True,no_index_tree_rebuild=True,
        default_pointer_changed=False,video7_used_for_geometry_roads_or_calibration=False)
    pub.save_json(stage/'derivation.complete.json',completion)
    print(json.dumps(dict(runtime=str(output),registered=len(registered),route_sources=requested,
        component_count=graph['component_count'],AB_reachable=plan['reachable'],default_pointer_changed=False)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-runtime',type=Path,default=DEFAULT_PARENT)
    parser.add_argument('--parent-stage',type=Path,default=DEFAULT_STAGE)
    parser.add_argument('--stage',type=Path,default=ROOT/'.cache/holdout_video7_20261204/publication_roads15/reconstruction')
    parser.add_argument('--output',type=Path,default=ROOT/'map/all_recordings_16_holdout_video7_roads15_20261204')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    run(args.parent_runtime,args.parent_stage,args.stage,args.output,check_only=args.check_only)


if __name__=='__main__':main()
