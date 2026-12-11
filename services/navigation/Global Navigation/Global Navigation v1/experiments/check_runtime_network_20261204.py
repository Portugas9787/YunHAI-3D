"""Read-only JSON checks of exported road roles, connectivity and A* gap safety.

No COLMAP model, feature index, reconstruction, map switch or graph mutation.
Control mode cannot stand in for checking an actual exported runtime.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from phone_pair_tools.global_graph import plan_route


def _same_plan(saved, actual):
    if saved.get('reachable') != actual['reachable'] or saved.get('reason') != actual['reason']:
        return False
    if actual['reachable']:
        try:
            if not math.isclose(float(saved['cost']),float(actual['cost']),rel_tol=1e-9,abs_tol=1e-9):
                return False
        except (KeyError,TypeError,ValueError):
            return False
    return saved.get('chosen_edges',[]) == actual['chosen_edges']


def audit_network(graph, saved_plan, *, frozen=None, frozen_sha256=None,
                  coordinates_sha256=None, publication=None, control_summary=None,
                  saved_candidate=None):
    """Inspect actual graph JSON and invoke the unchanged planner for every endpoint."""
    control=control_summary is not None
    errors=[]
    nodes={n['id']:n for n in graph['nodes']}
    edges={e['id']:e for e in graph['edges']}
    if not nodes or len(nodes)!=len(graph['nodes']) or len(edges)!=len(graph['edges']):
        raise ValueError('Graph is empty or contains duplicate node/edge IDs')
    adjacency={n:[] for n in nodes}
    groups=defaultdict(list)
    for e in edges.values():
        if e['source'] not in nodes or e['target'] not in nodes:
            raise ValueError('Edge endpoint is missing')
        cost=float(e['cost'])
        if not math.isfinite(cost) or cost<0:
            raise ValueError('Invalid edge cost: refusing to invoke A*')
        a,b=nodes[e['source']],nodes[e['target']]
        if not all(math.isfinite(float(v)) for n in (a,b) for v in n['xy']):
            raise ValueError('Nonfinite graph coordinate')
        adjacency[e['source']].append(e['target']);adjacency[e['target']].append(e['source'])
        if e['kind']=='observed':
            groups[e['observed_edge_id']].append(e)
            expected=math.dist(a['xy'],b['xy'])
            if (e['path_relative_xy'] != [a['xy'],b['xy']]
                    or not math.isclose(cost,expected,rel_tol=1e-8,abs_tol=1e-9)):
                errors.append('observed_edge_geometry_mismatch:'+e['id'])
        elif e['kind']=='junction':
            if cost!=0 or math.dist(a['xy'],b['xy'])>1e-9:
                errors.append('junction_is_not_an_exact_crossing:'+e['id'])
        else:
            raise ValueError('Unsupported edge kind')

    component_by_node={};components=[]
    for n in graph['nodes']:
        if n['id'] in component_by_node:continue
        ident=len(components);pending=[n['id']];component_by_node[n['id']]=ident;members=[]
        while pending:
            current=pending.pop();members.append(current)
            for other in adjacency[current]:
                if other not in component_by_node:
                    component_by_node[other]=ident;pending.append(other)
        originals=[nodes[i] for i in members if nodes[i].get('sample_index') is not None]
        sources={}
        for source in sorted({n['source_id'] for n in originals}):
            rows=[n for n in originals if n['source_id']==source]
            sources[source]=dict(registered=len(rows),time_range_s=[min(n['source_time_s'] for n in rows),max(n['source_time_s'] for n in rows)])
        components.append(dict(component=ident,nodes=len(members),original_observations=len(originals),sources=sources))
    declared=defaultdict(set);computed=defaultdict(set)
    for n in graph['nodes']:
        declared[n.get('component')].add(n['id']);computed[component_by_node[n['id']]].add(n['id'])
    if (graph.get('component_count')!=len(components)
            or {frozenset(x) for x in declared.values()}!={frozenset(x) for x in computed.values()}):
        errors.append('stored_components_disagree_with_edges')

    unknown=graph.get('unknown_samples',[])
    unknown_indices={r['sample_index'] for r in unknown if isinstance(r.get('sample_index'),int)}
    # A diagnostic control may only retain unknown index evidence in breaks.
    unknown_indices.update(b['sample_index'] for b in graph.get('all_localization_breaks',graph.get('all_training_break_evidence',graph['breaks']))
                           if b['reason']=='invalid_pose' and isinstance(b.get('sample_index'),int))
    unsafe=[]
    for ident,parts in groups.items():
        ids={e[k] for e in parts for k in ('source','target')}
        ends=sorted((nodes[i] for i in ids if nodes[i].get('sample_index') is not None),key=lambda n:n['sample_index'])
        reasons=[]
        if len(ends)!=2:
            reasons.append('not_two_original_endpoints')
        else:
            a,b=ends;ia,ib=a['sample_index'],b['sample_index']
            if ib!=ia+1:reasons.append('nonconsecutive_samples')
            if a['source_id']!=b['source_id']:reasons.append('recording_boundary')
            if a['walk_id']!=b['walk_id']:reasons.append('walk_boundary')
            if any(ia<=i<=ib for i in unknown_indices):reasons.append('known_unknown_sample')
            dt=b['time_s']-a['time_s']
            limit=graph['config'].get('source_max_time_gap_s',{}).get(a['source_id'],graph['config']['max_time_gap_s'])
            if not 0<dt<=limit+1e-9:reasons.append('unsupported_time_gap')
            if not math.isclose(sum(e['cost'] for e in parts),math.dist(a['xy'],b['xy']),rel_tol=1e-8,abs_tol=1e-9):
                reasons.append('split_edge_length_changed')
        if reasons:
            unsafe.append(dict(observed_edge_id=ident,reasons=reasons,endpoints=[n.get('name',n['id']) for n in ends],
                               sample_indices=[n['sample_index'] for n in ends]))
    unsafe_by_id={r['observed_edge_id']:r for r in unsafe}
    group_nodes={i:{e[k] for e in parts for k in ('source','target')} for i,parts in groups.items()}
    candidates={c['id']:c for c in graph.get('junction_candidates',[])}
    unsafe_junctions=[]
    for e in edges.values():
        if e['kind']!='junction':continue
        c=candidates.get(e.get('candidate_id'),{})
        left,right=c.get('source_edge_id'),c.get('target_edge_id')
        a,b=group_nodes.get(left,set()),group_nodes.get(right,set())
        supported=(left!=right and ((e['source'] in a and e['target'] in b)
                                    or (e['source'] in b and e['target'] in a)))
        if (not c.get('accepted') or not supported
                or set(c.get('junction_node_ids',[]))!={e['source'],e['target']}):
            errors.append('junction_missing_observed_evidence:'+e['id'])
            unsafe_junctions.append(e['id'])

    start=nodes[graph['start_node_id']];goal=nodes[graph['default_goal_node_id']]
    def assess_plan(node):
        p=plan_route(graph,current_time_s=node['time_s'],goal_node_id=goal['id'])
        observed={edges[e]['observed_edge_id'] for e in p['chosen_edges'] if edges[e]['kind']=='observed'}
        flagged=[unsafe_by_id[i] for i in sorted(observed & unsafe_by_id.keys())]
        return p,dict(start_node_id=node['id'],name=node.get('name'),reachable=p['reachable'],reason=p['reason'],cost=p['cost'],
            chosen_edge_count=len(p['chosen_edges']),unsafe_observed_segments=flagged,
            unsafe_junction_edges=[e for e in p['chosen_edges'] if e in unsafe_junctions],
            contains_unknown_bridge=any({'nonconsecutive_samples','known_unknown_sample'} & set(x['reasons']) for x in flagged))
    candidate,AB=assess_plan(start)
    AB.update(goal_node_id=goal['id'],goal_name=goal.get('name'))
    walks=defaultdict(list)
    for n in nodes.values():
        if n.get('sample_index') is not None:walks[n['walk_id']].append(n)
    segments=[];all_plans=[AB]
    for walk,ns in sorted(walks.items()):
        ns.sort(key=lambda n:n['sample_index'])
        if len({n['source_id'] for n in ns})!=1:errors.append('walk_contains_multiple_sources:'+str(walk))
        checks=[assess_plan(n)[1] for n in (ns[0],ns[-1])]
        all_plans.extend(checks)
        segments.append(dict(walk_id=walk,source=ns[0]['source_id'],registered=len(ns),
            time_range_s=[ns[0]['source_time_s'],ns[-1]['source_time_s']],
            components=sorted({component_by_node[n['id']] for n in ns}),
            both_endpoints_reach_B=all(p['reachable'] for p in checks),endpoint_plans=checks))
    expected=candidate
    if not control and not graph.get('navigation_enabled',False):
        expected=dict(candidate,reachable=False,reason='map_invalid',cost=None,chosen_edges=[])
    if not _same_plan(saved_plan,expected):errors.append('saved_plan_disagrees_with_current_graph')
    if saved_candidate is not None and not _same_plan(saved_candidate,candidate):
        errors.append('saved_candidate_disagrees_with_current_graph')
    if start.get('source_id')!=graph['primary_source'] or goal.get('source_id')!=graph['primary_source']:
        errors.append('primary_endpoints_have_wrong_source')
    primary=sorted((n for n in nodes.values() if n.get('sample_index') is not None and n['source_id']==graph['primary_source']),key=lambda n:n['sample_index'])
    if not primary or (start['id'],goal['id'])!=(primary[0]['id'],primary[-1]['id']):
        errors.append('primary_endpoints_are_not_first_and_last_registered')

    topology_errors=list(errors)
    routes=graph.get('route_sources',graph.get('source_videos',[]))
    localization=graph.get('localization_sources',graph.get('training_sources',[]))
    if not control:
        if frozen is None or publication is None:errors.append('runtime_metadata_missing')
        else:
            for key in ('localization_sources','route_sources','localization_only_sources','source_role_counts','unknown_samples'):
                if graph.get(key)!=frozen.get(key):errors.append('role_metadata_mismatch:'+key)
            if graph.get('source_coverage')!=frozen.get('source_role_coverage'):
                errors.append('role_metadata_mismatch:source_coverage')
            if ([x['file'] for x in frozen.get('training_sources',[])]!=localization
                    or frozen.get('route_video')!=graph['primary_source']
                    or graph.get('source_videos')!=routes):
                errors.append('training_or_road_inventory_mismatch')
            if (not isinstance(routes,list) or not routes or len(set(routes))!=len(routes)
                    or graph['primary_source'] not in routes or not set(routes)<=set(localization)
                    or graph.get('localization_only_sources')!=[s for s in localization if s not in routes]):
                errors.append('invalid_source_role_partition')
            if graph.get('map_frozen_sha256')!=frozen_sha256 or publication.get('frozen_sha256')!=frozen_sha256:
                errors.append('frozen_hash_mismatch')
            if graph.get('map_coordinates_sha256')!=coordinates_sha256:errors.append('coordinates_hash_mismatch')
            if publication.get('publication_input_sha256')!=frozen.get('publication_input_sha256'):
                errors.append('publication_identity_mismatch')
            coverage=graph.get('source_coverage',[])
            for role,names in (('localization',localization),('route',routes),('localization_only',graph.get('localization_only_sources',[]))):
                rows=[r for r in coverage if r['source'] in names]
                expected_counts=dict(sources=len(names),**{k:sum(r[k] for r in rows) for k in ('sampled','registered','unknown')})
                if graph.get('source_role_counts',{}).get(role)!=expected_counts:errors.append('invalid_role_counts:'+role)
            if (sum(r['unknown'] for r in coverage)!=len(unknown)
                    or any(r['sampled']!=r['registered']+r['unknown'] for r in coverage)):
                errors.append('unknown_accounting_mismatch')
            originals=Counter(n['source_id'] for n in nodes.values() if n.get('sample_index') is not None)
            for r in coverage:
                if r['source'] in routes and originals[r['source']]!=r['registered']:
                    errors.append('route_registered_count_mismatch:'+r['source'])
            if unknown and not frozen.get('partial_coverage'):errors.append('unknown_coverage_not_declared_partial')
    elif control_summary.get('route_sources')!=routes:
        errors.append('control_route_sources_mismatch')
    if any(n.get('source_id') not in routes for n in nodes.values()):errors.append('localization_only_node_in_road_graph')
    any_bridge=any(p['contains_unknown_bridge'] for p in all_plans)
    any_unsafe=any(p['unsafe_observed_segments'] or p['unsafe_junction_edges'] for p in all_plans)
    endpoints_reach=all(s['both_endpoints_reach_B'] for s in segments)
    topology_ok=not topology_errors and not unsafe and len(components)==1 and AB['reachable'] and endpoints_reach
    runtime_ok=(not control and topology_ok and not errors and graph.get('navigation_enabled') is True
                and graph.get('geometry_status')=='passed' and not any_unsafe)
    return dict(diagnostic_only=control,runtime_network_checks_passed=runtime_ok,topology_checks_passed=topology_ok,
        errors=errors,localization_sources=localization,route_sources=routes,
        localization_only_sources=graph.get('localization_only_sources',[]),source_role_counts=graph.get('source_role_counts'),
        unknown_samples=unknown,unknown_sample_indices=sorted(unknown_indices),
        unknown_sample_details_available='unknown_samples' in graph,
        component_count=len(components),components=components,
        nodes=len(nodes),edges=len(edges),break_counts=dict(Counter(b['reason'] for b in graph['breaks'])),
        all_localization_break_counts=dict(Counter(b['reason'] for b in graph.get('all_localization_breaks',graph.get('all_training_break_evidence',graph['breaks'])))),
        unsafe_observed_segments=unsafe,unsafe_junction_edges=unsafe_junctions,primary_AB=AB,continuous_segments=segments,
        all_continuous_segment_endpoints_reach_B=endpoints_reach,
        any_path_contains_unknown_bridge=any_bridge,any_path_contains_unsafe_edge=any_unsafe,
        any_path_contains_unsafe_observed_segment=any(p['unsafe_observed_segments'] for p in all_plans),
        any_path_contains_unsafe_junction=any(p['unsafe_junction_edges'] for p in all_plans),
        geometry_status=graph.get('geometry_status',graph.get('map_status')),navigation_enabled=graph.get('navigation_enabled',False),
        coordinates_sha256=coordinates_sha256,frozen_sha256=frozen_sha256,
        limitations=['JSON consistency and existing-graph A* only; no raw model, landmark, source-video or ground-truth re-audit.',
                    'Reachability is recorded-centerline connectivity, not free-space clearance or independent localization accuracy.',
                    'Control mode never constitutes runtime acceptance. No graph, coordinate, gap or map pointer is modified.'])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--runtime',type=Path,help='Exported runtime containing route_graph/initial_plan/frozen/coordinates/publication_result JSON')
    mode.add_argument('--control',type=Path,help='Existing diagnostic control folder containing diagnostic_graph/candidate_plan/summary JSON')
    parser.add_argument('--output',type=Path,required=True,help='New JSON report under results/; input files remain untouched')
    args=parser.parse_args(argv)
    output=args.output.resolve();results=(ROOT/'results').resolve()
    folder=(args.runtime or args.control).resolve()
    if not output.is_relative_to(results) or output==results:
        raise ValueError('Report must be a separate file below results/')
    if output.exists():raise FileExistsError('Use a new report filename; prior reports are preserved')
    watched={}
    def read(name):
        p=folder/name;data=p.read_bytes();watched[str(p)]=hashlib.sha256(data).hexdigest()
        return json.loads(data)
    if args.runtime:
        graph=read('route_graph.json');plan=read('initial_plan.json');frozen=read('frozen.json');coordinates=read('coordinates.json')
        publication=read('publication_result.json')
        candidate=read('candidate_plan.json') if (folder/'candidate_plan.json').exists() else None
        report=audit_network(graph,plan,frozen=frozen,publication=publication,saved_candidate=candidate,
            frozen_sha256=watched[str(folder/'frozen.json')],coordinates_sha256=watched[str(folder/'coordinates.json')])
        report['actual_exported_projection']={k:coordinates.get(k) for k in ('basis','origin','vertical')}
    else:
        graph=read('diagnostic_graph.json');plan=read('candidate_plan.json');summary=read('summary.json')
        report=audit_network(graph,plan,control_summary=summary)
    for name,sha in watched.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=sha:raise ValueError('Input JSON changed during verification')
    report['inputs']=dict(mode='runtime' if args.runtime else 'diagnostic_control',directory=str(folder),file_sha256=watched)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(output=str(output),runtime_network_checks_passed=report['runtime_network_checks_passed'],
        topology_checks_passed=report['topology_checks_passed'],components=report['component_count'],
        AB_reachable=report['primary_AB']['reachable'],all_segment_endpoints_reach_B=report['all_continuous_segment_endpoints_reach_B'],
        any_path_contains_unknown_bridge=report['any_path_contains_unknown_bridge'],break_counts=report['break_counts'],errors=report['errors']),ensure_ascii=False,indent=2))
    if not (report['runtime_network_checks_passed'] if args.runtime else report['topology_checks_passed']):
        raise SystemExit(1)


if __name__=='__main__':main()
