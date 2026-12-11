"""JSON-only final road-network checks preserve the existing planner behavior."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
sys.path.insert(0,str(ROOT/'experiments'))
from phone_pair_tools.global_graph import build_walked_graph, plan_route
from builder.route_network import _retain_route_sources, source_roles, source_role_evidence
import check_runtime_network_20261204 as verifier
from check_runtime_network_20261204 import audit_network


def bundle(missing=False):
    frames=[dict(name=f'{s}_{i}.jpg',frame=i,time=i*.2,source=s,source_id=sid)
            for sid,s in enumerate(('walk.mp4','scan.mp4')) for i in range(3)]
    positions=[[0,0],[1,0],[2,0],[0,10],[1,10],[2,10]]
    valid=[True,not missing,True,True,True,True]
    g=build_walked_graph(positions,[0,.2,.4,2.4,2.6,2.8],valid=valid,
                         source_ids=[r['source'] for r in frames])
    samples=[dict(name=r['name'],source=r['source'],source_time_s=r['time'],frame=r['frame']) for r in frames]
    for n in g['nodes']:
        if n.get('sample_index') is not None:n.update(samples[n['sample_index']])
    roles=source_roles({'route_sources':['walk.mp4']},['walk.mp4','scan.mp4'],'walk.mp4')
    found={r['name'] for r,ok in zip(frames,valid) if ok}
    evidence=source_role_evidence(frames,found,roles)
    _retain_route_sources(g,roles['route_sources'],samples)
    g.update(roles,**evidence,primary_source='walk.mp4',source_videos=['walk.mp4'],
             start_node_id='n0',default_goal_node_id='n2',navigation_enabled=True,
             geometry_status='passed',destination_gap_s=0.,partial_coverage=missing)
    frozen=dict(roles,source_role_counts=evidence['source_role_counts'],
        source_role_coverage=evidence['source_coverage'],unknown_samples=evidence['unknown_samples'],
        training_sources=[dict(file=s) for s in roles['localization_sources']],
        route_video='walk.mp4',publication_input_sha256='fixture-identity',partial_coverage=missing)
    frozen_sha=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    g.update(map_frozen_sha256=frozen_sha,map_coordinates_sha256='coordinate-sha')
    publication=dict(frozen_sha256=frozen_sha,publication_input_sha256='fixture-identity')
    plan=plan_route(g,current_time_s=0.,goal_node_id='n2')
    kwargs=dict(frozen=frozen,frozen_sha256=frozen_sha,coordinates_sha256='coordinate-sha',publication=publication)
    return g,plan,kwargs


class RuntimeNetworkCheckTests(unittest.TestCase):
    def test_cli_reads_real_exported_json_bytes_without_modifying_inputs(self):
        g,p,kw=bundle()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);runtime=root/'runtime';runtime.mkdir()
            coordinates=dict(basis=[[1,0,0],[0,1,0]],origin=[0,0,0])
            data=json.dumps(coordinates,sort_keys=True).encode()
            (runtime/'coordinates.json').write_bytes(data)
            g['map_coordinates_sha256']=hashlib.sha256(data).hexdigest()
            for name,value in [('route_graph.json',g),('initial_plan.json',p),('candidate_plan.json',p),
                               ('frozen.json',kw['frozen']),('publication_result.json',kw['publication'])]:
                (runtime/name).write_text(json.dumps(value,sort_keys=True),encoding='utf-8')
            before={p.name:p.read_bytes() for p in runtime.iterdir()}
            output=root/'results/check.json'
            with patch.object(verifier,'ROOT',root):
                verifier.main(['--runtime',str(runtime),'--output',str(output)])
            result=json.loads(output.read_bytes())
            self.assertTrue(result['runtime_network_checks_passed'])
            self.assertEqual(result['actual_exported_projection']['basis'],coordinates['basis'])
            self.assertEqual(before,{p.name:p.read_bytes() for p in runtime.iterdir()})

    def test_declared_roles_and_all_recorded_segment_endpoints_are_checked(self):
        g,p,kw=bundle()
        result=audit_network(g,p,**kw)
        self.assertTrue(result['runtime_network_checks_passed'])
        self.assertEqual(result['component_count'],1)
        self.assertTrue(result['primary_AB']['reachable'])
        self.assertTrue(result['all_continuous_segment_endpoints_reach_B'])
        self.assertFalse(result['any_path_contains_unknown_bridge'])
        self.assertEqual(result['source_role_counts']['localization']['sources'],2)
        self.assertEqual(result['route_sources'],['walk.mp4'])

    def test_unknown_sample_index_bridge_is_reported_even_when_astar_can_cross(self):
        g,p,kw=bundle()
        for n in g['nodes']:
            if n['sample_index']>=1:n['sample_index']+=1
        g['unknown_samples']=[dict(sample_index=1,name='unknown.jpg',source='walk.mp4',source_time_s=.1,frame=10)]
        result=audit_network(g,p,**kw)
        self.assertTrue(result['primary_AB']['reachable'])
        self.assertFalse(result['runtime_network_checks_passed'])
        self.assertTrue(result['any_path_contains_unknown_bridge'])
        self.assertTrue(any('nonconsecutive_samples' in e['reasons'] for e in result['unsafe_observed_segments']))

    def test_preserved_unknown_gap_stays_disconnected_and_is_not_a_bridge(self):
        g,p,kw=bundle(missing=True)
        result=audit_network(g,p,**kw)
        self.assertFalse(result['runtime_network_checks_passed'])
        self.assertEqual(result['component_count'],2)
        self.assertFalse(result['primary_AB']['reachable'])
        self.assertFalse(result['all_continuous_segment_endpoints_reach_B'])
        self.assertFalse(result['any_path_contains_unknown_bridge'])
        self.assertEqual(result['break_counts']['invalid_pose'],1)

    def test_exact_zero_junction_requires_two_retained_observed_segments(self):
        g,p,kw=bundle(missing=True)
        g['nodes'][-1]['xy']=list(g['nodes'][0]['xy'])
        for n in g['nodes']:n['component']=0
        g['component_count']=1
        g['edges'].append(dict(id='jbad',source='n0',target='n2',kind='junction',cost=0.,
                               path_relative_xy=[g['nodes'][0]['xy']],candidate_id='missing'))
        p=plan_route(g,current_time_s=0.,goal_node_id='n2')
        result=audit_network(g,p,**kw)
        self.assertFalse(result['runtime_network_checks_passed'])
        self.assertIn('junction_missing_observed_evidence:jbad',result['errors'])

    def test_junction_cannot_borrow_unrelated_or_identical_observed_edge_ids(self):
        for target_edge in ('e1','e0'):
            with self.subTest(target_edge=target_edge):
                g,p,kw=bundle()
                g['junction_candidates'].append(dict(id='jbad',accepted=True,source_edge_id='e0',
                    target_edge_id=target_edge,junction_node_ids=['n0','n0']))
                g['edges'].append(dict(id='jbad',source='n0',target='n0',kind='junction',cost=0.,
                    path_relative_xy=[g['nodes'][0]['xy']],candidate_id='jbad'))
                result=audit_network(g,p,**kw)
                self.assertFalse(result['runtime_network_checks_passed'])
                self.assertIn('junction_missing_observed_evidence:jbad',result['errors'])

    def test_metadata_hash_and_saved_plan_disagreement_block_acceptance(self):
        g,p,kw=bundle()
        kw['frozen_sha256']='changed'
        result=audit_network(g,p,**kw)
        self.assertFalse(result['runtime_network_checks_passed'])
        self.assertIn('frozen_hash_mismatch',result['errors'])
        g,p,kw=bundle();p['cost']+=10.
        result=audit_network(g,p,**kw)
        self.assertFalse(result['runtime_network_checks_passed'])
        self.assertIn('saved_plan_disagrees_with_current_graph',result['errors'])

    def test_control_mode_cannot_be_mistaken_for_runtime_acceptance(self):
        g,p,kw=bundle()
        control=dict(route_sources=g['route_sources'],training_source_count=2,
                     all_training_sampled=6,all_training_registered=6)
        result=audit_network(g,p,control_summary=control)
        self.assertTrue(result['topology_checks_passed'])
        self.assertFalse(result['runtime_network_checks_passed'])
        self.assertTrue(result['diagnostic_only'])


if __name__=='__main__':unittest.main()
