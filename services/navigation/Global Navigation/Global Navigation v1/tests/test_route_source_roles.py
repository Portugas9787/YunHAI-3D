"""Actual small COLMAP models distinguish mapping inputs from road sources."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
sys.path.insert(0, str(ROOT / 'experiments'))
from builder.route_network import build_network

ABSENT = object()


def fixture(root, route_sources=ABSENT, *, count=3, bad_reference=False):
    stage, dest = root / 'stage', root / 'runtime'
    (stage / 'sparse/0').mkdir(parents=True)
    dest.mkdir()
    sources = ['route_sample1.mp4'] + [f'reference_{i}.mp4' for i in range(1, count)]
    rec = pc.Reconstruction()
    rec.add_camera_with_trivial_rig(pc.Camera(camera_id=1, model='SIMPLE_PINHOLE', width=960, height=540, params=[800,480,270]))
    rows = []
    for sid, source in enumerate(sources):
        total = 101 if bad_reference and sid == count-1 else 9
        for i in range(total):
            name = f's{sid}_{i:04d}.jpg'
            rows.append(dict(name=name, frame=i, time=i*.2, source=source, source_id=sid))
            im = pc.Image(image_id=len(rows), camera_id=1, name=name)
            unknown = (sid == 0 and i == 4) or (sid == count-1 and i == 7 and not bad_reference)
            if unknown:
                rec.add_image_with_trivial_frame(im)
            else:
                x = i*.1
                if bad_reference and sid == count-1 and 30 <= i < 70:
                    x += 100.
                center = np.array([x, sid*3., 0.])
                rec.add_image_with_trivial_frame(im, pc.Rigid3d(pc.Rotation3d(), -center))
    rec.write(stage / 'sparse/0')
    with (stage / 'frames.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=['name','frame','time','source','source_id'])
        writer.writeheader(); writer.writerows(rows)
    manifest = dict(route_video=sources[0])
    if route_sources is not ABSENT:
        manifest['route_sources'] = route_sources
    (dest / 'frozen.json').write_text(json.dumps(manifest), encoding='utf-8')
    coordinates = dict(basis=[[1,0,0],[0,1,0]], origin=[0,0,0])
    (dest / 'coordinates.json').write_text(json.dumps(coordinates), encoding='utf-8')
    return stage, dest, rec, rows, sources


class RouteSourceRoleTests(unittest.TestCase):
    def test_real_crossings_keep_only_junctions_between_declared_roads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage,dest,_,_,sources = fixture(root)
            rec = pc.Reconstruction()
            camera = pc.Camera(camera_id=1,model='SIMPLE_PINHOLE',width=960,height=540,params=[800,480,270])
            rec.add_camera_with_trivial_rig(camera)
            points = np.array([[x,y,5.] for x in (-.3,0,.3) for y in (-.2,0,.2)])
            rows = []
            for sid,source in enumerate(sources):
                for i,v in enumerate(np.linspace(-1.,1.,5)):
                    center = np.array([v,0.,0.]) if sid==0 else np.array([0. if sid==1 else .25,v,0.])
                    xyz = points-center
                    pixels = 800*xyz[:,:2]/xyz[:,2,None]+[480,270]
                    ident = len(rows)+1
                    rec.add_image_with_trivial_frame(pc.Image(image_id=ident,camera_id=1,name=f'cross{ident}.jpg',
                        points2D=[pc.Point2D(xy=p) for p in pixels]),pc.Rigid3d(pc.Rotation3d(),-center))
                    rows.append(dict(name=f'cross{ident}.jpg',frame=i,time=float(i),source=source,source_id=sid))
            for i,point in enumerate(points):
                track = pc.Track()
                for ident in range(1,16): track.add_element(ident,i)
                rec.add_point3D(point,track)
            rec.write(stage/'sparse/0')
            with (stage/'frames.csv').open('w',newline='') as out:
                writer=csv.DictWriter(out,fieldnames=['name','frame','time','source','source_id'])
                writer.writeheader();writer.writerows(rows)
            full,_=build_network(stage,dest)
            (dest/'frozen.json').write_text(json.dumps(dict(route_video=sources[0],route_sources=sources[:2])))
            selected,plan=build_network(stage,dest)
            self.assertTrue(plan['reachable'])
            self.assertEqual(selected['component_count'],1)
            self.assertTrue(any(e['kind']=='junction' for e in selected['edges']))
            self.assertLess(sum(e['kind']=='junction' for e in selected['edges']),sum(e['kind']=='junction' for e in full['edges']))
            self.assertTrue(any(n.get('sample_index') is None for n in selected['nodes']))
            original_edges={e['id']:e for e in full['edges']}
            for edge in selected['edges']:
                self.assertEqual(edge,original_edges[edge['id']])
            self.assertEqual(selected['config'],full['config'])

    def test_declared_road_preserves_unknown_gap_and_complete_sixteen_source_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage,dest,rec,rows,sources = fixture(Path(tmp), ['route_sample1.mp4'], count=16)
            before = (stage / 'frames.csv').read_bytes()
            graph,plan = build_network(stage,dest)
            self.assertEqual({n['source_id'] for n in graph['nodes']}, {'route_sample1.mp4'})
            self.assertEqual(graph['source_videos'], ['route_sample1.mp4'])
            self.assertEqual(graph['localization_sources'], sources)
            self.assertEqual(graph['localization_only_sources'], sources[1:])
            self.assertEqual(graph['source_role_counts']['localization'], dict(sources=16,sampled=144,registered=142,unknown=2))
            self.assertEqual(graph['source_role_counts']['route'], dict(sources=1,sampled=9,registered=8,unknown=1))
            self.assertEqual(graph['source_role_counts']['localization_only'], dict(sources=15,sampled=135,registered=134,unknown=1))
            self.assertEqual({r['name'] for r in graph['unknown_samples']}, {'s0_0004.jpg','s15_0007.jpg'})
            self.assertEqual(len(graph['source_coverage']),16)
            self.assertEqual(set(graph['trajectory_quality']['per_source']), {str(i) for i in range(16)})
            self.assertEqual(graph['sample_manifest_sha256'], hashlib.sha256(before).hexdigest())
            self.assertEqual(graph['component_count'],2)
            self.assertFalse(plan['reachable'])
            self.assertEqual(plan['reason'],'disconnected')
            self.assertEqual((stage / 'frames.csv').read_bytes(), before)
            originals = {n['id']:n for n in graph['nodes'] if n.get('sample_index') is not None}
            for edge in graph['edges']:
                if edge['kind']=='observed':
                    self.assertEqual(originals[edge['target']]['sample_index']-originals[edge['source']]['sample_index'],1)

    def test_unspecified_matches_explicit_all_sources_without_geometry_or_threshold_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage,dest,_,_,sources = fixture(root)
            legacy,_ = build_network(stage,dest)
            (dest/'frozen.json').write_text(json.dumps(dict(route_video=sources[0],route_sources=sources)), encoding='utf-8')
            explicit,_ = build_network(stage,dest)
            self.assertEqual(legacy['nodes'],explicit['nodes'])
            self.assertEqual(legacy['edges'],explicit['edges'])
            self.assertEqual(legacy['config'],explicit['config'])
            self.assertEqual(legacy['route_sources'],sources)
            self.assertEqual(legacy['localization_only_sources'],[])
            self.assertFalse(legacy['route_sources_explicit'])

    def test_deleting_reference_routes_keeps_all_source_scale_and_actual_split_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage,dest,_,_,sources = fixture(Path(tmp))
            full,_ = build_network(stage,dest)
            (dest/'frozen.json').write_text(json.dumps(dict(route_video=sources[0],route_sources=[sources[0]])), encoding='utf-8')
            selected,_ = build_network(stage,dest)
            self.assertEqual(selected['config'],full['config'])
            kept = {n['id'] for n in selected['nodes']}
            self.assertEqual(selected['edges'],[e for e in full['edges'] if e['source'] in kept and e['target'] in kept])
            self.assertEqual(selected['all_localization_breaks'],full['all_localization_breaks'])

    def test_bad_localization_only_trajectory_still_disables_navigation(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage,dest,_,_,sources = fixture(Path(tmp), ['route_sample1.mp4'], bad_reference=True)
            graph,plan = build_network(stage,dest)
            self.assertEqual({n['source_id'] for n in graph['nodes']},{sources[0]})
            self.assertGreater(graph['trajectory_quality']['per_source']['2']['severe_jump_count'],0)
            self.assertFalse(graph['navigation_enabled'])
            self.assertEqual(graph['geometry_status'],'failed')
            self.assertEqual(plan['reason'],'map_invalid')

    def test_malformed_or_incomplete_explicit_road_declaration_is_rejected(self):
        for declared in ([], None, '', ['route_sample1'], ['reference_1.mp4'],
                         ['route_sample1.mp4','route_sample1.mp4'], ['route_sample1.mp4',None]):
            with self.subTest(declared=declared), tempfile.TemporaryDirectory() as tmp:
                stage,dest,_,_,_ = fixture(Path(tmp), declared)
                with self.assertRaisesRegex(ValueError, 'route_sources'):
                    build_network(stage,dest)

    def test_publication_validator_checks_subset_against_complete_manifest_and_real_model(self):
        import publish_holdout_20261204 as pub
        with tempfile.TemporaryDirectory() as tmp:
            stage,dest,rec,rows,sources = fixture(Path(tmp), ['route_sample1.mp4'])
            graph,_=build_network(stage,dest)
            records=[(r['name'],r['frame'],r['time'],r['source'],r['source_id']) for r in rows]
            registered={im.name for im in rec.images.values() if im.has_pose}
            coordinates=json.loads((dest/'coordinates.json').read_bytes())
            check=pub.validate_route_network(graph,records,registered,reconstruction=rec,coordinates=coordinates,
                                             route_sources=[sources[0]])
            self.assertGreater(check['observed_segments'],0)
            graph['source_role_counts']['localization']['unknown']-=1
            with self.assertRaisesRegex(ValueError,'role|account|unknown'):
                pub.validate_route_network(graph,records,registered,reconstruction=rec,coordinates=coordinates,
                                           route_sources=[sources[0]])
            graph['source_role_counts']['localization']['unknown']+=1
            graph['nodes'][0]['xy'][0]+=.1
            with self.assertRaisesRegex(ValueError,'projection|geometry'):
                pub.validate_route_network(graph,records,registered,reconstruction=rec,coordinates=coordinates,
                                           route_sources=[sources[0]])


if __name__ == '__main__':
    unittest.main()
