"""Small native-cache checks; no real map, video, feature extraction or SfM."""
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
import shutil

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
sys.path.insert(0,str(ROOT/'app'))
import derive_route_runtime_20261204 as tool
from builder.sift_cache import _write_assets


class RouteDerivationTests(unittest.TestCase):
    def test_real_native_sift_tree_rebind_changes_only_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent=root/'parent';child=root/'child'
            (parent/'sift').mkdir(parents=True);child.mkdir()
            (parent/'frozen.json').write_bytes(b'old frozen');(child/'frozen.json').write_bytes(b'new frozen')
            old,new=[tool.pub.digest(p/'frozen.json') for p in (parent,child)]
            sources={'database.db':[123,456,'a'*64],'images.bin':[44,789,'b'*64]}
            key=tool.cache_key({n:r[:2] for n,r in sources.items()},old)
            rng=np.random.default_rng(17)
            xyz=rng.normal(size=(64,3));features=rng.uniform(0,255,size=(64,128)).astype(np.float32)
            index=cv2.flann_Index(features,dict(algorithm=1,trees=4))
            refs=[('a.jpg',np.arange(32,dtype=np.int32),features[:32].astype(np.uint8)),
                  ('b.jpg',np.arange(32,64,dtype=np.int32),features[32:].astype(np.uint8))]
            _write_assets(parent/'sift',key,xyz,features,index,refs)
            tool.pub.save_json(parent/'sift/sources.json',sources)
            before={str(p.relative_to(parent)):tool.pub.digest(p) for p in parent.rglob('*') if p.is_file()}
            result=tool.rebind_sift(parent,child,old,new)
            a=tool.load_sift_cache(parent);b=tool.load_sift_cache(child)
            np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])
            query=features[[1,13,37,60]].copy()
            old_nn=a[2].knnSearch(query,2,params={'checks':40})
            new_nn=b[2].knnSearch(query,2,params={'checks':40})
            for x,y in zip(old_nn,new_nn):np.testing.assert_array_equal(x,y)
            self.assertNotEqual(result['old_key'],result['new_key'])
            for name,sha in result['payload_sha256'].items():self.assertEqual(sha,tool.pub.digest(child/'sift'/name))
            self.assertEqual(before,{str(p.relative_to(parent)):tool.pub.digest(p) for p in parent.rglob('*') if p.is_file()})
            del a,b,index
            altered=tool.pub.read_json(child/'sift/index.json');altered['key']=key
            tool.pub.save_json(child/'sift/index.json',altered)
            with self.assertRaisesRegex(ValueError,'different map'):
                tool.load_sift_cache(child)

    def test_supplement_only_frozen_member_changes_and_parent_is_untouched(self):
        from builder.supplemental_cache import _trees
        with tempfile.TemporaryDirectory() as tmp:
            source,target=Path(tmp)/'source.npz',Path(tmp)/'target.npz'
            desc=np.arange(128*24,dtype=np.uint8).reshape(24,128)
            np.savez_compressed(source,frozen_sha256=np.array('a'*64),desc=desc,
                xyz=np.arange(72,dtype=np.float32).reshape(24,3),ref_names=np.array(['first','second']))
            before=tool.pub.digest(source)
            result=tool.rewrite_npz_frozen(source,target,'a'*64,'b'*64)
            self.assertEqual(tool.pub.digest(source),before)
            with zipfile.ZipFile(source) as a,zipfile.ZipFile(target) as b:
                self.assertEqual(a.namelist(),b.namelist())
                for name in result:self.assertEqual(a.read(name),b.read(name))
            with np.load(target,allow_pickle=False) as b:
                self.assertEqual(b['frozen_sha256'].item(),'b'*64)
                np.testing.assert_array_equal(b['desc'],desc)
                child_desc=np.ascontiguousarray(b['desc'],dtype=np.float32)
            parent_desc=desc.astype(np.float32)
            old_tree,tree_path=_trees(Path(tmp)/'original_build',parent_desc)
            copied=Path(tmp)/'child_trees';copied.mkdir()
            shutil.copy2(tree_path,copied/tree_path.name)
            shutil.copy2(tree_path.parent/'current',copied/'current')
            new_tree,_=tool._current(copied,tool.descriptor_key(child_desc),child_desc)
            for x,y in zip(old_tree.knnSearch(parent_desc[:3].copy(),8,params={'checks':64}),
                           new_tree.knnSearch(child_desc[:3].copy(),8,params={'checks':64})):
                np.testing.assert_array_equal(x,y)
            with self.assertRaisesRegex(ValueError,'different frozen'):
                tool.rewrite_npz_frozen(source,Path(tmp)/'wrong.npz','c'*64,'b'*64)

    def test_compact_pose_fingerprint_equals_real_runtime_export(self):
        from test_group_intrinsics_stage import scene
        from builder.publish_map import _copy_view_poses
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);model=root/'sparse';model.mkdir()
            rec,_=scene();rec.write(model)
            actual=root/'runtime-images.bin'
            _copy_view_poses(model/'images.bin',actual)
            self.assertEqual(tool.compact_pose_digest(model/'images.bin'),tool.pub.digest(actual))

    def test_new_roles_and_all_nested_publication_identities_preserve_parent(self):
        names=['route_sample1.mp4']+sorted(tool.pub.TRAINING_SOURCES-{'route_sample1.mp4'})
        records=[(f'{i}.jpg',i,float(i),s,i) for i,s in enumerate(names)]
        registered={r[0] for r in records[:-1]}
        old_roles=tool.pub.route_metadata(records,registered,tool.pub.DEFAULT_ROUTE_SOURCES)
        parent=dict(publication_input_sha256='parent-id',reference_calibration={'unchanged':True},
                    query_camera_sha256='prior',**old_roles)
        frozen=dict(publication_input_sha256='parent-id',publication_audit=parent,
                    held_out_sources=['video7.mp4'],video7_is_training=False,**old_roles)
        snapshot=copy.deepcopy((parent,frozen))
        routes=[s for s in names if s!='map_tv.mp4']
        child,info,actual=tool.derived_metadata(parent,frozen,records,{'parent_file':'sha'},routes)
        self.assertEqual((parent,frozen),snapshot)
        self.assertEqual(actual,registered)
        self.assertEqual(info['unknown_samples'],frozen['unknown_samples'])
        self.assertEqual(info['localization_sources'],names)
        self.assertEqual(info['route_sources'],routes)
        self.assertEqual(info['localization_only_sources'],['map_tv.mp4'])
        self.assertEqual(info['publication_audit'],child)
        self.assertEqual(child['publication_input_sha256'],info['publication_input_sha256'])
        self.assertNotEqual(child['publication_input_sha256'],'parent-id')
        self.assertEqual(child['route_derivation']['parent_publication_input_sha256'],'parent-id')
        self.assertEqual(child['route_sources'],child['route_derivation']['route_roles']['route_sources'])
        self.assertEqual(child['reference_calibration'],parent['reference_calibration'])
        self.assertEqual(child['query_camera_sha256'],parent['query_camera_sha256'])


if __name__=='__main__':unittest.main()
