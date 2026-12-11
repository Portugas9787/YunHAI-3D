"""The navigation destination must not change when old mapping views are prepended."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from builder.route_network import build_network


class DestinationTests(unittest.TestCase):
    def export(self, primary):
        with tempfile.TemporaryDirectory(dir=ROOT / '.cache') as tmp:
            folder = Path(tmp)
            (folder / 'frozen.json').write_text(json.dumps({'route_video': primary}))
            (folder / 'coordinates.json').write_text(json.dumps({'basis': [[1,0,0],[0,1,0]], 'origin': [0,0,0]}))
            rows, images = [], {}
            for source_id, source in enumerate(('old_walk.mp4', 'route_sample1.mp4')):
                for frame in range(3):
                    name = f'{source_id}_{frame}.jpg'
                    center = np.array([source_id * 10. + frame * .1, 0., 0.])
                    images[name] = SimpleNamespace(name=name, has_pose=True, points2D=[],
                                                   projection_center=lambda center=center: center)
                    rows.append(dict(name=name, frame=frame, time=frame*.4, source=source, source_id=source_id))
            with (folder / 'frames.csv').open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
                writer.writeheader();writer.writerows(rows)
            with patch('builder.route_network.pycolmap.Reconstruction', return_value=SimpleNamespace(images=images)):
                return build_network(folder,folder)

    def test_manifest_primary_survives_prepended_old_mapping_views(self):
        graph, plan = self.export('route_sample1.mp4')
        nodes = {n['id']:n for n in graph['nodes']}
        self.assertEqual(nodes[graph['default_goal_node_id']]['source'],'route_sample1.mp4')
        self.assertEqual(nodes[graph['start_node_id']]['source'],'route_sample1.mp4')
        self.assertEqual(nodes[graph['default_goal_node_id']]['frame'],2)
        self.assertEqual(graph['destination_gap_s'],0.)

    def test_missing_primary_is_rejected_instead_of_using_an_old_destination(self):
        with self.assertRaisesRegex(ValueError,'primary|Primary'):
            self.export('missing_walk.mp4')


if __name__ == '__main__':
    unittest.main()
