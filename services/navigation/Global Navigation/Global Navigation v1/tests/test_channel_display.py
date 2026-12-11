"""Display assets must keep the frozen map's coordinate system and provenance."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image, PngImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import server
from phone_pair_tools.global_graph import build_walked_graph


class ChannelDisplayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.layout = dict(size=40, px0=[17, 23], scale=4, origin=[3, 4, 5],
                           basis=[[1, 0, 0], [0, 0, 1]])
        self.coordinates = self.directory / 'coordinates.json'
        self.coordinates.write_text(json.dumps(self.layout), encoding='utf-8')
        (self.directory / 'frozen.json').write_text('{}', encoding='utf-8')
        self.graph = build_walked_graph([[0, 0], [1, 0], [1, 1]], [0, .2, .4])
        for key, filename in [('map_coordinates_sha256', 'coordinates.json'),
                              ('map_frozen_sha256', 'frozen.json')]:
            self.graph[key] = hashlib.sha256((self.directory / filename).read_bytes()).hexdigest()
        self.graph['display_geometry'] = dict(coordinate_frame='map_relative_xy', channels=[
            dict(id='road', path_relative_xy=[[0, 0], [1, 0], [1, 1]],
                 edge_ids=[edge['id'] for edge in self.graph['edges']])])
        (self.directory / 'route_graph.json').write_text(json.dumps(self.graph), encoding='utf-8')
        self.reference = SimpleNamespace(directory=self.directory, coordinates=self.coordinates)

    def image(self, *, size=40, wrong_hash=None):
        info = PngImagePlugin.PngInfo()
        for key in ('map_frozen_sha256', 'map_coordinates_sha256'):
            info.add_text(key, 'wrong-map' if wrong_hash == key else self.graph[key])
        image = Image.new('RGB', (size, size), (236, 240, 235))
        image.putpixel((17, 23), (31, 47, 29))
        image.save(self.directory / 'planning_background.png', pnginfo=info)
        return (self.directory / 'planning_background.png').read_bytes()

    def assets(self):
        self.assertTrue(callable(getattr(server, 'load_display_assets', None)),
                        'Global map loading must include its validated clean background')
        return server.load_display_assets(self.reference)

    def test_display_metadata_reaches_client_without_replacing_raw_edges(self):
        layout, graph = server.load_display_map(self.reference)
        self.assertEqual(layout['route_graph'].get('display_geometry'), self.graph['display_geometry'])
        self.assertEqual(layout['route_graph']['edges'], self.graph['edges'])
        self.assertEqual(graph['edges'], self.graph['edges'])

    def test_legacy_graph_gets_display_channels_without_rewriting_its_file(self):
        del self.graph['display_geometry']
        graph_file = self.directory / 'route_graph.json'
        graph_file.write_text(json.dumps(self.graph), encoding='utf-8')
        original = graph_file.read_bytes()
        layout, graph = server.load_display_map(self.reference)
        display = layout['route_graph'].get('display_geometry', {})
        self.assertEqual(display.get('coordinate_frame'), 'map_relative_xy')
        self.assertTrue(display['channels'])
        self.assertEqual(graph['edges'], self.graph['edges'])
        self.assertEqual(graph_file.read_bytes(), original)

    def test_reviewed_map_rebuilds_stale_display_metadata_from_bound_annotation(self):
        from phone_pair_tools.reviewed_channels import make_reviewed_channel_annotation
        graph = build_walked_graph([[3, -2], [1, 0], [1, 2], [1, 4], [0, 4], [0, 2]],
                                   [0, .2, .4, .6, 10, 10.2],
                                   source_ids=['outer']*4+['inner']*2,
                                   cell_width=.1, auto_junctions=False, max_step=10.)
        graph['default_goal_node_id'] = 'n0'
        canonical = [e['id'] for e in graph['edges'] if e['source'] in ('n1', 'n2')]
        aliases = [e['id'] for e in graph['edges'] if e['source'] == 'n4']
        graph['reviewed_channels'] = make_reviewed_channel_annotation(
            graph, channel_id='right', canonical_edge_ids=canonical,
            alias_edge_groups=[dict(id='inner', edge_ids=aliases)], original_goal_node_id='n0',
            confirmation=dict(kind='user_explicit_same_passage', text='Use one road'))
        for key in ('map_coordinates_sha256', 'map_frozen_sha256'):
            graph[key] = self.graph[key]
        graph['display_geometry'] = self.graph['display_geometry']
        graph_file = self.directory / 'route_graph.json'
        graph_file.write_text(json.dumps(graph), encoding='utf-8')
        original = graph_file.read_bytes()
        layout, loaded = server.load_display_map(self.reference)
        self.assertEqual(layout['route_graph']['display_geometry']['reviewed_channel_id'], 'right')
        self.assertEqual(loaded['nodes'], graph['nodes'])
        self.assertEqual(graph_file.read_bytes(), original)

    def test_global_map_serves_clean_background_in_unchanged_coordinates(self):
        expected = self.image()
        layout, graph, data = self.assets()
        self.assertEqual(data, expected)
        self.assertEqual(layout['plan_image'], '/plan.png')
        for key, value in self.layout.items():
            self.assertEqual(layout[key], value)
        self.assertEqual(graph['map_coordinates_sha256'], self.graph['map_coordinates_sha256'])

    def test_old_map_without_clean_background_never_uses_baked_reference_route(self):
        Image.new('RGB', (40, 40), 'orange').save(self.directory / 'reference.png')
        layout, _, data = self.assets()
        self.assertIsNone(data)
        self.assertNotIn('plan_image', layout)

    def test_unaligned_or_invalid_background_is_not_advertised(self):
        for options in [dict(wrong_hash='map_frozen_sha256'),
                        dict(wrong_hash='map_coordinates_sha256'), dict(size=41)]:
            with self.subTest(options=options):
                self.image(**options)
                layout, _, data = self.assets()
                self.assertIsNone(data)
                self.assertNotIn('plan_image', layout)
        (self.directory / 'planning_background.png').write_bytes(b'not a PNG')
        layout, _, data = self.assets()
        self.assertIsNone(data)
        self.assertNotIn('plan_image', layout)


if __name__ == '__main__':
    unittest.main()
