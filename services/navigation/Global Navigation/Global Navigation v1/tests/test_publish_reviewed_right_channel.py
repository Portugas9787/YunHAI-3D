import copy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from publish_reviewed_right_channel import assert_raw_graph_unchanged, checked_copy, ui_network_paths


def fixture_graph():
    return {"nodes": [{"id": "a", "xy": [0, 0]}, {"id": "b", "xy": [1, 0]}],
            "edges": [{"id": "e", "source": "a", "target": "b", "cost": 1}],
            "default_goal_node_id": "b", "start_node_id": "a", "breaks": [],
            "display_geometry": {"old": True}}


class PublisherTests(unittest.TestCase):
    def test_navigation_annotations_can_change_without_raw_geometry_changes(self):
        source = fixture_graph()
        candidate = copy.deepcopy(source)
        candidate["reviewed_channels"] = [{"reviewed": True}]
        candidate["display_geometry"] = {"new": True}
        assert_raw_graph_unchanged(source, candidate)

    def test_publisher_rejects_geometry_or_goal_or_break_mutation(self):
        for mutation in ("node", "edge", "goal", "break"):
            with self.subTest(mutation=mutation):
                source = fixture_graph()
                candidate = copy.deepcopy(source)
                if mutation == "node":
                    candidate["nodes"][1]["xy"][0] = 2
                elif mutation == "edge":
                    candidate["edges"][0]["cost"] = 0
                elif mutation == "goal":
                    candidate["default_goal_node_id"] = "a"
                else:
                    candidate["breaks"] = [{"reason": "new"}]
                with self.assertRaisesRegex(ValueError, "Raw graph"):
                    assert_raw_graph_unchanged(source, candidate)

    def test_checked_copy_is_independent_and_detects_stale_source_seal(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp_path = Path(folder)
            source = tmp_path / "source.json"
            target = tmp_path / "subdir/copy.json"
            source.write_bytes(b'{"a":1}\n')
            record = checked_copy(source, target)
            self.assertEqual(source.read_bytes(), target.read_bytes())
            self.assertFalse(source.samefile(target))
            target.write_bytes(b'{"a":2}\n')
            self.assertEqual(source.read_bytes(), b'{"a":1}\n')
            source.write_bytes(b'{"a":3}\n')
            with self.assertRaisesRegex(ValueError, "Source asset changed"):
                checked_copy(source, tmp_path / "stale.json", expected_sha256=record["sha256"])

    def test_ui_hides_alias_only_when_representative_is_actually_drawn(self):
        graph = fixture_graph()
        graph["edges"][0]["path_relative_xy"] = [[0,0],[1,0]]
        graph["edges"].append({"id":"alias","source":"a","target":"b","path_relative_xy":[[0,1],[1,1]]})
        graph["display_geometry"] = {"coordinate_frame":"map_relative_xy",
            "channels":[{"edge_ids":["e"],"path_relative_xy":[[0,0],[1,0]]}],
            "hidden_edge_representatives":{"alias":"e"}}
        self.assertEqual(ui_network_paths(graph), [[[0,0],[1,0]]])
        graph["display_geometry"]["channels"][0]["edge_ids"] = ["unknown"]
        self.assertEqual(ui_network_paths(graph), [[[0,0],[1,0]], [[0,1],[1,1]]])


if __name__ == "__main__":
    unittest.main()
