import io
import json
import sys
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from server import LatestPoseEvents, follow_pose_events


def lines(*rows):
    return b''.join(json.dumps(row).encode() + b'\n' for row in rows)


def pose(frame, valid=True):
    return dict(event='pose', frame=frame, time=frame / 60, valid=valid)


class LiveDeliveryTests(unittest.TestCase):
    def test_burst_selects_only_newest_measured_pose_and_counts_skips(self):
        delivery = LatestPoseEvents()
        result = delivery.feed(lines(*(pose(i) for i in range(100))))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['frame'], 99)
        self.assertEqual(result[0]['time'], 99 / 60)
        self.assertEqual(result[0]['server_delivery']['coalesced_pose_updates'], 99)
        self.assertEqual(delivery.summary(), dict(policy='latest_measured_pose',
                         observed_pose_updates=100, selected_pose_updates=1,
                         coalesced_pose_updates=99))

    def test_incomplete_line_is_held_until_complete(self):
        delivery = LatestPoseEvents()
        data = lines(pose(1), pose(2))
        split = data.index(b'\n') + 5
        first = delivery.feed(data[:split])
        self.assertEqual([row['frame'] for row in first], [1])
        self.assertEqual(delivery.feed(b''), [])
        second = delivery.feed(data[split:])
        self.assertEqual([row['frame'] for row in second], [2])
        self.assertEqual(second[0]['server_delivery']['selected_pose_updates_total'], 2)
        delivery.finish()

    def test_controls_preserve_order_and_flush_final_pose_before_eof(self):
        delivery = LatestPoseEvents()
        start = dict(event='start', source='input.mp4', start_at=2.)
        error = dict(event='error', message='diagnostic')
        eof = dict(event='eof', last_frame=4)
        result = delivery.feed(lines(start, pose(0), pose(1), error, pose(2), pose(4), eof))
        self.assertEqual([row['event'] for row in result], ['start', 'pose', 'error', 'pose', 'eof'])
        self.assertEqual(result[0], start)
        self.assertEqual(result[2], error)
        self.assertEqual(result[-1], eof)
        self.assertEqual([row['frame'] for row in result if row['event'] == 'pose'], [1, 4])
        self.assertEqual(result[3]['server_delivery']['coalesced_pose_updates_total'], 2)

    def test_latest_invalid_pose_replaces_old_valid_pose(self):
        delivery = LatestPoseEvents()
        result = delivery.feed(lines(pose(5), pose(6, valid=False)))
        self.assertEqual(len(result), 1)
        self.assertFalse(result[0]['valid'])
        self.assertEqual(result[0]['frame'], 6)

    def test_cumulative_counters_across_batches(self):
        delivery = LatestPoseEvents()
        delivery.feed(lines(pose(1), pose(2)))
        latest = delivery.feed(lines(pose(3), pose(4), pose(5)))[0]
        self.assertEqual(latest['server_delivery']['coalesced_pose_updates'], 2)
        self.assertEqual(latest['server_delivery']['coalesced_pose_updates_total'], 3)
        self.assertEqual(latest['server_delivery']['selected_pose_updates_total'], 2)

    def test_partial_final_record_fails_explicitly(self):
        delivery = LatestPoseEvents()
        delivery.feed(lines(pose(1))[:-1])
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            delivery.finish()

    def test_finished_tracker_is_drained_including_final_pose(self):
        class GrowingFile:
            chunks = iter([lines(dict(event='start'), pose(0)), b'',
                           lines(pose(1), pose(2), dict(event='eof')), b''])

            def read(self):
                return next(self.chunks)

        class FinishingTracker:
            statuses = iter([False, False, True, True])

            def done(self):
                return next(self.statuses)

        delivery = LatestPoseEvents()
        with patch('server.time.sleep'):
            result = list(follow_pose_events(GrowingFile(), FinishingTracker(), delivery))
        self.assertEqual([row['event'] for row in result], ['start', 'pose', 'pose', 'eof'])
        self.assertEqual(result[-2]['frame'], 2)
        self.assertEqual(delivery.summary()['observed_pose_updates'], 3)

    def test_completed_audit_stream_is_unchanged(self):
        original = lines(dict(event='start'), pose(1), pose(2), dict(event='eof'))
        data = io.BytesIO(original)
        finished = Future()
        finished.set_result(None)
        result = list(follow_pose_events(data, finished, LatestPoseEvents()))
        self.assertEqual(result[-2]['frame'], 2)
        self.assertEqual(data.getvalue(), original)


if __name__ == '__main__':
    unittest.main()
