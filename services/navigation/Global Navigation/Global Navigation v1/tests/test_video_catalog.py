import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from phone_pair_tools import navigation_session
from phone_pair_tools.navigation_session import video_catalog


class VideoCatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name) / 'Global'
        self.videos = self.project / 'videos'
        self.library = Path(self.temp.name) / 'Fixed' / 'videos'
        self.videos.mkdir(parents=True)
        self.library.mkdir(parents=True)

    def clip(self, directory, name, data=b'video fixture'):
        path = directory / name
        path.write_bytes(data)
        return path

    def test_lists_numbered_old_videos_and_local_routes_without_decoding(self):
        selected = self.clip(self.videos, 'route_sample1.mp4')
        self.clip(self.library, 'video10.mp4')
        self.clip(self.library, 'video2.mp4')
        self.clip(self.library, 'video1.mp4')
        self.clip(self.library, 'map_slow.mp4')
        key, choices = video_catalog(self.project, selected, extra_directories=[self.library])
        self.assertEqual([name for name, _ in choices.values()],
                         ['video1.mp4', 'video2.mp4', 'video10.mp4', 'map_slow.mp4', 'route_sample1.mp4'])
        self.assertEqual(choices[key][1], selected.resolve())

    def test_identical_copies_have_one_option_and_selected_path_is_retained(self):
        original = self.clip(self.videos, 'route_sample1.mp4')
        self.clip(self.library, 'route_sample1.mp4')
        selected = self.clip(Path(self.temp.name), 'route_sample1.mp4')
        key, choices = video_catalog(self.project, selected, extra_directories=[self.library])
        self.assertEqual(len(choices), 1)
        self.assertEqual(choices[key][1], selected.resolve())
        self.assertEqual(original.read_bytes(), selected.read_bytes())

    def test_different_recordings_with_same_name_and_size_are_not_hidden(self):
        selected = self.clip(self.videos, 'video1.mp4', b'aaaa')
        other = self.clip(self.library, 'video1.mp4', b'bbbb')
        _, choices = video_catalog(self.project, selected, extra_directories=[self.library])
        self.assertEqual({path for _, path in choices.values()}, {selected.resolve(), other.resolve()})
        self.assertEqual(len({name for name, _ in choices.values()}), 2)

    def test_missing_library_and_nested_nonvideo_files_are_ignored(self):
        selected = self.clip(self.videos, 'video1.mp4')
        self.clip(self.library, 'notes.txt')
        nested = self.library / 'cache'
        nested.mkdir()
        self.clip(nested, 'preview.mp4')
        _, choices = video_catalog(self.project, selected,
                                   extra_directories=[self.library, self.project / 'missing'])
        self.assertEqual(len(choices), 1)

    def test_new_recording_is_discovered_without_restarting(self):
        selected = self.clip(self.videos, 'video1.mp4')
        first_key, before = video_catalog(self.project, selected, extra_directories=[self.library])
        self.clip(self.library, 'video8.mp4')
        key, after = video_catalog(self.project, selected, extra_directories=[self.library])
        self.assertEqual(key, first_key)
        self.assertEqual(len(before), 1)
        self.assertEqual(len(after), 2)

    def test_launcher_requests_a_separate_window_from_the_windows_browser(self):
        url = 'http://127.0.0.1:8765/?clip=some-video&play=1'
        browser = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
        with (patch.object(navigation_session.sys, 'platform', 'win32'),
              patch.dict(navigation_session.os.environ, {'BROWSER': ''}),
              patch.object(navigation_session, '_windows_http_browser', return_value=browser, create=True),
              patch('subprocess.Popen') as launch):
            navigation_session.open_navigation_window(url)
        self.assertEqual(launch.call_args.args[0], [browser, '--new-window', url])


if __name__ == '__main__':
    unittest.main()
