"""Compare frame-isolated supplemental anchor recovery on held-out video10."""

import av
import cv2

from publish_sample8_video11_map import BASE, DESTINATION, OUT, ROOT, save
from phone_pair_tools.map_store import read_map
from tracker.online import resize_for_map
from tracker.pose_estimation import estimate
from tracker.navigation_assets import resolve_query_camera
from tracker.supplemental_sift import SupplementalMatcher


def run():
    cv2.setNumThreads(1)
    index = []
    for folder in BASE, DESTINATION:
        reference = read_map(folder)
        camera = resolve_query_camera(reference.model, map_dir=folder)
        index.append(SupplementalMatcher(folder/'supplemental.npz',folder,camera))
    next_time = 12.
    results = []
    with av.open(str(ROOT/'videos/video10.mp4')) as clip:
        stream = clip.streams.video[0]
        stream.codec_context.thread_count = 2
        clip.seek(int(11/stream.time_base),stream=stream)
        for frame in clip.decode(stream):
            if frame.time < next_time:
                continue
            if frame.time > 17.6:
                break
            next_time += .25
            gray = resize_for_map(frame.reformat(format='gray').to_ndarray(),camera.width,camera.height)
            item = dict(time_s=frame.time)
            for key,matcher in zip(('baseline','candidate'),index):
                rows=matcher.locate(gray)
                pose=estimate([(i,i,0.) for i in range(len(rows))],rows[:,:2],rows[:,2:],camera,split_check=True)
                pose.pop('_in_pairs',None)
                item[key]=pose
            print(round(frame.time,3),[(k,item[k]['valid'],item[k]['inliers']) for k in ('baseline','candidate')],flush=True)
            results.append(item)
    save(OUT/'isolated_video10_gap.json',results)


if __name__ == '__main__':
    run()

