"""Replay held-out video10 using a dedicated runtime navigation server."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
import time

from publish_sample8_video11_map import BASE, DESTINATION, OUT, ROOT, digest, load, save

GAP = (12.306666666666667, 17.308333333333334)
FOCUS = (13.,16.)


def replay(directory, output, source, seconds):
    log = OUT / (output.name + '_server.log')
    env = dict(os.environ, PYTHONIOENCODING='utf-8',OPENBLAS_NUM_THREADS='1')
    argv = [sys.executable,'-u',str(ROOT/'app/server.py'),'--map',str(directory),
            '--port','0','--video',source]
    if seconds:
        argv.extend(('--limit',str(seconds)))
    with log.open('wb') as stream:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0
        worker = subprocess.Popen(argv,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                                  env=env,creationflags=flags,start_new_session=os.name!='nt')
    try:
        timer = time.monotonic()+90
        while time.monotonic()<timer:
            ready = re.search(rb'^http://127\.0\.0\.1:\d+/',log.read_bytes(),re.MULTILINE)
            if ready:
                address = ready[0].decode('ascii')
                print(f'{source} · {directory.name} · {address}',flush=True)
                result = subprocess.run([sys.executable, '-u', str(ROOT/'experiments/probe_live_navigation.py'),
                                         address, '--output-dir',str(output),
                                         '--startup-seconds','110'],
                                        cwd=ROOT,env=env,check=False)
                if result.returncode:
                    raise RuntimeError(f'Live probe failed, see {output}/summary.json and {log}')
                return
            if worker.poll() is not None:
                raise RuntimeError(f'Navigation worker exited with {worker.returncode}, see {log}')
            time.sleep(.5)
        raise TimeoutError(f'Navigation worker did not become ready, see {log}')
    finally:
        if worker.poll() is None:
            worker.send_signal(signal.CTRL_BREAK_EVENT if os.name=='nt' else signal.SIGINT)
            try:
                worker.wait(timeout=8)
            except subprocess.TimeoutExpired:
                worker.terminate()
                worker.wait(timeout=8)


def read_poses(directory):
    with (directory/'server_run/poses.jsonl').open('rb') as stream:
        return [record for line in stream if (record:=json.loads(line))['event']=='pose']


def summary(directory):
    probe = load(directory/'summary.json')
    assert probe['status']=='ok'
    records = read_poses(directory)
    results = load(directory/'server_run/results.json')
    bad, valid = [], []
    lost = None
    for r in records:
        if r['valid']:
            if lost is not None:
                bad.append((lost,r['time']))
                lost = None
            valid.append(r)
        elif lost is None:
            lost = r['time']
    if lost is not None:
        until = probe.get('video_limit_s') or probe['video_duration_s']
        bad.append((lost,until))
    def window(start, end):
        w = [r for r in records if start<=r['time']<end]
        return dict(valid=sum(r['valid'] for r in w),measured=len(w),
                    valid_sources=dict(Counter(r['status'] for r in w if r['valid'])))
    gap_loss = max((min(b,GAP[1])-max(a,GAP[0]) for a,b in bad if b>=GAP[0] and a<=GAP[1]),default=0.)
    speeds = []
    for a,b in zip(valid,valid[1:]):
        dt=b['time']-a['time']
        if GAP[0]<=a['time']<=GAP[1] and 0<dt<=.11:
            speed=math.dist([a['c'+axis] for axis in 'xyz'],[b['c'+axis] for axis in 'xyz'])/dt
            speeds.append((speed,a['time'],b['time']))
    return dict(
        duration_s=probe.get('video_limit_s') or probe['video_duration_s'],
        first_valid_s=valid[0]['time'],reported_pose_count=len(records),valid_poses=len(valid),
        source_frames=results['frames'],dropped_source_frames=results['dropped'],
        decoded_frame_arrival_median_ms=median(r['arrival_ms'] for r in records),
        tracker_queue_median_ms=median(r['queue_ms'] for r in records),
        longest_losses_s=sorted(bad,key=lambda x:x[1]-x[0],reverse=True)[:5],
        longest_loss_within_original_gap_s=gap_loss,original_gap=window(*GAP),
        focus_13_to_16=window(*FOCUS),per_second={str(t):window(t,t+1) for t in range(12,18)},
        max_nearby_pose_speed_in_gap=max(speeds,default=None))


def compare(candidate, baseline):
    build = load(DESTINATION/'map_extension.json')
    frozen = load(DESTINATION/'frozen.json')
    source = ROOT/'videos/video10.mp4'
    assert all(s['file']!=source.name and s['sha256']!=digest(source) for s in frozen['training_sources'])
    assert all(s['source']!=source.name and s['sha256']!=digest(source) for s in build['sources'])
    output = dict(mode='causal_RGB_online_replay',video=source.name,video_sha256=digest(source),
                  new_map=DESTINATION.name,old_map=BASE.name,
                  original_gap_s=GAP,focus_s=FOCUS,baseline=summary(baseline),
                  candidate=summary(candidate))
    after = output['candidate']
    if after['decoded_frame_arrival_median_ms'] > 1000:
        output['comparison_limit'] = (
            'Candidate decoder was more than one second behind at the median frame. '
            'Feed lag and source-frame drops confound a direct localization comparison.'
        )
    save(OUT/'video10_comparison.json',output)
    print(json.dumps(output,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='video10.mp4')
    parser.add_argument('--baseline',action='store_true')
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--suffix',default='')
    args=parser.parse_args()
    stem=Path(args.source).stem
    if args.baseline:
        output=OUT/f'{stem}_baseline{args.suffix}'
        replay(BASE,output,args.source,args.seconds)
        print(json.dumps(summary(output)),flush=True)
    else:
        output=OUT/f'{stem}_candidate{args.suffix}'
        replay(DESTINATION,output,args.source,args.seconds)
        if args.source=='video10.mp4' and not args.seconds:
            baseline=OUT/'video10_baseline'
            if not baseline.is_dir():
                baseline=ROOT/'results/turn_hold_20261210/final_live/video10'
            compare(output,baseline)
        else:
            print(json.dumps(summary(output)),flush=True)


