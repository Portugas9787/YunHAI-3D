"""Replay camera frames at their source timestamps into a bounded, causal tracker."""
import argparse
import os
for native_threads in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[native_threads]='1'
from collections import deque, Counter
from contextlib import contextmanager, ExitStack
import csv
import json
import multiprocessing as mp
from multiprocessing import shared_memory
from pathlib import Path
import queue
import struct
import sys
import threading
import time
import traceback
import av
from av.video.reformatter import VideoReformatter
import cv2
import numpy as np

# The entry point also runs as a multiprocessing worker under Windows spawn.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pycolmap as p
from tracker.pose_estimation import match, estimate, pose, sample_spatial_tracks
from tracker.map_search import rotated_hint, components
from tracker.navigation_assets import resolve_query_camera
from phone_pair_tools.sift_cache import load_sift_cache


def publish_preview(frame, path, index, pts, converter=None):
    scale = min(1.0, 640 / max(frame.width, frame.height))
    if converter is None:
        converter = VideoReformatter()
    pixels = converter.reformat(frame, format='bgr24', width=round(frame.width * scale),
                                height=round(frame.height * scale)).to_ndarray()
    if frame.rotation:
        pixels = np.rot90(pixels, round(frame.rotation / 90))
    ok, compressed = cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, 79])
    if not ok:
        raise RuntimeError('Could not encode live camera preview')
    # A JPEG comment keeps the source timestamp and pixels in the same atomic file.
    meta = f'frame={index} time={pts:.6f}'.encode('ascii')
    comment = b'\xff\xfe' + (len(meta) + 2).to_bytes(2, 'big') + meta
    jpeg = compressed.tobytes()
    pending = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    pending.write_bytes(jpeg[:2] + comment + jpeg[2:])
    for attempt in range(4):
        try:
            pending.replace(path)
            return
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in (5, 32) or not path.is_file():
                raise
            # A reader on Windows may still be copying the preceding JPEG.
            if attempt < 3:
                time.sleep(.001)
    pending.unlink(missing_ok=True)


class LivePreview:
    """Encode only the newest released RGB frame, off the localization feed thread."""
    def __init__(self, path):
        self.path = path
        self.changed = threading.Condition()
        self.latest = None
        self.closed = False
        self.error = None
        self.worker = threading.Thread(target=self.encode, daemon=True, name="RGB preview")
        self.worker.start()

    def submit(self, frame, index, pts):
        with self.changed:
            self.latest = (frame, index, pts)
            self.changed.notify()

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify()
        self.worker.join()
        if self.error is not None:
            raise RuntimeError("无法生成 RGB 预览。") from self.error

    def encode(self):
        converter = VideoReformatter()
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.latest is not None or self.closed)
                if self.latest is None:
                    return
                frame, index, pts = self.latest
                self.latest = None
            try:
                publish_preview(frame, self.path, index, pts, converter)
            except (OSError, RuntimeError, cv2.error, av.FFmpegError) as exc:
                self.error = exc
                return


def calibration_rotation(frame, width, height):
    """Choose a camera image orientation that preserves the calibrated field of view."""
    turns = round(frame.rotation / 90)
    if abs(frame.rotation - turns * 90) > .5:
        raise ValueError(f"视频含有不支持的旋转角度 {frame.rotation}°。")
    def compatible(w, h):
        # Allow small encoding/crop differences, e.g. 960x544 versus 16:9.
        return abs(w * height - h * width) <= .01 * max(w * height, h * width)
    if turns % 2 and compatible(frame.height, frame.width):
        return turns
    if compatible(frame.width, frame.height):
        # For a landscape sensor with portrait display metadata, use the sensor image.
        return 0 if turns % 2 else turns
    raise ValueError(
        f"视频为 {frame.width}×{frame.height}，与地图标定的 {width}×{height} 画幅比例不兼容。"
        "请使用同镜头、同视场的原始画面。"
    )


def resize_for_map(gray, width, height):
    """Fit the query into the reference canvas without stretching image features."""
    h, w = gray.shape
    if (w, h) == (width, height):
        return gray
    factor = min(width / w, height / h)
    fitted_w = min(width, max(1, round(w * factor)))
    fitted_h = min(height, max(1, round(h * factor)))
    image = cv2.resize(gray, (fitted_w, fitted_h),
                       interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    dx, dy = width - fitted_w, height - fitted_h
    if dx or dy:
        image = cv2.copyMakeBorder(image, dy//2, dy-dy//2, dx//2, dx-dx//2, cv2.BORDER_REPLICATE)
    return image


_LIMITED_LUMA = np.clip(np.rint((np.arange(256)-16)*255/219),0,255).astype(np.uint8)


def decoder_threads(codec, rate, cpus):
    if codec == 'hevc' and rate >= 50:
        # High-rate HEVC needs frame-parallel decoding. Leave CPU capacity for
        # the matcher, optical flow, and independent playback windows.
        return min(6, max(2, cpus // 2))
    return 2


def tracking_gray(frame, width, height, converter):
    rotation = calibration_rotation(frame, width, height)
    format_name = frame.format.name
    if format_name in ('yuv420p', 'yuvj420p', 'yuv420p10le'):
        plane = frame.planes[0]
        dtype = np.dtype('<u2') if format_name == 'yuv420p10le' else np.dtype('u1')
        stride = plane.line_size // dtype.itemsize
        luma = np.frombuffer(plane, dtype, count=frame.height*stride)
        luma = luma.reshape(frame.height, stride)[:, :frame.width]
        full_range = format_name == 'yuvj420p' or frame.color_range == 2
        if dtype.itemsize == 2:
            small = resize_for_map(np.rot90(luma, rotation), width, height)
            black, span = (0, 1023) if full_range else (64, 876)
            scale = 255 / span
            return cv2.addWeighted(small, scale, small, 0, -black*scale, dtype=cv2.CV_8U)
        gray = luma if full_range else cv2.LUT(luma, _LIMITED_LUMA)
    else:
        gray = converter.reformat(frame, format='gray').to_ndarray()
    return resize_for_map(np.rot90(gray, rotation) if rotation else gray, width, height)


def replay_frames(clip, stream, period, start_at, replies, go, cancel, limit, source_times):
    """Keep input PTS for scoring, but avoid converting a backlog of stale images."""
    grace = max(.100, 2 * period)
    next_progress = 0.
    pending = None
    for idx, frame in enumerate(clip.decode(stream)):
        if idx == 0:
            origin_pts = frame.pts
            replies.put(('armed', period))
            go.wait()
        pts = float((frame.pts - origin_pts) * stream.time_base)
        if cancel.is_set():
            return
        if limit and pts > limit:
            break
        source_times.append(pts)
        due = start_at.value + pts
        now = time.perf_counter()
        if idx and now - due > grace and now < next_progress:
            pending = idx, frame, pts, due
            continue
        pending = None
        yield idx, frame, pts, due
        # Even if decoding alone is slow, keep making visible progress.
        next_progress = time.perf_counter() + grace
    if pending is not None and not cancel.is_set():
        yield pending


def source(lock,slot,shared_name,path,start_at,replies,go,cancel,limit,target_size,preview_file=None):
    # This spawned decoder has its own OpenCV thread pool. Bound preprocessing
    # so it does not contend with optical flow and map matching during replay.
    cv2.setNumThreads(1)
    memory=shared_memory.SharedMemory(name=shared_name)
    source_times=[]
    try:
        with av.open(str(path)) as clip, ExitStack() as resources:
            if not clip.streams.video:
                raise ValueError("输入文件中没有视频轨。")
            stream=clip.streams.video[0]
            rate=stream.average_rate or stream.guessed_rate
            if not rate or rate<=0:
                raise ValueError("输入视频缺少有效帧率。")
            stream.codec_context.thread_count=decoder_threads(stream.codec.name, float(rate), os.cpu_count() or 2)
            stream.codec_context.thread_type='AUTO'
            # Reuse one scaler per output format across decoded frames.
            # A fresh scaler per 10-bit frame can starve the timed feeder.
            gray_converter=VideoReformatter()
            native_marker=Path(preview_file).with_name("native-preview") if preview_file is not None else None
            check_fallback_at=0.
            preview=LivePreview(preview_file) if native_marker is not None and not native_marker.exists() else None
            if preview is not None:
                resources.callback(preview.close)
            w,h=target_size
            targets=np.ndarray((2,h,w),np.uint8,buffer=memory.buf)
            for idx,frame,pts,due in replay_frames(clip,stream,1./float(rate),start_at,
                                                   replies,go,cancel,limit,source_times):
                gray=tracking_gray(frame,w,h,gray_converter)
                wait=due-time.perf_counter()
                if wait>0 and cancel.wait(wait):
                    break
                with lock:
                    lane=idx%2
                    np.copyto(targets[lane],gray)
                    stamp=2+3*lane
                    slot[stamp:stamp+3]=(pts,due,time.perf_counter())
                    slot[8]=slot[0]
                    slot[0]=idx
                    lock.notify()
                if preview is None and native_marker is not None and pts>=check_fallback_at:
                    check_fallback_at=pts+.25
                    if not native_marker.exists():
                        preview=LivePreview(preview_file)
                        resources.callback(preview.close)
                if preview is not None:
                    preview.submit(frame,idx,pts)
            if not source_times and not cancel.is_set():
                raise ValueError("输入视频没有可解码的画面。")
    finally:
        with lock:
            slot[1]=1
            lock.notify()
        memory.close()
    # Include skipped input frames in the final statistics.
    return source_times


def exit_with_parent():
    """Release large native indices even if the OS forcibly closes the tracker."""
    parent=mp.parent_process()
    if parent is not None:
        def watch():
            parent.join()
            os._exit(1)
        threading.Thread(target=watch,daemon=True).start()


class TrackerUnavailable(RuntimeError):
    """Unconfirmed worker state requires a fresh backend before another walk."""


def feed_worker(commands,replies,condition,slot,shared_name,start_at,go,cancel,target_size):
    exit_with_parent()
    replies.put(('ready',None))
    for video,limit,preview in iter(commands.get,None):
        try:
            times=source(condition,slot,shared_name,video,start_at,replies,go,cancel,
                         limit,target_size,preview)
            replies.put(('finished',times))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            message = str(exc)
            if isinstance(exc, (MemoryError, av.error.MemoryError)):
                message = '系统可用内存不足，无法解码视频帧。关闭闲置的导航服务后可重新开始。'
            replies.put(('failed',message))


def receive(worker,responses,timeout=180):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        try:
            return responses.get(timeout=.5)
        except queue.Empty:
            if not worker.is_alive():
                raise TrackerUnavailable(f'{worker.name} exited with code {worker.exitcode}')
    raise TrackerUnavailable(f'{worker.name} did not respond within {timeout}s')


def stop_worker(worker,commands,responses):
    try:
        if worker.is_alive():
            try:
                commands.put(None,timeout=1)
            except queue.Full:
                pass
            worker.join(timeout=5)
        if worker.is_alive():
            worker.terminate()
            worker.join()
    finally:
        for channel in (commands,responses):
            channel.cancel_join_thread()
            channel.close()


class CameraFeed:
    """One warm decoder process and two shared buffers; each walk reopens its video."""
    def __init__(self,ctx,camera,resources):
        self.cond=ctx.Condition()
        # Latest frame, EOF, (PTS, due, arrival) per image, previous published frame.
        self.slot=ctx.Array('d',[-1.]+[0.]*7+[-1.],lock=False)
        self.start_at=ctx.Value('d',0.)
        self.go=ctx.Event()
        self.cancel=ctx.Event()
        self.pending=False
        self.commands,self.replies=ctx.Queue(),ctx.Queue()
        mem=shared_memory.SharedMemory(create=True,size=2*camera.width*camera.height)
        resources.callback(mem.unlink)
        resources.callback(mem.close)
        self.buffers=np.ndarray((2,camera.height,camera.width),np.uint8,buffer=mem.buf)
        self.worker=ctx.Process(name='RGB feed',target=feed_worker,args=(
            self.commands,self.replies,self.cond,self.slot,mem.name,self.start_at,self.go,
            self.cancel,(camera.width,camera.height)))
        self.worker.start()
        resources.callback(stop_worker,self.worker,self.commands,self.replies)
        if receive(self.worker,self.replies)[0]!='ready':
            raise RuntimeError('RGB feed failed to initialize')

    @contextmanager
    def arm(self,video,limit,preview):
        self.go.clear()
        self.cancel.clear()
        with self.cond:
            self.slot[:]=[-1.]+[0.]*7+[-1.]
        self.commands.put((video,limit,preview))
        self.pending=True
        try:
            kind,detail=receive(self.worker,self.replies)
            if kind!='armed':
                self.pending=False
                if kind=='failed':
                    raise RuntimeError(detail)
                raise TrackerUnavailable('Unexpected RGB feed startup response')
            yield detail
        finally:
            if self.pending:
                self.cancel.set()
                self.go.set()
                self.finish()

    def finish(self):
        self.pending=False
        kind,detail=receive(self.worker,self.replies)
        if kind=='failed':
            raise RuntimeError(detail)
        if kind!='finished':
            raise TrackerUnavailable('Unexpected RGB feed end response')
        return detail

class NativeMatcher:
    def __init__(self,map_path,model_path,octave=0,features=2500,*,camera=None):
        self.camera=camera if camera is not None else resolve_query_camera(model_path,map_dir=map_path)
        self.xyz,self.data,self.flann,self.refs=load_sift_cache(map_path)
        opt=p.FeatureExtractionOptions()
        opt.num_threads=1;opt.sift.first_octave=octave;opt.sift.max_num_features=features
        self.sift=p.Sift(opt,p.Device.cpu)
        self.cache={}
        self.local_views=self.read_view_poses(Path(model_path)/'images.bin')

    def read_view_poses(self,path):
        """Read the registered camera poses; skip the potentially large 2-D tracks."""
        if not path.is_file():
            return None
        poses={}
        with path.open('rb') as src:
            count,=struct.unpack('<Q',src.read(8))
            for _ in range(count):
                iid,qw,qx,qy,qz,tx,ty,tz,cid=struct.unpack('<i7di',src.read(64))
                name=bytearray()
                while True:
                    char=src.read(1)
                    if char==b'\0':break
                    if not char:raise ValueError('Incomplete COLMAP image record')
                    name.extend(char)
                points,=struct.unpack('<Q',src.read(8))
                src.seek(points*24,1)
                R=p.Rotation3d([qx,qy,qz,qw]).matrix()
                poses[name.decode('utf-8')]=(-R.T@[tx,ty,tz],R[2])
        if any(name not in poses for name,_,_ in self.refs):
            return None
        centers,forwards=map(np.stack,zip(*(poses[name] for name,_,_ in self.refs)))
        samples=np.stack([self.xyz[ids[np.linspace(0,len(ids)-1,12,dtype=int)]] for _,ids,_ in self.refs])
        depth=np.maximum(np.median(np.linalg.norm(samples-centers[:,None],axis=2),axis=1),1e-6)
        return centers,forwards,depth

    def nearby(self,xy,desc,hint):
        """Use the live pose to propose reference views, then verify measured map landmarks."""
        C,R=components(hint)
        centers,forwards,depth=self.local_views
        cos=forwards@R[2]
        distance=np.linalg.norm(centers-C,axis=1)/depth
        score=distance+1.15*(1-cos)
        score[(cos<.35)|(distance>1.4)]=np.inf
        rows=[]
        chosen=[]
        for i in np.argsort(score):
            if not np.isfinite(score[i]):break
            if any(forwards[i]@forwards[j]>.984 and np.linalg.norm(centers[i]-centers[j])<.07*depth[i] for j in chosen):
                continue
            chosen.append(i)
            pairs=match(self.ref_index(i),desc,.84)
            if pairs:
                q,v,d=map(np.array,zip(*pairs))
                world=self.refs[i][1][v]
                co=(self.xyz[world]-C)@R.T
                front=np.flatnonzero(co[:,2]>0)
                if len(front):
                    pix=self.camera.img_from_cam(co[front])
                    keep=front[np.linalg.norm(pix-xy[q[front]],axis=1)<.19*self.camera.width]
                    rows.extend(zip(q[keep],world[keep],d[keep]))
            if (len(chosen)==1 or len(chosen)==4) and len(rows)>=18:
                res=estimate(rows,xy,self.xyz,self.camera,split_check=True)
                if res['valid']:
                    ids=res['_in_pairs']
                    return np.column_stack((xy[ids[:,0]],self.xyz[ids[:,1]]))
            if len(chosen)>=4:break
        return np.empty((0,5))

    def ref_index(self,i):
        if i not in self.cache:
            if len(self.cache)>=48:
                del self.cache[next(iter(self.cache))]
            self.cache[i]=cv2.flann_Index(np.ascontiguousarray(self.refs[i][2],dtype=np.float32),
                                          dict(algorithm=1,trees=3))
        return self.cache[i]

    def locate(self,gray,hint=None):
        kp,desc=self.sift.extract(np.ascontiguousarray(gray))
        if len(kp)<20:
            return np.empty((0,5))
        desc=np.ascontiguousarray(desc*512,dtype=np.float32)
        if self.local_views is not None and hint is not None:
            found=self.nearby(kp[:,:2],desc,hint)
            if len(found):
                return found
        pairs=match(self.flann,desc,.82)
        res=estimate(pairs,kp[:,:2],self.xyz,self.camera,split_check=True)
        if not res['valid']:
            ids=[i for _,i,_ in pairs]
            votes=np.bincount(ids,minlength=len(self.xyz))
            ranked=sorted(range(len(self.refs)),key=lambda i:votes[self.refs[i][1]].sum(),reverse=True)
            selected=[]
            for rid in ranked:
                if all(abs(rid-last)>1 for last in selected):
                    selected.append(rid)
                if len(selected)>=4:
                    break
            more=pairs.copy()
            for i in selected:
                more.extend((q,int(self.refs[i][1][v]),d) for q,v,d in match(self.ref_index(i),desc,.82))
            res=estimate(more,kp[:,:2],self.xyz,self.camera,split_check=True)
        if not res['valid']:
            return np.empty((0,5))
        ids=res['_in_pairs']
        return np.column_stack((kp[ids[:,0],:2],self.xyz[ids[:,1]]))

def anchor_worker(map_path,model_path,bank,mode,queries,results,camera=None):
    exit_with_parent()
    try:
        cv2.setNumThreads(1);cv2.setRNGSeed(81)
        p.logging.minloglevel=2
        orb=sift=supplement=None
        if mode in ('orb','both'):
            from tracker.orb_landmarks import AnchorMatcher
            orb=AnchorMatcher(bank,camera=camera)
        if mode in ('sift','both'):
            sift=NativeMatcher(map_path,model_path,camera=camera)
        if mode=='supplement':
            from tracker.supplemental_sift import SupplementalMatcher
            supplement=SupplementalMatcher(bank,map_path,camera)
        results.put(('ready',))
        while True:
            request=queries.get()
            if request is None:
                break
            if request=='reset':
                cv2.setRNGSeed(81)
                results.put(('reset',))
                continue
            i,gray,hint=request
            start=time.perf_counter()
            rows=orb.locate(gray) if orb else np.empty((0,5))
            kind='ORB'
            if len(rows)<18 and sift is not None:
                rows=sift.locate(gray,hint);kind='SIFT'
            if supplement is not None:
                rows=supplement.locate(gray);kind='map extra SIFT'
            results.put(('result',i,kind,rows,time.perf_counter()-start))
    except Exception:
        results.put(('error',traceback.format_exc()))

def track(a,b,tracks):
    if len(tracks)<6:
        return np.empty((0,5))
    xy=(tracks[:,:2]*.5-.5).astype(np.float32)
    cfg=dict(winSize=(19,19),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,20,.03))
    nxt,ok,_=cv2.calcOpticalFlowPyrLK(a,b,xy,None,**cfg)
    prev,back,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,**cfg)
    h,w=b.shape
    good=(ok.ravel()>0)&(back.ravel()>0)&(np.linalg.norm(prev-xy,axis=1)<.8)
    good &= ((nxt>2)&(nxt<[w-2,h-2])).all(axis=1)
    return np.column_stack(((nxt[good]+.5)*2,tracks[good,2:]))

def consistent(old,new,tracks):
    if old is None:
        return True
    c1=np.array([old['c'+v] for v in 'xyz'])
    c2=np.array([new['c'+v] for v in 'xyz'])
    f1=np.array([old['f'+v] for v in 'xyz'])
    f2=np.array([new['f'+v] for v in 'xyz'])
    return f1@f2>np.cos(np.deg2rad(8)) and np.linalg.norm(c1-c2)<.10*np.median(np.linalg.norm(tracks[:,2:]-c2,axis=1))


def combine_map_observations(camera,fresh,remaining):
    """Count each physical landmark and each image location only once."""
    measured=np.vstack((fresh,remaining))
    if not len(measured):
        return measured
    _,unique=np.unique(measured[:,2:].round(5),axis=0,return_index=True)
    return sample_spatial_tracks(measured[np.sort(unique)],camera.width,camera.height)


def split_support(camera,row,tracks):
    """Validate a recovered pose using two separate sets of observed landmarks."""
    if row is None:
        return False
    cells=np.floor(tracks[:,:2]/40).astype(int).sum(axis=1)%2
    opts=p.AbsolutePoseEstimationOptions()
    opts.ransac.max_error=3.5
    for half in (0,1):
        block=tracks[cells==half]
        if len(block)<8:
            return False
        solution=p.estimate_and_refine_absolute_pose(block[:,:2],block[:,2:],camera,opts)
        if not solution or solution['num_inliers']<8:
            return False
        tr=solution['cam_from_world']
        other={tag+axis:v for tag,vec in [('c',tr.inverse().translation),('f',tr.rotation.matrix()[2])] for axis,v in zip('xyz',vec)}
        if not consistent(row,other,tracks):
            return False
    return True

def prediction(observed,now):
    if not observed or now-observed[-1][0]>.32:
        return None
    t,last=observed[-1]
    if len(observed)<2:
        return last
    earlier,prev=observed[0]
    ratio=min((now-t)/max(.001,t-earlier),3)
    def components(r):
        c,f,u=[np.array([r[tag+axis] for axis in 'xyz']) for tag in 'cfu']
        return c,np.column_stack((np.cross(f,u),-u,f))
    c0,R0=components(prev);c1,R1=components(last)
    angle=cv2.Rodrigues(R1@R0.T)[0].ravel()*ratio
    angle*=min(1.,np.deg2rad(19)/max(np.linalg.norm(angle),1e-9))
    R=cv2.Rodrigues(angle)[0]@R1
    c=c1+(c1-c0)*ratio
    return {tag+axis:v for tag,vals in [('c',c),('f',R[:,2]),('u',-R[:,1])] for axis,v in zip('xyz',vals)}

@contextmanager
def tracker_resources(args):
    cv2.setNumThreads(2);p.logging.minloglevel=2
    camera=resolve_query_camera(args.model,getattr(args,'query_calibration',None),map_dir=args.map)
    refill=None
    if args.refill:
        from tracker.refill import RefillBank
        refill=RefillBank(args.refill,camera=camera)
    ctx=mp.get_context('spawn')
    matchers={}
    with ExitStack() as cleanup:
        kinds=['orb','sift'] if args.mode=='both' else [args.mode]
        if getattr(args,'relocalization_bank',None):
            kinds.append('supplement')
        for kind in kinds:
            requests=ctx.Queue(maxsize=1);results=ctx.Queue()
            index=args.relocalization_bank if kind=='supplement' else args.bank
            worker=ctx.Process(name=f'{kind} matcher',target=anchor_worker,
                               args=(args.map,args.model,index,kind,requests,results,camera))
            worker.start()
            cleanup.callback(stop_worker,worker,requests,results)
            matchers[kind]=dict(requests=requests,results=results,worker=worker)
        feed=CameraFeed(ctx,camera,cleanup)
        for kind,cfg in list(matchers.items()):
            try:
                msg=receive(cfg['worker'],cfg['results'])
            except TrackerUnavailable as exc:
                if kind!='supplement':
                    raise
                msg=('error',str(exc))
            if msg[0]!='ready':
                if kind=='supplement':
                    print('Optional map relocalization index unavailable:',msg[1],file=sys.stderr,flush=True)
                    del matchers[kind]
                    continue
                raise RuntimeError(msg)
        yield camera,refill,matchers,feed


def reset_matchers(matchers):
    # FIFO fences discard any last in-flight query before another walk can
    # submit frame zero with the same index. Only map-derived caches survive.
    for cfg in matchers.values():
        if not cfg['worker'].is_alive():
            raise RuntimeError('A map matcher exited unexpectedly.')
        cfg['requests'].put('reset',timeout=10)
    for cfg in matchers.values():
        while True:
            msg=receive(cfg['worker'],cfg['results'])
            if msg[0]=='reset':
                break
            if msg[0]=='error':
                raise RuntimeError(msg[1])


def run_video(args,resources):
    camera,refill,matchers,feed=resources
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for path in (args.preview_file,args.live_jsonl):
        if path is not None:
            path.parent.mkdir(parents=True,exist_ok=True)
    for cfg in matchers.values():
        cfg.update(busy=False,last=-100.)
    cv2.setRNGSeed(0)
    with feed.arm(args.video,args.limit,args.preview_file) as period:
        try:
            return track_video(args,camera,refill,matchers,feed,period)
        finally:
            if args.resident:
                run_error = sys.exc_info()[1]
                try:
                    reset_matchers(matchers)
                except Exception as exc:
                    cause = f'{run_error} ' if run_error is not None else ''
                    raise TrackerUnavailable(f'{cause}定位器需要重新加载。{exc}') from exc


def next_camera_frame(slot,previous,now,period):
    latest=int(slot[0])
    if previous+1<latest and slot[8]==latest-1:
        older=latest-1
        due=slot[3+3*(older%2)]
        # A just-released frame often arrives while a map anchor is being applied.
        # Use its predecessor only while still fresh. At sustained overload skip ahead.
        if now-due<=min(.060,2*period):
            return older
    return latest


class AnchorFrameHistory:
    """Retain enough source time for slow map searches, with a memory ceiling."""

    seconds = 3.6

    def __init__(self, period):
        self.frames = deque(maxlen=min(480, max(60, int(self.seconds / period) + 2)))

    def append(self, frame):
        self.frames.append(frame)
        while frame[1] - self.frames[0][1] > self.seconds:
            self.frames.popleft()

    def since(self, index):
        frames = []
        for frame in reversed(self.frames):
            frames.append(frame)
            if frame[0] == index:
                return frames[::-1]
            if frame[0] < index:
                break
        return []


class DelayedAnchor:
    """Carry a verified old correspondence forward using bounded, measured flow."""

    def __init__(self, kind, frames, tracks):
        self.kind = kind
        self.query_frame = frames[0][0]
        self.started = frames[-1][1]
        self.frames = deque(frames)
        self.tracks = tracks

    def append(self, frame):
        self.frames.append(frame)

    def advance(self, *, max_steps=6, budget_s=.0025):
        started = time.perf_counter()
        for _ in range(max_steps):
            if len(self.frames) == 1 or len(self.tracks) < 6:
                break
            step = min(3 if len(self.tracks) >= 75 else 1, len(self.frames)-1)
            self.tracks = track(self.frames[0][2], self.frames[step][2], self.tracks)
            for _ in range(step):
                self.frames.popleft()
            if time.perf_counter() - started >= budget_s:
                break
        if len(self.tracks) < 6:
            return 'exhausted'
        return 'ready' if len(self.frames) == 1 else 'pending'


def solve_delayed_anchor(camera, late_tracks, current_tracks, current_pose):
    candidate, verified = pose(camera, late_tracks)
    if candidate is None and len(current_tracks) >= 6:
        combined = combine_map_observations(camera, late_tracks, current_tracks)
        candidate, verified = pose(camera, combined)
    if candidate is not None and consistent(current_pose, candidate, verified):
        if split_support(camera, candidate, verified):
            return candidate, verified
    return None, np.empty((0,5))


def track_video(args,camera,refill,matchers,feed,period):
    cond,slot,buffers=feed.cond,feed.slot,feed.buffers
    live=None
    if args.live_jsonl:
        args.live_jsonl.parent.mkdir(parents=True,exist_ok=True)
        live=args.live_jsonl.open('w',encoding='utf8',buffering=1)
    t0=time.perf_counter()+.1
    if live:
        live.write(json.dumps({'event':'start','source':args.video.name,'start_at':t0})+'\n')
    feed.start_at.value=t0;feed.go.set()
    previous_idx=-1;previous=None;tracks=np.empty((0,5))
    last_anchor=-100;history=AnchorFrameHistory(period)
    anchors=[];rows={};anchors_applied=0;last_applied=-1; rejected=0
    delayed=None;late_anchor_attempts=late_anchor_applied=0
    observed=deque(maxlen=4)
    last_refill=-100.;refill_attempts=refill_ok=0
    search_hint=None
    rotation_ref=None
    half_K=camera.calibration_matrix().copy()
    half_K[:2]*=.5
    half_K[:2,2]-=.5
    try:
        while True:
            with cond:
                if not cond.wait_for(lambda:slot[1] or slot[0]>previous_idx,timeout=1.):
                    if not feed.worker.is_alive():
                        raise RuntimeError('RGB feed exited before the last frame')
                    continue
                idx=next_camera_frame(slot,previous_idx,time.perf_counter(),period)
                if idx==previous_idx:
                    if slot[1]: break
                    continue
                lane=idx%2
                stamp=2+3*lane
                pts,due,arrival=slot[stamp:stamp+3]
                gray=buffers[lane].copy()
            start=time.perf_counter()
            half=cv2.resize(gray,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
            current_frame=(idx,pts,half)
            history.append(current_frame)
            if delayed is not None:
                delayed.append(current_frame)
            row=None
            if previous is not None and pts-last_anchor<2:
                tracks=track(previous,half,tracks)
                prior=observed[-1][1] if observed and 0<pts-observed[-1][0]<=.06 else None
                row,verified=pose(camera,tracks,prior=prior)
                if row is not None:
                    tracks=verified
                elif not observed or pts-observed[-1][0]>.45:
                    tracks=np.empty((0,5))
            else:
                tracks=np.empty((0,5))
            outcome='flow' if row else 'unlocalized'
            for cfg in matchers.values():
                try:msg=cfg['results'].get_nowait()
                except queue.Empty:
                    if not cfg['worker'].is_alive():
                        raise RuntimeError('A map matcher exited during tracking.')
                    continue
                if msg[0]=='error':raise RuntimeError(msg[1])
                _,aid,kind,new_tracks,seconds=msg
                anchors.append(dict(query_frame=aid,available_frame=idx,method=kind,inliers=len(new_tracks),solve_s=seconds))
                cfg['busy']=False
                images=history.since(aid) if len(new_tracks)>=14 else []
                if images and not (row and len(tracks)>=75 and last_applied-aid>7):
                    new_tracks=sample_spatial_tracks(new_tracks,camera.width,camera.height)
                    if len(images)>60 or pts-images[0][1]>=1.5:
                        if (row is None or len(tracks)<55) and (delayed is None or aid>delayed.query_frame):
                            delayed=DelayedAnchor(kind,images,new_tracks)
                            late_anchor_attempts+=1
                        continue
                    j=0
                    while j<len(images)-1 and len(new_tracks)>=6:
                        next_j=min(j+(1 if len(new_tracks)<75 else 3),len(images)-1)
                        new_tracks=track(images[j][2],images[next_j][2],new_tracks)
                        j=next_j
                    if j<len(images)-1:
                        continue
                    proposed,verified=pose(camera,new_tracks)
                    if proposed is None and row is None and len(tracks)>=6 and len(new_tracks)>=6:
                        measured=combine_map_observations(camera,new_tracks,tracks)
                        proposed,verified=pose(camera,measured)
                        if not split_support(camera,proposed,verified):
                            proposed=None
                    new_tracks=verified
                    if proposed is not None and consistent(row,proposed,new_tracks):
                        if row is not None:
                            mixed=sample_spatial_tracks(np.vstack((new_tracks,tracks)),camera.width,camera.height)
                            refined,kept=pose(camera,mixed)
                            if refined:
                                proposed,new_tracks=refined,kept
                        row,tracks=proposed,new_tracks
                        outcome=kind+'+flow';last_anchor=max(last_anchor,images[0][1])
                        last_applied=max(last_applied,aid);anchors_applied+=1
                    elif proposed is not None:
                        rejected+=1
            if delayed is not None:
                # The search may already be several seconds old. Distribute the
                # catch-up work across incoming frames and defer pose output
                # until the observations actually reach the current image.
                if pts-delayed.started>1.5 or (row is not None and len(tracks)>=55):
                    delayed=None
                else:
                    state=delayed.advance()
                    if state=='ready':
                        recovered,verified=solve_delayed_anchor(camera,delayed.tracks,tracks,row)
                        if recovered is not None:
                            row,tracks=recovered,verified
                            outcome=delayed.kind+'+flow'
                            last_anchor=pts
                            last_applied=max(last_applied,delayed.query_frame)
                            anchors_applied+=1
                            late_anchor_applied+=1
                    if state!='pending':
                        delayed=None
            if row is None and rotation_ref is not None:
                at,image,reference=rotation_ref
                fresh=pts-observed[-1][0]<=4 and pts-at<=.15
                search_hint=rotated_hint(image,half,reference,half_K) if fresh else None
                if search_hint is not None:
                    rotation_ref=pts,half,search_hint
                elif not fresh:
                    rotation_ref=None
            if refill is not None and (row is None or len(tracks)<85) and pts-last_refill>=.085:
                hint=row if row is not None else search_hint or prediction(observed,pts)
                if hint is not None:
                    last_refill=pts;refill_attempts+=1
                    multi=row is None or len(tracks)<42
                    extra=refill.match(half,hint,multiple=multi)
                    if multi:extra=sample_spatial_tracks(extra,camera.width,camera.height)
                    if row is None and len(tracks)>=6 and len(extra)>=6:
                        extra=combine_map_observations(camera,extra,tracks)
                    patch,new_tracks=pose(camera,extra)
                    if patch is not None and consistent(hint,patch,new_tracks):
                        # During recovery require two independent 3D-to-2D fits
                        # of spatially separated patches, without the pose prior.
                        if row is not None or split_support(camera,patch,new_tracks):
                            if row is not None:
                                mixed=sample_spatial_tracks(np.vstack((new_tracks,tracks)),camera.width,camera.height)
                                joint,support=pose(camera,mixed)
                                if joint:
                                    patch,new_tracks=joint,support
                            row,tracks=patch,new_tracks;outcome='patch+flow'
                            last_anchor=pts;last_applied=idx;refill_ok+=1
            if row is not None:
                search_hint=row
                rotation_ref=pts,half,row
                if observed and pts-observed[-1][0]>.2:
                    observed.clear()
                observed.append((pts,row))
            for kind,cfg in matchers.items():
                weak=row is None or len(tracks)<55
                if kind=='supplement' and not weak:
                    continue
                interval=.28 if kind in ('orb','supplement') or row is None else .55
                if not cfg['busy'] and pts-cfg['last']>=interval:
                    hint=(row or search_hint or prediction(observed,pts)) if weak and kind=='sift' else None
                    cfg['requests'].put((idx,gray,hint));cfg.update(busy=True,last=pts)
            finished=time.perf_counter()
            rec=dict(frame=idx,name=f'q{idx:06}.jpg',time=pts,valid=int(row is not None),status=outcome,
                     arrival_ms=(arrival-due)*1000,queue_ms=(start-arrival)*1000,
                     processing_ms=(finished-start)*1000,latency_ms=(finished-due)*1000,last_anchor_source=last_applied)
            if row:
                rec.update(row)
            elif search_hint is not None:
                # These fields are independent of the full-pose validity and never
                # supply a camera centre or drive the route instruction.
                rec.update({f'heading_only_f{a}':search_hint['f'+a] for a in 'xyz'})
                rec.update(heading_only_age_s=pts-observed[-1][0],
                           heading_only_inliers=search_hint['rotation_inliers'],
                           heading_only_median_deg=search_hint['rotation_median_deg'])
            if live:
                live.write(json.dumps({'event':'pose',**rec},separators=(',',':'))+'\n')
            rows[idx]=rec
            previous=half;previous_idx=idx
        elapsed=time.perf_counter()-t0
        source_times=feed.finish()
        if live:
            live.write(json.dumps({'event':'eof','source':args.video.name,'last_frame':previous_idx})+'\n')
    finally:
        if live:
            live.close()
    fields='name frame time valid status cx cy cz fx fy fz ux uy uz inliers median_px coverage bins inlier_ratio pairs method arrival_ms queue_ms processing_ms latency_ms last_anchor_source heading_only_fx heading_only_fy heading_only_fz heading_only_age_s heading_only_inliers heading_only_median_deg'.split()
    allrows=[]
    for i,pts in enumerate(source_times):
        allrows.append(rows.get(i,dict(name=f'q{i:06}.jpg',frame=i,time=pts,valid=0,status='dropped')))
    with args.out.open('w',newline='') as f:
        wr=csv.DictWriter(f,fields);wr.writeheader();wr.writerows(allrows)
    if anchors:
        with args.out.with_suffix('.anchors.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,anchors[0].keys());wr.writeheader();wr.writerows(anchors)
    good=[r for r in allrows if r['valid']]
    ms=[r['latency_ms'] for r in good]
    summary=dict(frames=len(allrows),processed=len(rows),valid=len(good),duration=source_times[-1],stream_wall_s=elapsed,
                 deadline_ms=1000*period,dropped=len(allrows)-len(rows),source=args.video.name,mode=args.mode,
                 deadlines_met=sum(m<=1000*period for m in ms),valid_latency_ms_percentiles=np.percentile(ms,[50,95,99,100]).tolist() if ms else [],
                 first_fix=good[0]['time'] if good else None,first_available_s=good[0]['time']+good[0]['latency_ms']/1000 if good else None,
                 heading_only_frames=sum('heading_only_fx' in r for r in allrows),
                 output_hz=len(good)/elapsed,startup_excluded=True,anchors_processed=len(anchors),
                 anchors_applied=anchors_applied,anchor_conflicts=rejected,optional_refill_attempts=refill_attempts,
                 late_anchor_attempts=late_anchor_attempts,late_anchor_applied=late_anchor_applied,
                 optional_refill_applied=refill_ok,validity=dict(Counter(r['status'] for r in allrows)))
    args.out.with_suffix('.json').write_text(json.dumps(summary,indent=2))
    return summary


def emit(event,**fields):
    print(json.dumps(dict(event=event,**fields),separators=(',',':')),flush=True)


def serve(args,resources):
    for line in sys.stdin:
        run_id=None
        try:
            command=json.loads(line)
            if not isinstance(command,dict):
                raise ValueError('Expected a JSON object.')
            if command.get('cmd')=='shutdown':
                return
            if command.get('cmd')!='run':
                raise ValueError('Expected a run or shutdown command.')
            run_id=command['run_id']
            if not isinstance(run_id,str) or not run_id:
                raise ValueError('Missing run_id.')
            current=argparse.Namespace(**vars(args))
            current.video=Path(command['video'])
            current.out=Path(command['out'])
            current.live_jsonl=Path(command['live_jsonl']) if command.get('live_jsonl') else None
            current.preview_file=Path(command['preview_file']) if command.get('preview_file') else None
            current.limit=float(command.get('limit',0))
            if not np.isfinite(current.limit) or current.limit<0:
                raise ValueError('Invalid video duration limit.')
            summary=run_video(current,resources)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit('error',run_id=run_id,message=str(exc))
            _,_,matchers,feed=resources
            if (isinstance(exc,TrackerUnavailable) or not feed.worker.is_alive()
                    or any(not c['worker'].is_alive() for c in matchers.values())):
                break
        else:
            emit('done',run_id=run_id,summary=summary)


def main():
    ap=argparse.ArgumentParser()
    for k in ('video','map','model','out'):
        ap.add_argument('--'+k,type=Path,required=k in ('map','model'))
    ap.add_argument('--bank',type=Path)
    ap.add_argument('--live-jsonl',type=Path)
    ap.add_argument('--preview-file',type=Path,help='Publish the latest released color frame as a JPEG')
    ap.add_argument('--refill',type=Path,help='Optional verified map-patch correspondences')
    ap.add_argument('--relocalization-bank',type=Path,help='Optional supplemental SIFT landmarks from the frozen mapping recordings')
    ap.add_argument('--query-calibration',type=Path,help='Independent query camera JSON; defaults to map/query_camera.json')
    ap.add_argument('--mode',choices=['sift','orb','both'],default='sift')
    ap.add_argument('--limit',type=float,default=0)
    ap.add_argument('--resident',action='store_true',help='Preload the map, then accept JSONL replay commands on stdin')
    args=ap.parse_args()
    if not args.resident and (args.video is None or args.out is None):
        ap.error('--video and --out are required for one-shot tracking')
    if args.mode in ('orb','both') and args.bank is None:
        ap.error('--bank is required for the ORB matcher')
    load_start=time.perf_counter()
    try:
        with tracker_resources(args) as resources:
            if args.resident:
                emit('ready',load_s=time.perf_counter()-load_start)
                serve(args,resources)
            else:
                print(json.dumps(run_video(args,resources),indent=1),flush=True)
    except Exception as exc:
        if args.resident:
            emit('error',run_id=None,message=str(exc))
        raise

if __name__=='__main__':
    main()
