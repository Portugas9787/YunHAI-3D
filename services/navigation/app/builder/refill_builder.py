"""Build map reference patches for feature recovery while tracking."""
import cv2
import numpy as np
import pycolmap as p


def build(map_dir, target, *, names=None):
    rec=p.Reconstruction(map_dir/"sparse/0")
    camera=next(iter(rec.cameras.values()))
    records=sorted((im for im in rec.images.values() if names is None or im.name in names),
                   key=lambda im:im.name)
    count=len(records)
    w,h=camera.width//2,camera.height//2
    limit=250
    images=np.empty((count,h,w),np.uint8)
    uv=np.zeros((count,limit,2),np.float32)
    xyz=np.zeros((count,limit,3),np.float32)
    counts=np.zeros(count,np.int32)
    centers=np.zeros((count,3),np.float64)
    forwards=np.zeros_like(centers)
    ups=np.zeros_like(centers)
    depths=np.zeros(count,np.float64)
    for idx,im in enumerate(records):
        path=map_dir/"images"/im.name
        # The live tracker downsamples the decoded 1280x720 image using INTER_AREA.
        full=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_GRAYSCALE)
        small=cv2.resize(full,(w,h),interpolation=cv2.INTER_AREA)
        images[idx]=small
        corner=cv2.cornerMinEigenVal(small,blockSize=3)
        R=im.cam_from_world().rotation.matrix()
        centers[idx]=im.projection_center()
        forwards[idx]=R[2]
        ups[idx]=-R[1]
        options=[]
        for pt in im.get_observation_points2D():
            land=rec.point3D(pt.point3D_id)
            if land.track.length()<3 or land.error>2.6:
                continue
            coords=pt.xy*.5-.5
            x,y=np.rint(coords).astype(int)
            if not (9<=x<w-9 and 9<=y<h-9):
                continue
            q=float(corner[y-1:y+2,x-1:x+2].max())
            if q<=3e-5:
                continue
            score=np.sqrt(q)*np.log1p(min(land.track.length(),24))/(1+.5*land.error)
            options.append((score,int(pt.point3D_id),x,y,coords,land.xyz))
        # Spread references across the image so each PnP has evidence away from
        # the centre. Nearby SIFT orientations can describe the same corner.
        cells={}
        occupied=set()
        chosen=[]
        for row in sorted(options,key=lambda q:-q[0]):
            _,_,x,y,coords,world=row
            cell=(x*10//w,y*7//h)
            tiny=(x//4,y//4)
            if cells.get(cell,0)>=5 or tiny in occupied:
                continue
            occupied.add(tiny)
            cells[cell]=cells.get(cell,0)+1
            chosen.append((coords,world))
            if len(chosen)>=limit:
                break
        if chosen:
            coords,world=map(np.stack,zip(*chosen))
            n=len(chosen)
            uv[idx,:n]=coords
            xyz[idx,:n]=world
            counts[idx]=n
            depths[idx]=np.median((world-centers[idx])@forwards[idx])
        if idx%60==0:
            print(f"Reference patch bank {idx+1}/{count}",flush=True)
    # Kept uncompressed to load the projection and patch bank before replay begins.
    np.savez(target,images=images,uv=uv,xyz=xyz,counts=counts,centers=centers,
             forwards=forwards,ups=ups,depths=depths,K=camera.calibration_matrix())
    print("Wrote",target,"median selected points",np.median(counts),flush=True)
