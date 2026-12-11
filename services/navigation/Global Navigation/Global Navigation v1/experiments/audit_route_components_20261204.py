"""Read graph/audit JSON and stream only selected COLMAP image observations.

No Reconstruction object, geometry mutation, graph repair, or publication.
Produces a component/temporal-break evidence report and actual-frame sheets.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_images_subset(path, selected):
    """Classic COLMAP images.bin; skip point arrays for all unselected images."""
    result={}
    dtype=np.dtype([("x","<f8"),("y","<f8"),("pid","<u8")])
    with Path(path).open("rb") as stream:
        total=struct.unpack("<Q",stream.read(8))[0]
        for _ in range(total):
            row=struct.unpack("<i7di",stream.read(64))
            name=bytearray()
            while True:
                char=stream.read(1)
                if not char:raise EOFError("Truncated image name")
                if char==b"\0":break
                name.extend(char)
            name=name.decode("utf-8")
            count=struct.unpack("<Q",stream.read(8))[0]
            if name not in selected:
                stream.seek(count*24,1);continue
            raw=np.frombuffer(stream.read(count*24),dtype=dtype)
            good=raw[raw["pid"]!=np.iinfo(np.uint64).max]
            q=np.asarray(row[1:5]);q=q/np.linalg.norm(q);w,x,y,z=q
            rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                               [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                               [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
            result[name]=dict(image_id=row[0],rotation=rotation,
                points={int(p["pid"]):np.array([p["x"],p["y"]]) for p in good},n2d=int(count))
    if set(result)!=set(selected):
        raise ValueError(f"Requested registered images not found: {sorted(set(selected)-set(result))}")
    return result


def source_runs(nodes):
    result=[]
    for source in dict.fromkeys(n["source"] for n in nodes):
        rows=sorted([n for n in nodes if n["source"]==source],key=lambda n:n["sample_index"])
        runs=[]
        for node in rows:
            if not runs or node["sample_index"]!=runs[-1][-1]["sample_index"]+1:runs.append([])
            runs[-1].append(node)
        result.append(dict(source=source,runs=[dict(samples=len(run),start_s=run[0]["source_time_s"],
            end_s=run[-1]["source_time_s"],first=run[0]["name"],last=run[-1]["name"]) for run in runs]))
    return result


def point_evidence(a,b):
    common=set(a["points"])&set(b["points"])
    angle=float(np.degrees(np.arccos(np.clip((np.trace(b["rotation"]@a["rotation"].T)-1)/2,-1,1))))
    motion=[float(np.linalg.norm(a["points"][p]-b["points"][p])) for p in common]
    return dict(registered_points_a=len(a["points"]),registered_points_b=len(b["points"]),
        direct_shared_landmarks=len(common),fraction_smaller=len(common)/max(1,min(len(a["points"]),len(b["points"]))),
        rotation_change_deg=angle,shared_pixel_displacement_p50=float(np.median(motion)) if motion else None,
        limitation="Shared point identities and rotations are model-internal; actual image pixels are shown separately.")


def contact_sheet(rows, images, path, title):
    width,height=340,218
    sheet=Image.new("RGB",(width*4,70+height*len(rows)),"#f8faf6")
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",16)
    draw.text((12,10),title,font=font,fill="#263d48")
    draw.text((12,36),"实际采样帧；没有插帧、裁切或模型修正。每行：前帧 / 断口左端 / 断口右端 / 后帧。",font=font,fill="#627078")
    for row,items in enumerate(rows):
        for col,item in enumerate(items):
            if item is None:continue
            x,y=col*width,70+row*height
            with Image.open(images/item["name"]) as original:
                thumbnail=original.convert("RGB");thumbnail.thumbnail((width,185))
                sheet.paste(thumbnail,(x,y))
            label=f"C{item['component']} {item['source']} {item['source_time_s']:.3f}s"
            draw.text((x+4,y+185),label,font=font,fill="#263d48")
    sheet.save(path,quality=91)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network",type=Path,default=ROOT/"results/all_videos_20261203/final_candidate_network")
    parser.add_argument("--images",type=Path,default=ROOT/".cache/all_videos_20261203/reconstruction/images")
    parser.add_argument("--output",type=Path,default=ROOT/"results/all_videos_20261203/network_rootcause")
    args=parser.parse_args()
    graph=read_json(args.network/"diagnostic_graph.json");diagnostic=read_json(args.network/"diagnostic.json")
    audit=read_json(diagnostic["inputs"]["audit"])
    nodes={n["id"]:n for n in graph["nodes"]}
    original={n["sample_index"]:n for n in nodes.values() if n["sample_index"] is not None}
    components=[]
    for cid in range(graph["component_count"]):
        members=[n for n in nodes.values() if n["component"]==cid]
        poses=[n for n in members if n["sample_index"] is not None]
        xy=np.array([n["xy"] for n in members])
        components.append(dict(component=cid,nodes=len(members),observed_samples=len(poses),
            xy_bounds=[xy.min(0).tolist(),xy.max(0).tolist()],
            height_range=[min(n["height"] for n in members),max(n["height"] for n in members)],sources=source_runs(poses)))
    breaks=[b for b in graph["breaks"] if b["reason"] in ("implausible_step","invalid_pose_gap")]
    selected=set();sheet_rows=[]
    for b in breaks:
        a,z=nodes[b["source"]],nodes[b["target"]]
        candidates=[original.get(a["sample_index"]-1),a,z,original.get(z["sample_index"]+1)]
        candidates=[n if n and n["source"]==a["source"] else None for n in candidates]
        for node in candidates:
            if node:selected.add(node["name"])
        if b["reason"]=="implausible_step":sheet_rows.append(candidates)
    raw=read_images_subset(Path(diagnostic["inputs"]["model"])/"images.bin",selected)
    enriched=[]
    for b in breaks:
        a,z=nodes[b["source"]],nodes[b["target"]]
        entry=dict(b,source_video=a["source"],a=a["name"],b=z["name"],time_a=a["source_time_s"],
            time_b=z["source_time_s"],components=[a["component"],z["component"]],
            graph_speed=b["distance"]/b["time_gap_s"],raw_observations=point_evidence(raw[a["name"]],raw[z["name"]]))
        data=audit["sources"][a["source"]]
        entry["audit_context"]=next((c for c in data["worst_interval_context"] if c["a"]==a["name"] and c["b"]==z["name"]),None)
        entry["nearby_segments"]=[e for e in data["segments"] if a["source_time_s"]-1.1<e["time_a"]<z["source_time_s"]+1.1]
        enriched.append(entry)
    rejected=[c for c in graph["junction_candidates"] if not c["accepted"]]
    cross=[]
    for c in rejected:
        a,z=nodes[c["source"]],nodes[c["target"]]
        if a["component"]!=z["component"]:
            cross.append(dict(c,components=[a["component"],z["component"]],
                              source_a=a.get("source"),source_b=z.get("source"),
                              time_a=a.get("source_time_s"),time_b=z.get("source_time_s")))
    report=dict(diagnostic_only=True,model_loaded_as_reconstruction=False,graph_modified=False,
        inputs=diagnostic["inputs"],config=graph["config"],components=components,temporal_breaks=enriched,
        rejected_candidates=len(rejected),cross_component_rejected_candidates=cross,
        within_component_rejected_candidates=len(rejected)-len(cross),
        rejection_reasons=dict(Counter(c["reason"] for c in rejected)),
        note="Graph components and zero shared-point cross-component candidates are observed facts; no obstacle clearance or true pose is inferred.")
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"components_and_breaks.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    contact_sheet(sheet_rows,args.images,args.output/"implausible_steps.jpg","11个实际步长断口及相邻采样帧")
    print(json.dumps(dict(output=str(args.output),components=[(c["component"],c["observed_samples"]) for c in components],
        cross_component_rejected=len(cross),streamed_images=len(raw),
        steps=[dict(source=b["source_video"],time=b["time_a"],**b["raw_observations"]) for b in enriched if b["reason"]=="implausible_step"]),ensure_ascii=False,indent=2))


if __name__=="__main__":main()
