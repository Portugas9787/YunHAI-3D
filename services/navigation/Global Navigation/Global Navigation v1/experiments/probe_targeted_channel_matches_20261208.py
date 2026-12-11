"""Bounded training-only pair probe across the disputed aisle, in a separate DB."""
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import numpy as np
from build_channel_map_20261208 import RAW, WORK, ROOT, geometry, checked_inputs, load, digest, save_json, readonly


def main():
    info, rows = checked_inputs()
    expected = load(RAW/'matching.complete')['database_sha256']
    if digest(RAW/'database.db') != expected:
        raise ValueError('Base matching DB is not sealed')
    target=WORK/'targeted_aisle_probe'
    if target.exists():
        raise FileExistsError('Preserve previous probe; use an explicit new path')
    target.mkdir()
    shutil.copy2(RAW/'database.db',target/'database.db')
    queries=[r for r in rows if r['source']=='route_sample6.mp4' and 38.<=r['time']<=61.][::3]
    refs=[r for r in rows if (r['source']=='route_sample1.mp4' and 147.<=r['time']<=160.)
          or (r['source']=='route_sample5.mp4' and 48.<=r['time']<=63.)]
    pairs=sorted({tuple(sorted((q['name'],r['name']))) for q in queries for r in refs})
    with readonly(target/'database.db') as db:
        names={i:n for i,n in db.execute('SELECT image_id,name FROM images')}
        attempted={tuple(sorted((names[a],names[b]))) for pid, in db.execute('SELECT pair_id FROM two_view_geometries')
                   for a,b in [divmod(pid,2147483647)]}
    pending=[p for p in pairs if p not in attempted]
    pairset, pending_set, query_names = set(pairs), set(pending), {q['name'] for q in queries}
    pairfile=target/'targeted_pairs.txt'
    pairfile.write_text('\n'.join(' '.join(p) for p in pending)+'\n',encoding='utf8')
    save_json(target/'request.json',dict(base_database_sha256=expected,manifest_hash=info['manifest_hash'],
        held_out_sources=info['held_out_sources'],queries=queries,references=refs,proposed=len(pairs),new_attempts=len(pending),
        query_selection='Sample6 38..61s every third sampled frame, based only on registered training trajectory; all old inner-branch reference samples in fixed windows'))
    print(f'[targeted] {len(queries)} sample6 images x {len(refs)} inner-branch images; {len(pending)} new pairs',flush=True)
    if pending: geometry._match(target,pairfile)
    by_name={r['name']:r for r in rows}
    counts=Counter();strong=[];feature_support=defaultdict(lambda: {'inner':set(),'outer':set()})
    with readonly(target/'database.db') as db:
        for pid,n in db.execute('SELECT pair_id,rows FROM two_view_geometries WHERE rows>=15'):
            a,b=divmod(pid,2147483647);na,nb=names[a],names[b]
            ra,rb=by_name[na],by_name[nb]
            if rb['source']=='route_sample6.mp4': ra,rb=rb,ra;na,nb=nb,na
            if ra['source']!='route_sample6.mp4':continue
            pair=tuple(sorted((na,nb)))
            if pair in pairset:
                counts[rb['source']]+=1
                strong.append(dict(query=na,query_time=ra['time'],reference=nb,reference_source=rb['source'],reference_time=rb['time'],inliers=n,new_pair=pair in pending_set))
            bank=('inner' if ((rb['source']=='route_sample1.mp4' and 147.<=rb['time']<=160.)
                             or (rb['source']=='route_sample5.mp4' and 48.<=rb['time']<=63.))
                  else 'outer' if ((rb['source']=='route_sample2.mp4' and 54.<=rb['time']<=67.)
                                  or (rb['source']=='route_sample3.mp4' and 77.<=rb['time']<=92.)) else None)
            if bank and na in query_names:
                n,c,data=db.execute('SELECT rows,cols,data FROM two_view_geometries WHERE pair_id=?',(pid,)).fetchone()
                xy=np.frombuffer(data,np.uint32).reshape(n,c)
                feature_support[na][bank].update(map(int,xy[:,0 if names[a]==na else 1]))
    cycles=[dict(query=q,shared_query_features=len(s['inner']&s['outer'])) for q,s in feature_support.items()]
    report=dict(base_database_sha256=expected,database_sha256=digest(target/'database.db'),
        request_sha256=digest(target/'request.json'),held_out_sources=info['held_out_sources'],
        proposed=len(pairs),new_attempts=len(pending),strong_pair_counts=dict(counts),strong_pairs=strong,
        new_strong_pairs=sum(p['new_pair'] for p in strong),shared_query_feature_counts=cycles,
        max_shared_query_features=max((c['shared_query_features'] for c in cycles),default=0),
        interpretation='Verified 2D multiview constraints only. A passing pair or feature cycle is not a pose/metric-accuracy guarantee; no model, baseline DB or query calibration is modified.')
    save_json(target/'completed.json',report)
    print({k:v for k,v in report.items() if k not in ('strong_pairs','shared_query_feature_counts')},flush=True)


if __name__=='__main__':main()
