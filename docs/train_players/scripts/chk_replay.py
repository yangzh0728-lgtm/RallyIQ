import sys,os,json; sys.path.insert(0,os.path.dirname(__file__)); import base
for k in sys.argv[1:]:
    t,r=base.run_tracking(k); A={f['frame']:{p['player_id']:[round(v,1) for v in p['bbox']] for p in f['players']} for f in json.loads(t.model_dump_json())['frames']}
    ref=json.load(open(f'{base.art(k)}/players.json'))
    B={f['frame']:{p['player_id']:[round(v,1) for v in p['bbox']] for p in f['players']} for f in ref['frames']}
    print(k,r.match_format,'identical frames',sum(1 for f in B if A.get(f)==B[f]),'/',len(B))
