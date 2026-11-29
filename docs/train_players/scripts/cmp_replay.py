import sys,json,time; sys.path.insert(0,'/Volumes/T7/RallyIQ_training/players/scripts'); import base
k=sys.argv[1]; t0=time.time(); t,r=base.replay.replay(k,'auto'); print('replay',round(time.time()-t0),'s',r.match_format)
base.save(t,f'{base.PL}/tracks/base_{k}.json')
ref=json.load(open(f'{base.rt.H}/train_v11/inputs/new_runs/{k}/players.json'))
A={f['frame']:{p['player_id']:p['bbox'] for p in f['players']} for f in json.loads(t.model_dump_json())['frames']}
B={f['frame']:{p['player_id']:p['bbox'] for p in f['players']} for f in ref['frames']}
same=sum(1 for f in B if A.get(f)==B[f]); print('frames identical',same,len(B))
