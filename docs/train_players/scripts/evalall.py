"""evalall.py NAME [--held] [k=v ...]: replay tracking (code in $RTREPO, tracker overrides k=v) -> coverage, jumps, hits/attribution.
Dev only unless --held. Summary -> ckpt/summary_NAME.json and one line per group on stdout."""
import sys,os,json,subprocess; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import base
args=[a for a in sys.argv[1:] if not a.startswith('--')]; held='--held' in sys.argv
name=args[0]; ov=args[1:]; py=sys.executable; S=os.path.dirname(os.path.abspath(__file__))
env={**os.environ,'RTREPO':os.environ.get('RTREPO',os.path.expanduser('~/RallyIQ-players'))}
subprocess.run(['nice','-n','10',py,f'{S}/runall.py',name,*ov],check=True,env=env,stdout=subprocess.DEVNULL)
import covmetric,jumps
out={}
for grp,keys in (('dev',base.DEV),)+((('held',base.HELD),('held2',base.HELD2)) if held else ()):
    tot,per=covmetric.evaluate(f'{base.PL}/tracks/{name}',keys)
    n=tot.get('players',0)+tot.get('missing',0)
    cov={'coverage':round((tot.get('covered',0)+tot.get('missing_filled',0))/max(n,1),4),'det_cov':round(tot.get('covered',0)/max(tot.get('players',1),1),4),
         'all4':round(tot.get('all4',0)/max(tot.get('frames',1),1),4),'extra':tot.get('extra_boxes',0),'frames':tot.get('frames',0)}
    J=sum(jumps.jumps(json.load(open(f'{base.PL}/tracks/{name}/{k}.json')))[0] for k in keys)
    if grp=='held2': out[grp]={**cov,'jumps':J}; continue
    r=subprocess.run(['nice','-n','10',py,f'{S}/hiteval.py',name,'--keys',','.join(keys)],env=env,capture_output=True,text=True)
    if r.returncode: print(r.stderr[-3000:]); sys.exit(1)
    H=json.load(open(f'{base.PL}/ckpt/hits_{name}.json'))
    t={x:sum(H[k]['hits'][x] for k in keys) for x in ('tp','fp','fn')}; A={x:sum(H[k]['attr'][x] for k in keys) for x in H[keys[0]]['attr']}
    out[grp]={**cov,'jumps':J,'hitF1':round(2*t['tp']/max(2*t['tp']+t['fp']+t['fn'],1),4),'hits':t,'attr':f"{A['ok']}/{A['matched']}",'attr_tracked':f"{A['tracked']}/{A['n']}",
              'attr_errs':{k:H[k]['errs'] for k in keys if H[k]['errs']}}
json.dump(out,open(f'{base.PL}/ckpt/summary_{name}.json','w'),indent=1)
for g,o in out.items(): print(name,g,json.dumps({x:v for x,v in o.items() if x!='attr_errs'}))
