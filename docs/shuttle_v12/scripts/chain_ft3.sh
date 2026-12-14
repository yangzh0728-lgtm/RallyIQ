#!/bin/bash
cd /Volumes/T7/RallyIQ_training/shuttle_v12
until grep -q "^saved epoch" logs/ft3_train.log; do sleep 60; done
for k in $(awk '{print $1}' ~/Desktop/RallyIQ/train_v5/ids.txt); do
  [ -f ckpt/cands_ft3/$k.json ] || nice -n 10 ~/RallyIQ/.venv/bin/python scripts/detrange.py ckpt/ft3/ft3.pt ft3 $k
done
~/RallyIQ/.venv/bin/python - <<'PY'
import json,os
s,d='ckpt/cands_ft3','ckpt/cands_ft3_t30'; os.makedirs(d,exist_ok=True)
for n in os.listdir(s):
    if n.startswith('.') or not n.endswith('.json'): continue
    doc=json.load(open(f'{s}/{n}'))
    doc['frames']={f:{**v,'candidates':[c for c in v['candidates'] if c[2]>=0.3]} for f,v in doc['frames'].items()}
    doc['frames']={f:v for f,v in doc['frames'].items() if v['candidates']}
    json.dump(doc,open(f'{d}/{n}','w'))
PY
sed 's|cands_ft2_t30|cands_ft3_t30|; s|"ft2_f3d"|"ft3_f3d"|' ckpt/tune_cfg_ft2.json | python3 -c "import json,sys;c=json.load(sys.stdin);print(json.dumps([x for x in c if x['name'] in('base_f3d','ft3_f3d')]))" > ckpt/tune_cfg_ft3.json
NP=3 nice -n 10 ~/RallyIQ/.venv/bin/python scripts/tune.py ckpt/tune_cfg_ft3.json ckpt/tune_ft3.json > logs/tune_ft3.log 2>&1
echo CHAINDONE >> logs/tune_ft3.log
