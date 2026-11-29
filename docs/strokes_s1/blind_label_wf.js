export const meta = {
  name: 'blind-stroke-labels',
  description: 'Blind stroke-type labels for badminton hit sheets: two independent passes plus a tie-break vote',
  phases: [
    { title: 'Label', detail: 'two independent blind passes over every sheet' },
    { title: 'Tiebreak', detail: 'third blind vote where the passes differ' },
  ],
}

const DIR = args.dir
const ITEMS = args.items
const BATCH = args.batch || 10
const CLASSES = ['short_serve', 'long_serve', 'clear', 'smash', 'drop', 'lift', 'net_shot', 'cross_net', 'push', 'net_kill', 'drive', 'block', 'unknown']

const GUIDE = `You label badminton stroke types from review images of amateur games filmed by one fixed camera (usually behind one baseline; some videos are filmed from the side or a corner). Each image is ONE hit:
- top bar: item id, which player hits (near = closer to the camera, far = other side of the net; white box), the shot number in the rally, time since the previous hit and until the next hit and who makes it.
- top row: 4 close-ups of the hitter at -0.20 s, -0.07 s, contact, +0.13 s (yellow dots = recent shuttle detections).
- bottom row: a wide view at contact and at the next hit (or 1.5 s later) with the shuttle track drawn from contact (red) to the next hit (blue); the receiver has a green box when known.
Shuttle detections can be missing or include false points (other courts, lights), so judge from all evidence together.

Classes (pick exactly one):
- short_serve: the serve (normally shot #1), low and short, lands near the front service line; receiver plays it low near the net.
- long_serve: a serve that goes high and deep (incl. flick / doubles long serves); receiver moves back.
- clear: overhead contact (racket above the head), shuttle goes high and deep to the opponent's back court.
- smash: overhead, fast and steeply downward; short flight (often < 0.7 s); receiver defends low (block / lift / drive).
- drop: overhead swing but slow; shuttle falls into the opponent's front or middle court; receiver moves forward and plays it low.
- lift: underarm contact (usually front / mid court), shuttle goes high to the opponent's back court; receiver usually then hits overhead at the back.
- net_shot: soft shot from near the net that just crosses and falls near the opponent's net (straight).
- cross_net: like net_shot but cross-court.
- push: flat push from the front / mid court to the opponent's mid or back court, not high.
- net_kill: hitter at the net hits a shuttle just above the tape steeply down.
- drive: flat, fast shot at about shoulder / net height, roughly horizontal flight, quick reply.
- block: soft reply to a smash, shuttle drops short into the opponent's front court.
- unknown: you cannot tell with reasonable confidence (e.g. hitter hidden, no flight visible).
The strongest evidence is usually: contact height (overhead vs underarm), where and how high the shuttle travels, the flight time, and where / how the receiver plays it (overhead at the back vs low at the front).
sure = true only when the type is clear from what you see; otherwise false (still give your best class, or unknown).`

const SCHEMA = {
  type: 'object',
  properties: {
    labels: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          i: { type: 'integer' },
          stroke: { type: 'string', enum: CLASSES },
          sure: { type: 'boolean' },
          reason: { type: 'string' },
        },
        required: ['i', 'stroke', 'sure', 'reason'],
      },
    },
  },
  required: ['labels'],
}

function chunks(a, n) { const out = []; for (let k = 0; k < a.length; k += n) out.push(a.slice(k, k + n)); return out }
function prompt(ids, tag) {
  return `${GUIDE}\n\nRead each of these ${ids.length} images with the Read tool (one at a time, look at all panels), then return one label per item id (the id is the file name and is also printed in the top bar). Keep each reason under 20 words, naming the evidence you used.\n` +
    ids.map(i => `${DIR}/${i}.jpg`).join('\n') + `\n(${tag})`
}
async function label(ids, tag, phase) {
  const r = await agent(prompt(ids, tag), { label: `${tag}:${ids[0]}-${ids[ids.length - 1]}`, phase, schema: SCHEMA })
  const out = {}
  for (const l of (r && r.labels) || []) if (ids.includes(l.i)) out[l.i] = l
  return out
}

phase('Label')
const A_ids = chunks([...ITEMS].sort((a, b) => a - b), BATCH)
const N = ITEMS.length
const B_order = [...ITEMS].sort((a, b) => ((a * 7919) % 104729) - ((b * 7919) % 104729))
const B_ids = chunks(B_order, BATCH)
const res = await parallel([
  ...A_ids.map(ids => () => label(ids, 'passA', 'Label').then(x => ({ pass: 'A', x }))),
  ...B_ids.map(ids => () => label(ids, 'passB', 'Label').then(x => ({ pass: 'B', x }))),
])
const A = {}, B = {}
for (const r of res.filter(Boolean)) Object.assign(r.pass === 'A' ? A : B, r.x)
log(`pass A ${Object.keys(A).length}/${N}, pass B ${Object.keys(B).length}/${N}`)

phase('Tiebreak')
const need = ITEMS.filter(i => !A[i] || !B[i] || A[i].stroke !== B[i].stroke)
const C_order = [...need].sort((a, b) => ((a * 104723) % 7919) - ((b * 104723) % 7919))
const resC = await parallel(chunks(C_order, BATCH).map(ids => () => label(ids, 'passC', 'Tiebreak')))
const Cl = {}
for (const r of resC.filter(Boolean)) Object.assign(Cl, r)
log(`tie-break ${Object.keys(Cl).length}/${need.length}`)
return { A, B, C: Cl }
