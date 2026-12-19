"""One-off (D-019): best-of-3 humor rewrite of train/val replies into data/coaching/raw/humor/v3.jsonl (resumable)."""
import json,sys,random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import v3_prompt as v3
from pantry_pilot_models.data_gen import coaching_generate as cg
HEAD=v3.HEAD.replace('Return a JSON array of {"id","comment","suggestion","comment_zh","suggestion_zh","message_zh"} (zh = natural Simplified Chinese translation).',
 'For each item write 3 candidate comments with different comic angles, then pick the funniest one that still follows every rule (best = 0, 1 or 2), and one suggestion. The comment must be funny first; the nutrition point, if any, goes in the suggestion. Return a JSON array of {"id","comments":[3 strings],"best":int,"suggestion"}.')
assert HEAD!=v3.HEAD
key=cg.load_gemini_api_key(); lim=cg.RateLimiter(30)
ids={json.loads(l)['id'] for s in ('train','val') for l in open(f'data/coaching/{s}.jsonl')}
recs=[r for r in (json.loads(l) for l in open('data/coaching/raw/replies.jsonl')) if r['id'] in ids and 'distress' not in r['meta']['tags']]
out=Path('data/coaching/raw/humor/v3.jsonl')
done={json.loads(l)['id'] for l in open(out) if json.loads(l).get('chosen')} if out.exists() else set()
todo=[r for r in recs if r['id'] not in done]
print('todo',len(todo),file=sys.stderr)
for s in range(0,len(todo),12):
    b=todo[s:s+12]
    try:
        res={x['id']:x for x in cg.request_json_array(HEAD+json.dumps([v3.item(r) for r in b],ensure_ascii=False),call_fn=cg.call_gemini,model="gemini-3.5-flash",temperature=1.0,api_key=key,rate_limiter=lim) if isinstance(x.get('id'),str)}
    except Exception as e:
        print('fail',s,e,file=sys.stderr); continue
    with open(out,'a') as f:
        for r in b:
            x=res.get(r['id']) or {}; cs=[c.strip() for c in x.get('comments',[]) if isinstance(c,str)]; sg=(x.get('suggestion') or '').strip()
            best=x.get('best') if isinstance(x.get('best'),int) and 0<=x.get('best',-1)<len(cs) else 0
            order=([best] if cs else [])+[i for i in range(len(cs)) if i!=best]
            chosen=next((cs[i] for i in order if sg and not v3.problems(r,cs[i],sg)),None)
            f.write(json.dumps({"id":r['id'],"verdict":v3.verdict(r)[0],"comments":cs,"best":best,"suggestion":sg,"chosen":chosen},ensure_ascii=False)+'\n')
    print(s+12,file=sys.stderr)
