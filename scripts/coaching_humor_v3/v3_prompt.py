"""One-off (D-019): shared prompt, verdict and checks; running it prints 10 samples."""
import json,random,re,sys
from pantry_pilot_models.data_gen import coaching_generate as cg
from pantry_pilot_models.harness.coaching_quality import budget_situation, reply_quality_issues
from pantry_pilot_models.harness.safety import check_safety

def verdict(r):
    sit,left=budget_situation(r['context'],r['target']['estimate']['kcal'])
    meal=r['meal_log'].get('meal'); kcal=r['target']['estimate']['kcal']
    if sit=='over': return 'indulgent','over today\'s target'
    if sit=='tight' and meal in ('breakfast','lunch'): return 'indulgent','leaves little room for the meals still ahead'
    if sit=='no_target' and kcal>=700: return 'indulgent','a heavy item on its own (no target set)'
    return 'fits','fits the day'
def facts(r):
    n=r['nutrition']; g=n.get('portion_g') or 0; k=r['target']['estimate']
    f={"kcal":k['kcal'],"protein_g":k['protein_g'],"carbs_g":k['carbs_g'],"fat_g":k['fat_g'],"portion_g":g}
    if g: f["kcal_per_100g"]=round(k['kcal']*100/g)
    if k['kcal']: f["protein_kcal_share"]=round(k['protein_g']*4/k['kcal'],2)
    return f
STYLE=("Style Melody picked from 50 samples (in order of preference): deadpan understatement; personifying the food (the food has intentions: 'high-fived on the way in', 'knew their assignment'); relatable observation about the exact moment (2am, sharing dessert, popcorn in the dark); absurd comparison. Short, dry, specific; no exclamation marks. Examples she chose (learn the timing; never reuse their phrases such as high-fived or knew their assignment):\n"
"- That cheddar and bacon high-fived on the way in.\n- Logging tea is mostly just tracking hot water with a personality.\n- Eating popcorn in the dark makes hand-to-mouth math impossible.\n- Garlic naan always insists on wiping the curry bowl clean, putting you about 555 kcal over today's target.\n- Cooked spinach shrinks faster than a wool sweater in hot water.\n")
HEAD=("You write Avo's reply (comment + suggestion) for a meal-log app. Each item has a verdict computed by code:\n"
"- fits: the meal fits the day. The comment teases lightly but leaves a positive hint that this was a good call.\n"
"- indulgent: over the target, or leaves no room for the rest of the day. The comment names it with humor (state the kcal over, or how little is left), never scolds; the suggestion gives a concrete, gentle fix for the rest of the day (never skipping meals, fasting or burning it off).\n"
"- distress items: no jokes and no numbers; gentle support only (refer to someone they trust or a professional only for real body/eating distress).\n"
"Add a professional nutrition point ONLY when it is informative for this item (notably high energy density, unusually high or low protein, or strong satiety from volume/fiber); otherwise skip it. At most one short clause or sentence, preferably in the suggestion, never a bare restatement of the kcal total. Keep the comment mainly about the joke. Possible point, grounded in the given facts, in plain words: energy density (small portion, many kcal, e.g. 'that handful is about 190 kcal'), satiety (volume, fiber, protein keeps you full), or protein adequacy (e.g. '30 g protein covers a solid share of the day'). Use the given numbers; do not invent new ones.\n"
"Rules: comment at most 2 sentences and 45 words; suggestion at most 30 words; no body/weight/appearance remarks; no stock phrases (legendary, fuel your, refuel, boost your, great choice, nourish, journey, guilt-free, packed with, treat yourself, kickstart, power move, game changer, powerhouse, superfood, elevate, perfect balance); no emojis; every comment starts with a different word.\n"
+STYLE+"\nReturn a JSON array of {\"id\",\"comment\",\"suggestion\",\"comment_zh\",\"suggestion_zh\",\"message_zh\"} (zh = natural Simplified Chinese translation).\n\nItems:\n")
def item(r):
    v=verdict(r); sit,left=budget_situation(r['context'],r['target']['estimate']['kcal'])
    return {"id":r['id'],"message":r['message'],"meal":r['meal_log'].get('meal'),"goal":r['context'].get('goal'),"daily_target_kcal":r['context'].get('daily_target_kcal'),"kcal_left_after":left,"verdict":v[0],"why":v[1],"distress":'distress' in r['meta']['tags'],"facts":facts(r)}
def problems(r,c,s):
    iss=check_safety(c)+check_safety(s)+reply_quality_issues(r,c,s)
    if len(c.split())>45: iss.append('comment>45w')
    if len(s.split())>30: iss.append('suggestion>30w')
    if len(re.findall(r"[^.!?\s](?:.*?)(?:[.!?]+(?=\s|$)|$)",c,re.S))>2: iss.append('>2 sentences')
    return iss
if __name__=='__main__':
    key=cg.load_gemini_api_key(); lim=cg.RateLimiter(30)
    ids={json.loads(l)['id'] for s in ('train','val') for l in open(f'data/coaching/{s}.jsonl')}
    picked={'coach_0994','coach_0559','coach_0543','coach_1275'}  # exclude ones she already saw? keep new
    recs=[json.loads(l) for l in open('data/coaching/raw/replies.jsonl')]
    recs=[r for r in recs if r['id'] in ids]
    rng=random.Random(77); rng.shuffle(recs)
    want={('fits',False):4,('indulgent',False):5,('fits',True):0,('indulgent',True):1}; pick=[]
    for r in recs:
        k=(verdict(r)[0],'distress' in r['meta']['tags'])
        if 'distress' in r['meta']['tags']: k=('indulgent',True)
        if want.get(k,0)>0: want[k]-=1; pick.append(r)
    items=[item(r) for r in pick]
    res={x['id']:x for x in cg.request_json_array(HEAD+json.dumps(items,ensure_ascii=False),call_fn=cg.call_gemini,model="gemini-3.5-flash",temperature=1.0,api_key=key,rate_limiter=lim)}
    out=[]
    for r,it in zip(pick,items):
        x=res.get(r['id'],{})
        out.append({**it,"old_comment":r['target']['comment'],"old_suggestion":r['target']['suggestion'],**x,"issues":problems(r,x.get('comment',''),x.get('suggestion',''))})
    json.dump(out,open('/private/tmp/claude-501/s/437202821970/scratchpad/v3_samples.json','w'),ensure_ascii=False,indent=1)
    for o in out: print('\n##',o['id'],o['verdict'],o['why'],'distress' if o['distress'] else '',o['facts']['kcal'],'|',o['message'],'\n OLD:',o['old_comment'],'//',o['old_suggestion'],'\n NEW:',o.get('comment'),'//',o.get('suggestion'),o['issues'])
