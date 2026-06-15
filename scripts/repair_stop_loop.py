import json, hashlib, os

_D=os.path.join(os.path.dirname(__file__),'..','data','train','processed')
SRC=os.path.join(_D,'synthetic_multiturn_stop_loop.jsonl')
OUT=os.path.join(_D,'synthetic_multiturn_stop_loop_repaired.jsonl')

def primary_arg(args):
    for v in args.values():
        if isinstance(v,str) and v.strip(): return v
    for v in args.values():
        return v
    return None

def synth_success(toolname, args):
    p=primary_arg(args)
    if p is not None:
        return f"Successfully retrieved the requested data for '{p}' using {toolname}. The operation completed and the results are available."
    return f"Successfully completed the {toolname} operation. The results are available."

rec=give=0
with open(SRC,encoding='utf-8') as fin, open(OUT,'w',encoding='utf-8') as fout:
    for line in fin:
        d=json.loads(line)
        msgs=d['messages']
        # shape guaranteed: u, Ac, t, Ac, t, At
        assert msgs[1]['role']=='assistant' and msgs[1].get('tool_calls')
        assert msgs[3]['role']=='assistant' and msgs[3].get('tool_calls')
        assert msgs[5]['role']=='assistant'
        # deterministic 60/40 split on content hash
        h=int(hashlib.md5(line.encode()).hexdigest(),16)
        recoverable = (h % 10) < 6
        if recoverable:
            fn=msgs[3]['tool_calls'][0]['function']
            msgs[4]['content']=synth_success(fn['name'], fn['arguments'])
            msgs[5]={'role':'assistant','content':'[]'}
            rec+=1
        else:
            # keep both errors; terminate with [] instead of give-up prose
            msgs[5]={'role':'assistant','content':'[]'}
            give+=1
        d['messages']=msgs
        fout.write(json.dumps(d,ensure_ascii=False)+'\n')
print(f'wrote {OUT}: recoverable(success->[]) ={rec}  give-up([]) ={give}')
