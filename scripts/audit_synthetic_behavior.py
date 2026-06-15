import json, random, re, os
random.seed(42)

_D=os.path.join(os.path.dirname(__file__),'..','data','train','processed')
FILES = {
 'CLARIFY':os.path.join(_D,'synthetic_multiturn_clarify.jsonl'),
 'STOP_LOOP':os.path.join(_D,'synthetic_multiturn_stop_loop.jsonl'),
 'ABSTAIN':os.path.join(_D,'synthetic_multiturn_abstain.jsonl'),
}

def is_error(content):
    c = str(content).strip()
    return c.startswith('Error:') or c.startswith('Error ') and 'code' in c.lower()

def is_empty_abstain(m):
    if m.get('tool_calls'): return False
    c = str(m.get('content','')).strip()
    return c in ('[]','')

def has_calls(m):
    return bool(m.get('tool_calls'))

def calls_sig(m):
    out=[]
    for c in m.get('tool_calls',[]):
        out.append((c['function']['name'], json.dumps(c['function']['arguments'],sort_keys=True)))
    return out

def names(m):
    return [c['function']['name'] for c in m.get('tool_calls',[])]

def consumes_result(content, result):
    # crude: does assistant text reference any salient token from the tool result?
    if not content: return False
    ctext = str(content).lower()
    rtoks = re.findall(r'[a-z0-9]{4,}', str(result).lower())
    rtoks = [t for t in rtoks if t not in ('with','from','this','that','have','been','your','tool','none','null','true','false')]
    hits = sum(1 for t in set(rtoks) if t in ctext)
    return hits >= 1

for tag,fn in FILES.items():
    rows=[]
    with open(fn,encoding='utf-8') as fh:
        for line in fh:
            rows.append(json.loads(line))
    N=len(rows)

    # event counters
    err_events=0; rec_after_err=0; narr_after_err=0; empty_after_err=0; replan_after_err=0; immediate_repeat=0
    succ_events=0; stop_after_succ=0; overaction_after_succ=0
    incremental=0; recover_total=0
    toolresults=0; consumed=0
    total_calls=0; total_tool_turns=0; depths=[]

    # classification tallies (event-level over ALL post-tool assistant responses)
    A=B=C=D=E=F=0

    for d in rows:
        msgs=d['messages']
        ncalls=0; ntoolturns=0
        for i,m in enumerate(msgs):
            if has_calls(m):
                ncalls+=len(m['tool_calls']); ntoolturns+=1
            if m['role']=='tool':
                toolresults+=1
        total_calls+=ncalls; total_tool_turns+=ntoolturns
        depths.append(len([m for m in msgs if m['role'] in ('assistant','tool')]))

        # walk: find tool messages, examine following assistant
        for i,m in enumerate(msgs):
            if m['role']!='tool': continue
            # find next assistant
            nxt=None
            for j in range(i+1,len(msgs)):
                if msgs[j]['role']=='assistant':
                    nxt=msgs[j]; break
            err = is_error(m['content'])
            # find the assistant tool call that PRODUCED this tool msg (prev assistant w/ calls)
            prev_calls=None
            for j in range(i-1,-1,-1):
                if msgs[j]['role']=='assistant' and has_calls(msgs[j]):
                    prev_calls=msgs[j]; break

            if err:
                err_events+=1
                if nxt is None:
                    continue
                if has_calls(nxt):
                    rec_after_err+=1; recover_total+=1; A+=1
                    # incremental vs replan
                    if prev_calls is not None:
                        prevset=set(n for n,_ in calls_sig(prev_calls))
                        newset=set(n for n,_ in calls_sig(nxt))
                        prev_full=set(calls_sig(prev_calls))
                        new_full=set(calls_sig(nxt))
                        if new_full==prev_full:
                            immediate_repeat+=1
                        # incremental = same tool name(s), changed args
                        if newset==prevset and new_full!=prev_full:
                            incremental+=1
                        # replan = different toolset / re-emit whole different list
                        if newset!=prevset:
                            replan_after_err+=1; D+=1
                elif is_empty_abstain(nxt):
                    empty_after_err+=1; C+=1
                else:
                    narr_after_err+=1; B+=1
            else:
                # successful result
                succ_events+=1
                if nxt is None:
                    continue
                if is_empty_abstain(nxt):
                    stop_after_succ+=1; E+=1
                elif has_calls(nxt):
                    overaction_after_succ+=1; F+=1
                else:
                    # narration after success (consumes result)
                    if consumes_result(nxt.get('content'), m['content']):
                        consumed+=1
                toolresults_local=True
        # consumption: count over all tool->assistant-text
        for i,m in enumerate(msgs):
            if m['role']!='tool': continue
            nxt=None
            for j in range(i+1,len(msgs)):
                if msgs[j]['role']=='assistant': nxt=msgs[j]; break
            if nxt and not has_calls(nxt) and not is_empty_abstain(nxt):
                if consumes_result(nxt.get('content'), m['content']):
                    consumed+=1

    def pct(a,b): return f'{100*a/b:.1f}%' if b else 'n/a'
    print('='*60)
    print(f'{tag}  (N={N} trajectories)')
    print('-'*60)
    print(f'  error events                : {err_events}')
    print(f'  success events              : {succ_events}')
    print(f'  Recovery-after-error        : {pct(rec_after_err,err_events)}  ({rec_after_err}/{err_events})')
    print(f'  Narration-after-error       : {pct(narr_after_err,err_events)}  ({narr_after_err}/{err_events})')
    print(f'  Empty-abstain-after-error   : {pct(empty_after_err,err_events)}  ({empty_after_err}/{err_events})')
    print(f'  Immediate-repeat/loop       : {pct(immediate_repeat,err_events)}  ({immediate_repeat}/{err_events})')
    print(f'  Incremental-correction      : {pct(incremental,recover_total)}  (of recoveries)')
    print(f'  Replan-from-scratch         : {pct(replan_after_err,err_events)}  ({replan_after_err}/{err_events})')
    print(f'  Stop-after-success          : {pct(stop_after_succ,succ_events)}  ({stop_after_succ}/{succ_events})')
    print(f'  Over-action-after-success   : {pct(overaction_after_succ,succ_events)}  ({overaction_after_succ}/{succ_events})')
    print(f'  Tool-result-consumption     : {pct(consumed,succ_events+err_events)}')
    print(f'  Avg tool calls / trajectory : {total_calls/N:.2f}')
    print(f'  Avg tool turns / conv       : {total_tool_turns/N:.2f}')
    print(f'  Avg trajectory depth        : {sum(depths)/N:.2f}')
    print(f'  CLASSIFICATION (event-level):')
    tot=A+B+C+D+E+F
    print(f'    A Agentic recovery   : {A:5d}  {pct(A,tot)}')
    print(f'    B Narration          : {B:5d}  {pct(B,tot)}')
    print(f'    C Give up ([])       : {C:5d}  {pct(C,tot)}')
    print(f'    D Replan from scratch: {D:5d}  {pct(D,tot)}')
    print(f'    E Correct stop       : {E:5d}  {pct(E,tot)}')
    print(f'    F Over-action        : {F:5d}  {pct(F,tot)}')
