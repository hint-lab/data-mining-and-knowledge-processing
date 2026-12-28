"""实验三　医学文档实体与关系抽取

python main.py 仅使用标准库，从报告所用的原始统计量复算指标。
完整实验需另备项目数据与依赖。请在项目的工作副本中运行，以免覆盖原结果。
在含 data/cdr.txt 的项目根目录执行 python main.py --run，需 pandas。
先复用 results/ 下的请求记录。缺少缓存时需本地 Qwen2.5 1.5B 服务（端口 11559）。
知识表来自标题规则与 CDR 标注，人工复核另行进行。
"""
import sys


def check_summary():
    # 两次 extraction.csv 中的命中数、预测数、标注数。
    counts = [
        ('主实验A', 'entities', 22, 23, 64),
        ('主实验A', 'CID', 0, 11, 23),
        ('主实验B', 'entities', 25, 27, 64),
        ('主实验B', 'CID', 0, 11, 23),
        ('补充A', 'entities', 17, 20, 64),
        ('补充A', 'CID', 6, 8, 23),
        ('补充B', 'entities', 26, 30, 64),
        ('补充B', 'CID', 3, 5, 23),
    ]
    for tag, task, tp, predicted, gold in counts:
        print(tag, task, f"P={tp/predicted:.4f} R={tp/gold:.4f} F1={2*tp/(predicted+gold):.4f}")


if __name__ == "__main__":
    if not sys.argv[1:]:
        check_summary()
        print(__doc__)
        sys.exit(0)
    if sys.argv[1] != "--run":
        sys.exit(__doc__)
    del sys.argv[1]


# 以下为原实验的核心实现。
if __name__ == "__main__":
    """Local, deterministic requests. Store all source sentences with stable IDs."""
    import json,re
    from pathlib import Path
    R=Path('results')
    (R/'fewshot').mkdir(parents=True,exist_ok=True)
    model='qwen2.5:1.5b'
    import urllib.request
    def request(port,path,**body):
        req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/'+path,json.dumps(body).encode(),{'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=240) as r:return json.load(r)
    def embed_batch(texts):
        return [x['embedding'] for x in request(11558,'embeddings',model='bge-m3',input=texts)['data']]
    def generate(prompt,limit):
        res=request(11559,'chat/completions',model=model,messages=[dict(role='user',content=prompt)],
            response_format={'type':'json_object'},seed=42,temperature=0,max_tokens=limit)
        return res['choices'][0]['message']['content']
    docs={}
    annotations=[]
    for line in Path('data/cdr.txt').read_text().splitlines():
        if '|t|' in line:
            d,title=line.split('|t|')
            docs[d]=[title]
        elif '|a|' in line:
            d,body=line.split('|a|')
            docs[d]+=re.split(r'(?<=\.) +(?=[A-Z])',body)
        else: annotations.append(line.split('\t'))
    chunks={f'{d}.{i}':s for d,doc in docs.items() for i,s in enumerate(doc)}
    def save(path,obj):
        path.write_text(json.dumps(obj,indent=2,ensure_ascii=False))

    """Prompt comparison on the CDR sample. Evaluate concept sets, then audit evidence."""

    import pandas as pd
    from collections import defaultdict
    base='''Extract from this English title and abstract. Return JSON only, in this form:
{"drugs":["name"],"diseases":["name"],"genes":[],"relations":[["drug","induces","disease",""]]}.
Use exact text spans. Allowed relation labels: treats, inhibits, induces, mutates. The fourth field is for evidence. Return empty lists if none.'''
    prompts={'A':base,'B':base+' For every relation copy the full supporting sentence verbatim into the fourth field. Omit relations without direct evidence.'}
    # BC5CDR is annotated for chemical-induced disease (CID), not treatments or genes.
    concept={};gold=set();links=set()
    for a in annotations:
        d=a[0]
        if a[1]=='CID': links.add((d,a[2],a[3]));continue
        for code in a[5].split('|'):
            if code=='-1':continue
            kind='drugs' if a[4]=='Chemical' else 'diseases'
            concept[d,kind,a[3].lower()]=code
            gold.add((d,kind,code))

    def metric(pred,ref):
        tp=len(pred&ref)
        return [len(pred),len(ref),tp,tp/max(1,len(pred)),tp/len(ref),2*tp/(len(pred)+len(ref))]
    def lookup(d,k,s): return concept.get((d,k,s.strip().lower()),'?'+s.lower())

    def run(fewshot=False):
        target=R/'fewshot' if fewshot else R
        active=prompts
        if fewshot:
            example='''Extract from the English title and abstract. Return JSON only. Copy actual names, never category names. Example input: Zedalin-induced frobitis.
Example output: {"drugs":["Zedalin"],"diseases":["frobitis"],"genes":[],"relations":[["Zedalin","induces","frobitis",""]]}.
Use exact text spans. Allowed relation labels: treats, inhibits, induces, mutates. The fourth field is for evidence. Return empty lists if none.'''
            active={k:example+v[len(base):] for k,v in prompts.items()}
        save(target/'prompts.json',active);save(target/'chunks.json',chunks)
        scores=[];rows=[];missing=[]
        for tag,prompt in active.items():
            entities=set();relations=set();bad=absent=total=0
            for d,doc in docs.items():
                path=target/f'{tag}_{d}.json'
                req=prompt+'\nText:\n'+'\n'.join(doc)
                if not path.exists() or json.loads(path.read_text())['prompt']!=req:
                    print(tag,d,flush=True)
                    save(path,dict(prompt=req,response=generate(req,550),model=model))
                raw=json.loads(path.read_text())['response']
                try: obj=json.loads(raw)
                except ValueError:
                    print('Invalid JSON',tag,d)
                    obj={}
                if not isinstance(obj,dict): obj={}
                for k in ['drugs','diseases']:
                    for s in obj.get(k,[]) or []:
                        if isinstance(s,str):entities.add((d,k,lookup(d,k,s)))
                for row in obj.get('relations',[]) or []:
                    total+=1
                    # Score semantic triples independently of missing/empty evidence fields.
                    if isinstance(row,list) and len(row)==4 and row[3] in [[],None]:
                        row=row[:3]+['']
                    valid=isinstance(row,list) and len(row) in [3,4] and all(isinstance(t,str) for t in row)
                    h,r,t,e=(row+[''])[:4] if valid else ('','','',str(row))
                    key=(d,lookup(d,'drugs',h),lookup(d,'diseases',t))
                    if r=='induces': relations.add(key)
                    hit=next((i for i,s in enumerate(doc) if s==e and h and t and h.lower() in s.lower() and t.lower() in s.lower()),None)
                    invalid=not valid or r not in ['treats','inhibits','induces','mutates'] or not h or not t or any(x.lower() in ['drug','disease','gene'] or x.lower() not in ' '.join(doc).lower() for x in [h,t])
                    bad+=invalid;absent+=hit is None
                    rows.append([tag,h,r,t,d,hit,e,invalid,key in links and r=='induces','待核验'])
            for task,p,g in [('entities',entities,gold),('CID',relations,links)]:
                scores.append([tag,task,*metric(p,g),total,bad,bad/max(total,1),absent])
                for item in sorted(g-p):missing.append([tag,task,*item])
        pd.DataFrame(missing,columns=['prompt','task','doc_id','type_or_head','concept']).to_csv(target/'missed.csv',index=False)
        pd.DataFrame(rows,columns='prompt head relation tail doc_id para_id evidence illegal CID_match verification'.split()).to_csv(target/'review.csv',index=False)
        df=pd.DataFrame(scores,columns='prompt task predicted gold TP precision recall F1 rows illegal illegal_rate no_exact_quote'.split())
        df.to_csv(target/'extraction.csv',index=False);print(df.to_string(index=False))

    """Reconstruct the auxiliary title index from annotated spans and explicit syntax."""
    from collections import defaultdict



    def candidates():
        # The title is segment 0. CDR offsets span the concatenated title + abstract.
        for d, (title, *_) in docs.items():
            marks = [a for a in annotations if a[0] == d and a[1] != 'CID'
                     and int(a[2]) <= len(title)]
            for a in marks:
                assert title[int(a[1]):int(a[2])] == a[3]
            for head in (a for a in marks if a[4] == 'Chemical'):
                for tail in (a for a in marks if a[4] == 'Disease'):
                    # Require a linking expression between the two annotated spans.
                    forward = title[int(head[2]):int(tail[1])].strip().lower()
                    reverse = title[int(tail[2]):int(head[1])].strip().lower()
                    if forward == '-induced' or reverse in ('induced by', 'from'):
                        yield d,head,tail,(forward or reverse)


    def build():
        index = defaultdict(list)
        records, checks = [], []
        path = R/'fewshot'/'review.csv'
        review = pd.read_csv(path, dtype=str, keep_default_na=False)
        for d, head, tail, cue in candidates():
            h, t = head[3], tail[3]
            key = d+'.0'
            supported = (d,head[5],tail[5]) in links
            checks.append(dict(doc_id=d,head=h,tail=t,cue=cue,CID_match=supported,
                               evidence=chunks[key]))
            if not supported:
                continue
            matches = review[(review.doc_id==d) & (review['head'].str.lower()==h.lower()) &
                             (review['tail'].str.lower()==t.lower()) & (review.relation=='induces')]
            records.append(dict(head=h,relation='induces',tail=t,doc_id=d,para_id=0,
                                evidence=chunks[key],verification='CDR gold + literal check',
                                source='https://pubmed.ncbi.nlm.nih.gov/'+d+'/',
                                also_extracted_by=','.join(sorted(set(matches.prompt))) or 'gold only'))
            for term in [h,t]:
                index[term.lower()].append(key)
        save(R/'triples.json', records)
        save(R/'index.json', index)
        pd.DataFrame(checks).to_csv(R/'title_checks.csv',index=False)
        pd.DataFrame(records).to_csv(R/'triples.csv',index=False)



    run(False)
    run(True)
    build()
