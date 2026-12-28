"""实验四　抽取结果辅助的文档问答系统

python main.py 仅使用标准库，从报告所用的原始统计量复算指标。
完整实验需另备项目数据与依赖。请在项目的工作副本中运行，以免覆盖原结果。
在项目根目录执行 python main.py --run 评测。需 numpy、pandas、pymilvus 和 milvus-lite。
输入为 data/cdr.txt、data/questions.tsv、results/index.json、results/vectors.npz 和问答缓存。
缺少向量时用 python main.py --run embed 调用本地 BGE-M3（端口 11558）。未缓存回答需端口 11559 的 Qwen2.5 1.5B。
"""
import sys


def check_summary():
    # 由首次 results/qa.csv 中各题的严格判分统计。
    failed = {'A': [12, 13, 14, 15, 16, 17, 18, 19, 20], 'B': [12, 13, 15, 16, 17, 18, 19, 20]}
    for tag, ids in failed.items():
        print(tag, "严格正确", 20 - len(ids), "/ 20")
    print("由错变对的题号", sorted(set(failed["A"]) - set(failed["B"])))
    # 第 14 题在两条路径下共享这三个片段，完整实体词形只命中标题。
    cosine = {"15602202.1": 0.6892, "15602202.0": 0.6518, "15602202.2": 0.5660}
    for bonus in (0, 0.12):
        scores = {k: v + bonus * (k == "15602202.0") for k,v in cosine.items()}
        print("标题加分", bonus, sorted(scores, key=scores.get, reverse=True))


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

    """One shared top ten, two rankings, one answer prompt."""

    import numpy as np
    import pandas as pd
    import hashlib
    import tempfile

    questions=pd.read_csv('data/questions.tsv',sep='\t')
    def embed(texts):
        out=[]
        for i in range(0,len(texts),8):
            out.extend(embed_batch(texts[i:i+8]))
        v=np.asarray(out,dtype=np.float32)
        assert v.shape==(len(texts),1024)
        return v

    def prepare():
        keys=list(chunks)
        texts=list(chunks.values())+questions.question.tolist()
        v=embed(texts)
        np.savez(R/'vectors.npz',keys=keys,vectors=v[:len(keys)],q=questions.question.tolist(),queries=v[len(keys):])


    class Search:
        def __init__(self):
            from pymilvus import MilvusClient
            a=np.load(R/'vectors.npz')
            self.keys=a['keys'].tolist()
            assert self.keys==list(chunks)
            self.q=dict(zip(a['q'],a['queries']))
            # Separate the live app from batch evaluation. Each instance owns its index.
            Path('.tmp').mkdir(exist_ok=True)
            self.directory=tempfile.TemporaryDirectory(prefix='dm-milvus-')
            self.db=MilvusClient(str(Path(self.directory.name)/'lab.db'))
            self.db.create_collection('abstracts',dimension=1024,metric_type='COSINE')
            self.db.insert('abstracts',[dict(id=i,vector=v.tolist()) for i,v in enumerate(a['vectors'])])
            self.index=json.loads((R/'index.json').read_text())
        def search(self,q):
            v=self.q[q] if q in self.q else embed([q])[0]
            hits=self.db.search(collection_name='abstracts',data=[v.tolist()],limit=10)[0]
            assert len(hits)==10
            matches={k:t for t,ids in self.index.items() if re.search(r'\b'+re.escape(t)+r'\b',q.lower()) for k in ids}
            a=[]
            for hit in hits:
                k=self.keys[hit['id']];sim=float(hit['distance'])
                a.append(dict(id=k,cos=sim,term=matches.get(k,''),score=sim+(.12 if k in matches else 0)))
            return a,sorted(a,key=lambda x:-x['score'])

    def answer(q,ranking):
        ids=[x['id'] for x in ranking[:3]]
        context='\n'.join(f'[{k}] {chunks[k]}' for k in ids)
        prompt='''Answer only from the excerpts. Use a short English phrase. Cite the IDs that support the entire answer. If any requested detail is missing, use UNKNOWN and no citations. Return only JSON like {"answer":"UNKNOWN","sources":[]}. Use strings for IDs.
'''+context+'\nQuestion: '+q
        path=R/('response_'+hashlib.sha256((model+prompt).encode()).hexdigest()[:16]+'.json')
        if not path.exists():save(path,dict(prompt=prompt,raw=generate(prompt,120)))
        raw=json.loads(path.read_text())['raw']
        try:
            obj=json.loads(raw)
            return str(obj['answer']),[str(k.get('id','') if isinstance(k,dict) else k).strip('[]') for k in (obj.get('sources') or [])]
        except (ValueError,TypeError,KeyError):return 'FORMAT_ERROR',[]

    def evaluate():
        engine=Search();logs=[];details={}
        for i,(q,ids,expected) in enumerate(questions.itertuples(index=False,name=None),1):
            need=set(ids.split())-{'-'}
            for tag,ranking in zip('AB',engine.search(q)):
                top=[x['id'] for x in ranking[:3]]
                reply,refs=answer(q,ranking)
                refused=reply.strip().upper()=='UNKNOWN'
                correct=(all(re.search(r'\b(?:'+rx+r')\b',reply,re.I) for rx in expected.split(';')) and not refused) if need else (refused and not refs)
                cited=need<=set(refs)<=set(top)
                kind='cross' if len(need)>1 else 'direct' if need else 'reject'
                logs.append([i,tag,kind,q,ids,' '.join(top),reply,' '.join(refs),len(need.intersection(top))/len(need) if need else None,int(correct),int(correct and cited)])
                details[str(i)+tag]=ranking
                print(i,tag,reply,refs,flush=True)
        df=pd.DataFrame(logs,columns='id track kind question gold top3 answer citations recall keyword_ok grounded_ok'.split())
        df.to_csv(R/'qa.csv',index=False);save(R/'rankings.json',details)
        print(df.groupby(['track','kind'])[['recall','keyword_ok','grounded_ok']].mean())
        engine.db.close()
        engine.directory.cleanup()
    if __name__=='__main__':
        import sys
        if 'embed' in sys.argv:prepare()
        else:evaluate()
