"""实验二　基于 TextCNN 的情感分类

python main.py 仅使用标准库，从报告所用的原始统计量复算指标。
完整实验需另备项目数据与依赖。请在项目的工作副本中运行，以免覆盖原结果。
在含 exp01/ 的项目根目录执行 python main.py --run 训练两组模型，需实验一权重、清单及三份 CSV。
如已有 results/A.pt、B.pt，可用 python main.py --run "Great sound but the battery is awful" 推理。
依赖 PyTorch、numpy、pandas、matplotlib 和 scikit-learn。
"""
import sys


def check_summary():
    # results/scores.csv 的混淆矩阵，按真实负类、正类排列。
    for name, tn, fp, fn, tp in [('A', 436, 58, 130, 377), ('B', 418, 76, 104, 403)]:
        accuracy = (tn + tp) / (tn + fp + fn + tp)
        f1 = (tn / (2 * tn + fp + fn)) + (tp / (2 * tp + fp + fn))
        print(name, f"准确率 {accuracy:.2%}，宏平均 F1 {f1:.4f}，差评召回率 {tn/(tn+fp):.2%}")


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
    """Shared CSV and preprocessing contract for experiments 1 and 2 (stdlib only)."""
    import csv
    import hashlib
    import html
    import json
    import re
    import unicodedata
    from dataclasses import dataclass
    from pathlib import Path

    PREPROCESSING = {
        "version": 1, "language": "English", "unicode": "NFKC",
        "lowercase": True, "html_unescape": True, "remove_html_tags": True,
        "token_pattern": r"[a-z]+(?:'[a-z]+)?|[0-9]+", "remove_stopwords": False,
        "combine": "title + space + text",
    }


    def tokenize(text):
        text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
        return re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())


    @dataclass(frozen=True)
    class Review:
        label: int  # Amazon CSV: 1=negative, 2=positive. Lab 2 maps these to 0/1.
        title: str
        text: str

        def tokens(self):
            return tokenize(self.title + " " + self.text)

        def key(self):
            # Compare model-visible text, irrespective of sentiment label.
            return hashlib.sha256(" ".join(self.tokens()).encode()).digest()


    def read_reviews(path):
        """Read headerless Amazon CSV or label/polarity,title,text/content header."""
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            first = True
            for row in reader:
                if not row or not any(s.strip() for s in row):
                    continue
                fields = [s.strip().lower() for s in row]
                if first and fields in (["label", "title", "text"],
                                        ["polarity", "title", "text"],
                                        ["label", "title", "content"]):
                    first = False
                    continue
                first = False
                if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                    raise ValueError(f"{path}: CSV line {reader.line_num}: expected label 1/2,title,text")
                review = Review(int(row[0]), row[1].strip(), row[2].strip())
                if not review.tokens():
                    raise ValueError(f"{path}: CSV line {reader.line_num}: empty English text")
                yield review


    def write_reviews(path, rows):
        with Path(path).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["label", "title", "text"])
            writer.writerows((r.label, r.title, r.text) for r in rows)


    def sha256(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()


    def write_json(path, value):
        Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


    def exclusion_keys(paths):
        return {row.key() for path in paths for row in read_reviews(path)}


    def require_training_file(path):
        if Path(path).stem.lower() in {"dev", "test", "valid", "validation"}:
            raise ValueError("Do not use a development/test file for training. Supply a training CSV.")


    def write_table(path, fields, rows):
        with Path(path).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


    """Labs 1 and 2. Run from the project directory."""
    import json,sys
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import torch
    from torch import nn
    from sklearn.metrics import f1_score, confusion_matrix
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    R=Path('results')
    R.mkdir(exist_ok=True)
    SEED=42
    torch.set_num_threads(4)


    L=Path('exp01')
    OUT=L/'outputs'
    W=OUT/'window_5'
    pre=json.loads((W/'preprocessing.json').read_text())
    stop=set(pre['stopwords'])
    vocab=json.loads((W/'vocab.json').read_text())['token_to_id']

    def tokens(text):
        """Match the original experiment 1 notebook, including contractions and stopwords."""
        return [w for w in tokenize(text) if w not in stop]

    def prepare():
        """Use all original training and test rows. Remove validation overlap only."""
        manifest=json.loads((OUT/'run_manifest.json').read_text())
        rows=[]
        for split,path in [('train',L/'data/train_sample.csv'),('dev',L/'splits/dev.csv'),('test',L/'splits/test.csv')]:
            expected=manifest['train_sha256'] if split=='train' else manifest['exclusion_files'][path.name]
            assert sha256(path)==expected, f'Unexpected file {path}'
            for i,r in enumerate(read_reviews(path)):
                text=r.title+' '+r.text
                words=tokens(text)
                rows.append(dict(split=split,source_row=i,text=text,y=r.label-1,key=' '.join(words),ids=tuple(encode(text,vocab))))
        df=pd.DataFrame(rows)
        sets={k:set(g.ids) for k,g in df.groupby('split')}
        assert not sets['train'].intersection(sets['dev']|sets['test'])
        omit=(df.split=='dev')&df.ids.isin(sets['test'])
        print('Excluded validation rows (0-based):',df.loc[omit,'source_row'].tolist())
        df=df[~omit].drop(columns='ids').copy()
        print('Embedding SHA256',sha256(W/'embedding.npy'))
        print('Vocabulary SHA256',sha256(W/'vocab.json'))
        print('Truncated by split',df.groupby('split').key.apply(lambda a:sum(len(s.split())>100 for s in a)))
        df[['split','source_row','y']].to_csv(R/'split.csv',index_label='id')
        return df

    def neighbors(s):
        from gensim.models import KeyedVectors
        for win,path in [(2,OUT/'window_2_vectors.kv'),(5,W/'vectors.kv')]:
            kv=KeyedVectors.load(str(path))
            print(win,kv.most_similar(s,topn=5) if s in kv else 'OOV')

    class CNN(nn.Module):
        def __init__(self,n):
            super().__init__()
            self.emb=nn.Embedding(n,128,padding_idx=0)
            self.conv=nn.ModuleList(nn.Conv2d(1,100,(k,128)) for k in (3,4,5))
            self.out=nn.Sequential(nn.Dropout(.5),nn.Linear(300,2))
        def forward(self,x):
            h=self.emb(x).unsqueeze(1)
            return self.out(torch.cat([layer(h).relu().flatten(2).amax(2) for layer in self.conv],1))

    def encode(s,v):
        return ([v.get(t,1) for t in tokens(s)]+[0]*100)[:100]

    @torch.no_grad()
    def probs(net,x):
        net.eval()
        return torch.cat([net(batch).softmax(1)[:,1] for batch in x.split(64)]).numpy()

    def train(df):
        v=vocab
        x,y={},{}
        for k,g in df.groupby('split'):
            x[k]=torch.tensor([encode(s,v) for s in g.text]);y[k]=torch.tensor(g.y.values)
        history=[];scores=[]
        test=df[df.split=='test'].copy()
        test['oov']=test.key.map(lambda s:' '.join(t for t in s.split()[:100] if t not in v))
        fig,ax=plt.subplots(1,2,figsize=(10,4))
        for tag in 'AB':
            torch.manual_seed(SEED)
            net=CNN(len(v))
            if tag=='B': net.emb.weight.data.copy_(torch.from_numpy(np.load(W/'embedding.npy')))
            # Resetting the seed before creating each network must reproduce every other layer.
            if tag=='A':
                shared={k:val.clone() for k,val in net.state_dict().items() if k!='emb.weight'}
            else:
                assert all(torch.equal(net.state_dict()[k],val) for k,val in shared.items())
                assert np.array_equal(net.emb.weight.detach().numpy(),np.load(W/'embedding.npy'))
                print('Verified same non-embedding weights and exact lab 1 matrix')
            opt=torch.optim.Adam(net.parameters(),lr=.001)
            for e in range(1,11):
                net.train(); loss=0
                for ids in torch.randperm(len(y['train'])).split(64):
                    opt.zero_grad()
                    l=nn.functional.cross_entropy(net(x['train'][ids]),y['train'][ids])
                    l.backward();opt.step();loss+=l.item()*len(ids)
                f=f1_score(y['dev'],probs(net,x['dev'])>.5,average='macro')
                history.append([tag,e,loss/len(y['train']),f]);print(history[-1])
            torch.save(net.state_dict(),R/f'{tag}.pt')
            p=probs(net,x['test']);test[tag]=p
            truth=y['test'].numpy()
            scores.append([tag,(truth==(p>.5)).mean(),f1_score(truth,p>.5,average='macro'),*confusion_matrix(truth,p>.5).ravel()])
            h=np.array([row[1:] for row in history if row[0]==tag])
            for j,title in enumerate(['Train loss','Dev Macro-F1']):
                ax[j].plot(h[:,0],h[:,j+1],label=tag);ax[j].set_title(title);ax[j].legend()
        fig.savefig(R/'curves.png');plt.close(fig)
        for name,rows,cols in [('cnn_log',history,'model epoch loss dev_f1'),('scores',scores,'model accuracy macro_f1 TN FP FN TP')]:
            pd.DataFrame(rows,columns=cols.split()).to_csv(R/(name+'.csv'),index=False)
        test.to_csv(R/'test.csv',index_label='id');print(scores)

    def demo(s):
        v=vocab
        if len(s.split())==1:
            neighbors(s.lower())
        print(tokens(s),encode(s,v)[:len(tokens(s))])
        for tag in 'AB':
            net=CNN(len(v));net.load_state_dict(torch.load(R/f'{tag}.pt',weights_only=True))
            print(tag,'P(positive)',probs(net,torch.tensor([encode(s,v)]))[0])

    if __name__=='__main__':
        if len(sys.argv)>1: demo(' '.join(sys.argv[1:]))
        else:
            df=prepare();print(df.groupby(['split','y']).size());train(df)
