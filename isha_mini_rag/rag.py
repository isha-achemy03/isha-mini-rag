import math, re
from collections import Counter
from dataclasses import dataclass

def tokenize(t): return re.findall(r"[a-z0-9]+", t.lower())

@dataclass
class Document:
    id: str
    text: str
    title: str = ""

class MiniRAG:
    """TF-IDF retrieval + extractive answer, no dependencies."""
    def __init__(self):
        self.docs=[]; self.idf={}; self.vectors=[]
    def add(self, doc_id, text, title=""):
        self.docs.append(Document(doc_id,text,title)); self._index(); return self
    def add_many(self, docs):
        for d in docs: self.docs.append(Document(d["id"],d["text"],d.get("title","")))
        self._index(); return self
    def _index(self):
        n=len(self.docs); df=Counter()
        tokenized=[tokenize(d.text+" "+d.title) for d in self.docs]
        for toks in tokenized:
            for t in set(toks): df[t]+=1
        self.idf={t: math.log((1+n)/(1+c))+1 for t,c in df.items()}
        self.vectors=[self._vec(toks) for toks in tokenized]
    def _vec(self,toks):
        if not toks: return {}
        tf=Counter(toks); v={t:(c/len(toks))*self.idf.get(t,1.0) for t,c in tf.items()}
        norm=math.sqrt(sum(x*x for x in v.values())) or 1
        return {t:x/norm for t,x in v.items()}
    def search(self, query, k=3):
        if not self.docs: return []
        q=self._vec(tokenize(query))
        scored=[]
        for doc,vec in zip(self.docs,self.vectors):
            score=sum(q.get(t,0)*vec.get(t,0) for t in q)
            scored.append((score,doc))
        scored.sort(key=lambda x:-x[0])
        return [(doc,round(score,4)) for score,doc in scored[:k] if score>0]
    def answer(self, query, k=3):
        hits=self.search(query,k)
        if not hits: return {"answer":"No relevant document found.","sources":[]}
        q=set(tokenize(query)); best=""; best_score=-1
        for doc,_ in hits:
            for sent in re.split(r"(?<=[.!?])\s+", doc.text):
                score=len(q & set(tokenize(sent)))
                if score>best_score: best,best_score=sent.strip(),score
        return {"answer":best,"sources":[{"id":d.id,"title":d.title,"score":s} for d,s in hits]}
