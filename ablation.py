"""Reproduce the HW4 ablation. Default is offline retrieval; --with-generator calls the fixed model."""
import argparse, csv, json, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
import hw4

parser=argparse.ArgumentParser()
parser.add_argument('--with-generator',action='store_true')
parser.add_argument('--data-folder', default='public_test')
args=parser.parse_args()
f=Path(args.data_folder); corpus=hw4.load_corpus(f/'corpus'); questions=hw4.load_json(f/'questions.json'); gold=hw4.load_json(f/'ground_truth.json')
structured={name:hw4.chunk_document(name,html) for name,html in corpus.items()}

def naive_chunks(tables):
    chunks=[]; splitter=RecursiveCharacterTextSplitter()
    for name,html in corpus.items():
        soup=BeautifulSoup(html,'html.parser')
        if tables:
            for t in soup.find_all('table'): t.replace_with(hw4.table_to_text(str(t)))
        text=soup.get_text(' ',strip=True)
        metadata=structured[name][0].metadata
        chunks.extend(Document(page_content=x,metadata=dict(metadata)) for x in splitter.split_text(text))
    return chunks

def eligible(chunk,parsed):
    md=chunk.metadata; name=hw4._key(md['company']); year=parsed['fiscal_year']; dtype=parsed['doc_type']
    if name not in [hw4._key(x) for x in parsed['companies']] or md['doc_type']!=dtype: return False
    if year is None: return True
    if dtype=='annual_report': return year in (md['fiscal_year'],md['fiscal_year']-1)
    if dtype=='earnings_call': return year in (md['fiscal_year'],md['fiscal_year']+1)
    return year in range(md['fiscal_year']-1,md['fiscal_year']+3)

results=[]
for version in range(7):
    chunks=naive_chunks(version==1) if version<2 else sum(structured.values(),[])
    tokens=(lambda x:x.lower().split()) if version<3 else hw4._tokens
    bm=BM25Okapi([tokens(c.page_content) for c in chunks]); index={'chunks':chunks,'bm25':bm}
    retrieval={}
    for qid,q in questions.items():
        if version==6:
            retrieval[qid]=hw4.retrieve(index,q); continue
        scores=bm.get_scores(tokens(q)); ids=sorted(range(len(chunks)),key=lambda i:scores[i],reverse=True)
        if version<4:
            chosen=ids[:5]
        else:
            p=hw4.parse_query(q); eligible_ids=[i for i in ids if eligible(chunks[i],p)]
            names=[hw4._key(x) for x in p['companies']]
            available={hw4._key(chunks[i].metadata['company']) for i in eligible_ids}
            if names and all(x in available for x in names):
                chosen=[]
                for name in names:
                    chosen += [i for i in eligible_ids if hw4._key(chunks[i].metadata['company'])==name][:max(1,5//len(names))]
                chosen=sorted(chosen,key=lambda i:scores[i],reverse=True)[:5]
            else:
                chosen=ids[:5] if version==4 else []
        retrieval[qid]=[chunks[i] for i in chosen]
    if args.with_generator:
        def run_answer(item):
            qid,q=item
            try: return hw4.generate(q,retrieval[qid])
            except Exception as e: return 'ERROR: '+str(e)
        with ThreadPoolExecutor(max_workers=8) as pool:
            answers=dict(zip(questions,pool.map(run_answer,questions.items())))
    else: answers={qid:'' for qid in questions}
    rows=[]
    for qid,q in questions.items():
        g=gold[qid]; r=retrieval[qid]
        rows.append({'id':qid,'question':q,'category':g['category'],'sources':';'.join(sorted({c.metadata['source'] for c in r})),
                     'retrieval_hit':hw4.retrieval_hit(r,g) if g['evidence'] else '',
                     'abstained':not bool(r),'answer':answers[qid],
                     'correct':hw4.answer_correct(answers[qid],g) if args.with_generator else ''})
    suffix='with_generator' if args.with_generator else 'offline'
    out=Path(f'ablation_V{version}_{suffix}.csv')
    with out.open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    answerable=[r for r in rows if gold[r['id']]['evidence']]; unanswerable=[r for r in rows if not gold[r['id']]['evidence']]
    stats={'version':'B0' if version==0 else f'V{version}', 'recall':sum(r['retrieval_hit'] for r in answerable)/len(answerable),
           'kept':sum(not r['abstained'] for r in answerable)/len(answerable), 'rejected':sum(r['abstained'] for r in unanswerable)/len(unanswerable),
           'accuracy':sum(r['correct'] for r in rows)/len(rows) if args.with_generator else None}
    results.append(stats);print(json.dumps(stats),flush=True)
with open(f'ablation_summary_{suffix}.json','w') as file: json.dump(results,file,indent=2)
