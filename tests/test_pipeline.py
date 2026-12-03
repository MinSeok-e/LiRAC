import json
from types import SimpleNamespace
import numpy as np
import pytest

from lirac import pipeline
from lirac.io import load_npz


def setup_data(tmp_path):
    docs=tmp_path/'docs.jsonl'
    docs.write_text('\n'.join(json.dumps({'id':str(i),'text':f'Document {i}', 'label':'SECRET_GOLD_LABEL'}) for i in range(21)))
    emb=tmp_path/'embeddings.npy';np.save(emb,np.random.RandomState(3).normal(size=(21,6)))
    path=tmp_path/'candidates.npz'
    pipeline.prepare(SimpleNamespace(documents=str(docs),embeddings=str(emb),dataset='bank77',criterion=None,frozen=None,output=str(path)))
    return docs,path


class FakeClient:
    def __init__(self):
        self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create));self.calls=0
    def create(self,**kwargs):
        self.calls+=1
        assert 'SECRET_GOLD_LABEL' not in json.dumps(kwargs)
        assert kwargs['reasoning_effort']=='medium'
        ids=kwargs['response_format']['json_schema']['schema']['properties']['ranking']['items']['enum']
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({'ranking':ids,'same_topic_cutoff':8})),finish_reason='stop')],usage=None)


def test_prepare_dry_run_and_resume_without_new_calls(tmp_path,monkeypatch):
    docs,path=setup_data(tmp_path)
    fake=FakeClient();monkeypatch.setattr(pipeline,'api_client',lambda base_url:fake)
    args=SimpleNamespace(documents=str(docs),candidates=str(path),output=str(tmp_path/'llm'),model='gpt-5-mini-2025-08-07',
        reasoning='medium',retry_policy='ksc',workers=1,base_url=None,dry_run=True)
    pipeline.rank(args);assert fake.calls==0
    request=json.loads((tmp_path/'llm/example_request.json').read_text())
    assert 'SECRET_GOLD_LABEL' not in json.dumps(request)
    args.dry_run=False;pipeline.rank(args);assert fake.calls==21
    a=load_npz(tmp_path/'llm/ranking_cutoff.npz')
    assert a['rankings'].shape==(21,20) and np.all(a['cutoffs']==8)
    pipeline.rank(args);assert fake.calls==21
    args.reasoning='low'
    with pytest.raises(ValueError,match='configuration changed'):pipeline.rank(args)


def test_changed_document_order_rejected(tmp_path):
    docs,path=setup_data(tmp_path)
    docs.write_text('\n'.join(reversed(docs.read_text().splitlines())))
    with pytest.raises(ValueError,match='do not match'):
        pipeline.rank(SimpleNamespace(documents=str(docs),candidates=str(path)))


def test_truncated_reply_retries_with_historical_budget():
    from lirac.prompts import response_format
    limits=[]
    def create(**kwargs):
        limits.append(kwargs['max_completion_tokens'])
        text='' if len(limits)==1 else json.dumps({'ranking':['C001','C002'],'same_topic_cutoff':1})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text),
            finish_reason='length' if not text else 'stop')],usage=None)
    client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    config={'messages':[],'retry_policy':'ksc','max_completion_tokens':4000,'model':'test',
        'response_format':response_format(['C001','C002']),'reasoning_effort':'medium'}
    reply=pipeline.request_one(client,config,[5,7])
    assert limits==[4000,5000]
    assert reply['status']=='valid' and reply['parsed']['ranking_indices']==[5,7]


def test_embedding_batch_cache_resume(tmp_path,monkeypatch):
    docs=tmp_path/'docs.jsonl'
    docs.write_text('\n'.join(json.dumps({'id':str(i),'text':f'Text {i}'}) for i in range(3)))
    calls=[]
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(data=[SimpleNamespace(index=i,embedding=[float(i),1.]) for i in reversed(range(len(kwargs['input'])))])
    fake=SimpleNamespace(embeddings=SimpleNamespace(create=create))
    monkeypatch.setattr(pipeline,'api_client',lambda base_url:fake)
    args=SimpleNamespace(documents=str(docs),output=str(tmp_path/'e.npz'),model='test',batch_size=2,base_url=None)
    pipeline.embed(args)
    assert len(calls)==2 and load_npz(tmp_path/'e.npz')['embeddings'].shape==(3,2)
    pipeline.embed(args)
    assert len(calls)==2
    args.model='different'
    with pytest.raises(ValueError,match='cache settings changed'):pipeline.embed(args)


def test_custom_pipeline_finishes_with_cluster_assignments(tmp_path,monkeypatch):
    import sys
    from lirac.cli import main
    docs,path=setup_data(tmp_path)
    monkeypatch.setattr(pipeline,'api_client',lambda base_url:FakeClient())
    run=tmp_path/'llm'
    pipeline.rank(SimpleNamespace(documents=str(docs),candidates=str(path),output=str(run),model='test',
        reasoning='medium',retry_policy='ksc',workers=1,base_url=None,dry_run=False))
    out=tmp_path/'cluster'
    monkeypatch.setattr(sys,'argv',['lirac','cluster','--rankings',str(run/'ranking_cutoff.npz'),
        '--clusters','3','--output',str(out)])
    main()
    assignments=[json.loads(s) for s in (out/'assignments.jsonl').read_text().splitlines()]
    assert len(assignments)==21 and len({r['cluster'] for r in assignments})==3
    assert [r['id'] for r in assignments]==[str(i) for i in range(21)]
    assert 'metrics_percent' not in json.loads((out/'result.json').read_text())
