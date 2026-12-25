"""Fault injection. Import the transport snapshot on PYTHONPATH. No provider or credential access."""
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch,MagicMock

import controller as api
import run
import official
import promotion
import batch_api as batch

M='deepseek-flash'
O='gpt-6-luna'
STAMP='20010101000000Z'
ROW=dict(id='fixture',messages=[dict(role='user',content='Is the box open?')])
def iso(seconds):
    return (dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=seconds)).strftime('%Y-%m-%dT%H:%M:%SZ')
def grant(db,cents=600,external=0):
    record=dict(source='owner_verified_credit_grants',linked_org_confirmed=True,keychain_mdat=STAMP,
                verified_utc=iso(-10),expires_utc=iso(172800),available_promo_cents=cents,
                other_usage_ceiling_cents=external)
    with db:
        db.execute("INSERT INTO access VALUES('openai',?,'ok')",(STAMP,))
    promotion.register(db,record,STAMP)
def fake(provider,secret,body):
    if provider=='deepseek':
        return dict(model=body['model'],system_fingerprint='pin',created=1750000000,
            usage=dict(prompt_tokens=400,prompt_cache_hit_tokens=150,prompt_cache_miss_tokens=250,
                       completion_tokens=20,completion_tokens_details=dict(reasoning_tokens=0),total_tokens=420),
            choices=[dict(finish_reason='stop',message=dict(content='Yes'))])
    return dict(model=body['model'],system_fingerprint='pin',created=1750000000,id='fake',status='completed',
        service_tier='default',output=[dict(type='message',content=[dict(type='output_text',text='Yes')])],
        usage=dict(input_tokens=400,input_tokens_details=dict(cached_tokens=150,cache_write_tokens=120,
                    cache_write_tokens_details=dict(ttl_30m_tokens=40,ttl_12h_tokens=80)),
                    output_tokens=20,output_tokens_details=dict(reasoning_tokens=0),total_tokens=420))
def submit(db,row=ROW,m=M,send=fake):
    return run.submit(db,row,m,'none','pilot','fixture','simulated',send=send)
def seed(db):
    with db:
        for model in run.PROVIDER:
            db.execute('INSERT INTO versions VALUES(?,1,?,?)',(model,model,'pin'))
def envelope(db,p):
    return run.balances(db,p,'main')[0]

class Faults(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.path=self.root/'fixture.sqlite3'
        self.db=run.open_db(self.path)
        self.addCleanup(self.db.close)
        seed(self.db)
    def test_provider_binding(self):
        campaign=api.Campaign(self.root,self.path,'deepseek',1,1)
        campaign.token=object()
        with patch.object(run,'submit',return_value=True) as send:
            self.assertEqual(campaign.worker((ROW,O,'none','pilot','fixture')),'provider_model_mismatch')
            send.assert_not_called()
        campaign.db.close()
    def test_identical_race(self):
        calls=[]
        def send(*args):
            calls.append(1)
            return fake(*args)
        def task(i):
            db=sqlite3.connect(self.path,timeout=30)
            try:return submit(db,dict(ROW,id=str(i)),send=send)
            finally:db.close()
        with ThreadPoolExecutor(16) as pool:
            self.assertEqual(sum(pool.map(task,range(64))),1)
        self.assertEqual(len(calls),1)
        self.assertEqual(envelope(self.db,'deepseek'),144000)
    def test_organization_shared_ceiling(self):
        grant(self.db,900,300)
        run.sync_legacy(self.db,run.UNIT)
        run.fund_rollouts(self.db,'openai',[(O,'none',run.UNIT)])
        def compete(i):
            db=sqlite3.connect(self.path,timeout=30)
            try:return run.reserve(db,str(i),O,'none','pilot','x','row',run.UNIT)
            except official.Failure as err:
                self.assertEqual(str(err),'promotion_insufficient_credit')
                return False
            finally:db.close()
        with ThreadPoolExecutor(16) as pool:
            self.assertEqual(sum(pool.map(compete,range(64))),4)
        self.assertEqual(envelope(self.db,'openai'),6*run.UNIT)
        self.assertEqual(run.TOTAL,dict(openai=195,deepseek=60))
        self.assertTrue(run.reserve(self.db,'game',O,'none','main','x','game',run.UNIT,rollout=True))
        self.assertEqual(envelope(self.db,'openai'),6*run.UNIT)
    def test_multiple_processes_and_ceiling(self):
        code="""import run,sys
db=run.open_db(__import__('pathlib').Path(sys.argv[1]))
for n in range(10):
 try:run.reserve(db,sys.argv[2]+'-'+str(n),'deepseek-flash','none','main','p','t',run.UNIT)
 except run.Failure as e:
  if str(e)!='spend_guard_main':raise
db.close()"""
        children=[subprocess.Popen([sys.executable,'-B','-c',code,str(self.path),str(i)]) for i in range(8)]
        self.assertEqual([p.wait(30) for p in children],[0]*8)
        self.assertEqual(envelope(self.db,'deepseek'),60*run.UNIT)
        self.assertEqual(self.db.execute('SELECT count(*) FROM requests').fetchone()[0],60)
    def test_process_death_before_after_transmission(self):
        code="""import run,os,sys,pathlib,json
db=run.open_db(pathlib.Path(sys.argv[1]));mode=sys.argv[2]
def fake(*args):
 if mode=='after':pathlib.Path(sys.argv[3]).write_text('mock accepted')
 os._exit(71)
run.submit(db,json.loads(sys.argv[4]),'deepseek-flash','none','pilot','x',None,send=fake)"""
        for i,stage in enumerate(('before','after')):
            row=dict(ROW,draw=i)
            sentinel=self.root/stage
            child=subprocess.run([sys.executable,'-B','-c',code,str(self.path),stage,str(sentinel),json.dumps(row)])
            self.assertEqual(child.returncode,71)
            self.assertEqual(sentinel.exists(),i==1)
            self.assertFalse(submit(self.db,row,send=lambda *_:self.fail('retry')))
        self.assertEqual(envelope(self.db,'deepseek'),2*run.reservation(run.request(ROW,M,'none')[1]))
    def test_success_then_local_settlement_failure(self):
        self.db.execute("""CREATE TRIGGER disk_failure BEFORE UPDATE OF result ON requests
                         BEGIN SELECT RAISE(ABORT,'disk fault'); END""")
        accepted=[]
        def send(*args):accepted.append(1);return fake(*args)
        with self.assertRaises(sqlite3.IntegrityError):submit(self.db,send=send)
        self.assertEqual(self.db.execute('SELECT result IS NULL,charge=reservation FROM requests').fetchone(),(1,1))
        self.assertFalse(submit(self.db,send=send))
        self.assertEqual(len(accepted),1)
    def test_success_then_export_failure(self):
        self.assertTrue(submit(self.db))
        path=self.root/'output.jsonl'
        with patch.object(run.os,'replace',side_effect=OSError('disk')):
            with self.assertRaises(OSError):run.export(self.db,[ROW],M,'none',path)
        self.assertFalse(submit(self.db))
        run.export(self.db,[ROW],M,'none',path)
        self.assertEqual(json.loads(path.read_bytes())['result']['status'],'completed')
    def test_network_http_no_nested_retry(self):
        for i,fault in enumerate(('timeout',429,500,502,503,'partial','malformed')):
            row=dict(ROW,draw=i)
            with patch.object(official.http.client,'HTTPSConnection') as conn:
                response=conn.return_value.getresponse.return_value
                response.status=fault if type(fault)==int else 200
                raw=json.dumps(fake('deepseek',None,{'model':M})).encode()
                if fault=='timeout':response.read.side_effect=TimeoutError()
                else:response.read.return_value=b'{' if fault=='malformed' else raw
                response.getheader.return_value=str(len(raw)+5) if fault=='partial' else None
                with self.assertRaises(official.Failure):submit(self.db,row,send=official.call)
                self.assertFalse(submit(self.db,row,send=official.call))
                self.assertEqual(conn.return_value.request.call_count,1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM requests WHERE charge=reservation AND json_extract(CAST(result AS TEXT),'$.status')='uncertain_charge'").fetchone()[0],7)
    def test_dedup_axes(self):
        def key(row=ROW,m=M,e='none'):return run.request(row,m,e)[0]
        baseline=key()
        self.assertEqual(baseline,key(dict(ROW,id='different',logprobs=True,top_logprobs=5)))
        changed=[key(m=O),key(m='deepseek-v4-pro'),key(e='high'),key(dict(ROW,max_output_tokens=128)),
                 key(dict(ROW,temperature=.3)),key(dict(ROW,draw=1)),
                 key(dict(ROW,messages=[dict(role='system',content='Task'),*ROW['messages']]))]
        self.assertEqual(len(set([baseline,*changed])),8)
        self.assertTrue(submit(self.db))
        other=dict(ROW,id='duplicate',logprobs=True)
        self.assertFalse(submit(self.db,other))
        out=self.root/'audit.jsonl'
        run.export(self.db,[other],M,'none',out)
        self.assertFalse(json.loads(out.read_bytes())['result']['logprobs'])
    def test_model_and_fingerprint_drift(self):
        for i,change in enumerate((dict(model='other'),dict(system_fingerprint='new'))):
            def send(*args):return dict(fake(*args),**change)
            with self.assertRaises(official.Failure):submit(self.db,dict(ROW,draw=i),send=send)
            expected='unexpected_model_or_tier' if i==0 else 'fingerprint_drift'
            self.assertEqual(self.db.execute('SELECT reason FROM holds').fetchone(),(expected,))
            with self.assertRaises(official.Failure):submit(self.db,dict(ROW,draw=20+i))
            with self.db:self.db.execute('DELETE FROM holds')
    def test_declared_prices_and_alias(self):
        for obj,key,value in ((run.RATES,M,(1,1,1,1)),(run.HOST,'deepseek','invalid.example'),
                             (run.ROUTE,'deepseek','/invalid'),(run.TOTAL,'deepseek',61)):
            with patch.dict(obj,{key:value}):
                with self.assertRaises(official.Failure):submit(self.db,send=lambda *_:self.fail('sent'))
        self.assertEqual(envelope(self.db,'deepseek'),0)
    def test_contradictory_usage(self):
        grant(self.db)
        failures=[dict(total_tokens=20000),dict(output_tokens_details=dict(reasoning_tokens=99)),
                  dict(input_tokens_details=dict(cached_tokens=200,cache_write_tokens=250)),
                  dict(input_tokens_details=dict(cache_write_tokens=5,cache_write_tokens_details={'ttl_30m_tokens':12})),
                  dict(input_tokens=0,total_tokens=20)]
        for i,change in enumerate(failures):
            def send(*args):
                raw=fake(*args);raw['usage'].update(change);return raw
            with self.assertRaises(official.Failure):submit(self.db,dict(ROW,draw=i),O,send)
        self.assertEqual(self.db.execute('SELECT count(*) FROM requests WHERE charge=reservation').fetchone(),(5,))
    def test_deepseek_estimate_boundaries(self):
        usage=fake('deepseek',None,{'model':M})['usage']
        for h1,h2,off in [('00:15','00:59',True),('00:59','01:00',False),('01:02','01:59',False),
                          ('03:59','04:00',False),('04:33','04:55',True),('05:59','06:00',False),
                          ('09:59','10:00',False),('10:04','10:20',True),('10:59','11:00',False)]:
            a,b,bound,price,billed=run.usage_amount(M,usage,*['2026-12-25T'+s+':00+00:00' for s in (h1,h2)])
            self.assertEqual((a,b,bound,price,billed),(400,20,144000,99900//(2 if off else 1),off))
        self.assertTrue(run.usage_amount(M,usage,'2026-12-26T02:00:00+00:00','2026-12-26T02:01:00+00:00')[-1])
    def test_cache_writes_and_reasoning(self):
        body=run.request(ROW,O,'high')[1]
        raw=fake('openai',None,body)
        raw['usage']['output_tokens_details']['reasoning_tokens']=17
        amount,result=run.extract(body,raw,'high',iso(-2),iso(-1))
        actual=150*10+130*100+40*125+80*250+20*500
        self.assertEqual(amount,400*250+20*500)
        self.assertTrue(actual<=amount<=run.reservation(body))
        self.assertEqual(round(result['cost_usd']*run.UNIT),150*10+250*100+20*500)
    def test_token_envelope(self):
        def large(*args):
            raw=fake(*args);raw['usage'].update(prompt_tokens=50000,total_tokens=50020,prompt_cache_miss_tokens=49850)
            return raw
        with self.assertRaises(official.Failure):submit(self.db,send=large)
        self.assertEqual(self.db.execute('SELECT reason FROM holds').fetchone(),('token_envelope',))
        self.assertEqual(self.db.execute('SELECT charge=reservation FROM requests').fetchone(),(1,))
    def test_expiry_between_reservation_and_egress(self):
        grant(self.db)
        orig=run.reserve
        def reserve(*args,**kw):
            answer=orig(*args,**kw)
            with self.db:
                rec=json.loads(self.db.execute('SELECT evidence FROM openai_funding').fetchone()[0])
                rec['expires_utc']=iso(15)
                self.db.execute('UPDATE openai_funding SET evidence=?',(json.dumps(rec),))
            return answer
        with patch.object(run,'reserve',side_effect=reserve):
            with self.assertRaises(official.Failure):submit(self.db,ROW,O,lambda *_:self.fail('post-expiry send'))
        self.assertEqual(self.db.execute('SELECT charge=reservation FROM requests').fetchone(),(1,))
    def test_poll_after_expiry_no_new_spend(self):
        grant(self.db)
        with patch.object(promotion.time,'time',return_value=dt.datetime.now().timestamp()+250000):
            promotion.poll_selection(self.db,STAMP)
            with self.assertRaises(official.Failure):promotion.poll_selection(self.db,'20000101000000Z')
            with self.assertRaises(official.Failure):submit(self.db,ROW,O)
    def test_unexpected_catalog(self):
        with self.db:self.db.execute("INSERT INTO catalog_pins VALUES(?,?)",(M,'original'))
        with self.assertRaises(official.Failure):
            run.listing(self.db,'deepseek',lambda _:None,lambda *_:{'data':[dict(id=M,created=1,version='new')]})
        self.assertEqual(self.db.execute('SELECT reason FROM holds').fetchone(),('model_catalog_drift',))

if __name__=='__main__':unittest.main()
