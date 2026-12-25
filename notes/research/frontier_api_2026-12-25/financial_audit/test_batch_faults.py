"""Offline lifecycle exercise with 40 constructed prior receipts on approved practice rows, no network or Keychain access."""
import sqlite3,os,json,tempfile,unittest,hashlib,datetime as dt
from pathlib import Path
from unittest.mock import patch
import batch_api as b
from official import Failure

class TestBatch(unittest.TestCase):
    def setUp(self):
        root=Path(b.api.__file__).resolve().parents[1]
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/'fixture.sqlite3'
        db=self.db=b.run.open_db(self.path)
        self.stamp='20010101000000Z'
        self.rows=b.approved(root)
        b.setup(db)
        import test_finance as t
        t.grant(db)
        self.evidence=json.loads(db.execute('SELECT evidence FROM openai_funding').fetchone()[0])
        with db:
            db.execute('INSERT INTO versions VALUES(?,1,?,NULL)',(b.MODEL,b.MODEL))
            for key,rid,body in self.rows[:40]:
                db.execute('INSERT INTO requests VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                           (key,'openai',b.MODEL,b.EFFORT,'pilot',b.PIN,rid,b.utc(),b.run.reservation(body),
                            100000,b.run.canonical(dict(status='completed'))))
        self.base=b.run.balances(db,'openai','pilot')
        self.events=[]
        self.calls=[]
    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()
    def reserve(self):b.reserve(self.db,self.rows,self.stamp)
    def fake(self,secret,method,route,body=None,mime=None):
        self.assertEqual(secret,'fixture')
        self.calls.append((method,route))
        if route=='/v1/files':
            self.assertIn(b'name="purpose"\r\n\r\nbatch\r\n',body)
            raw=body.split(b'Content-Type: application/jsonl\r\n\r\n')[1].split(b'\r\n--')[0]
            self.sha=hashlib.sha256(raw).hexdigest()
            self.events=[]
            for line in raw.splitlines():
                item=json.loads(line)
                self.assertEqual(set(item),{'method','url','body','custom_id'})
                self.assertEqual(item['url'],'/v1/responses')
                rawout=dict(model=b.MODEL,service_tier='default',system_fingerprint=None,created=1700000000,
                    status='completed',id=item['custom_id'],output=[dict(type='message',content=[dict(type='output_text',text='No')])],
                    usage={'input_tokens':350,'output_tokens':9,'total_tokens':359,
                           'input_tokens_details':{'cached_tokens':100},'output_tokens_details':{'reasoning_tokens':8}})
                self.events.append(dict(custom_id=item['custom_id'],response=dict(status_code=200,body=rawout)))
            return 200,dict(id='file-abc123',purpose='batch',bytes=len(raw))
        if route=='/v1/batches':
            q=json.loads(body);self.assertEqual(q['metadata']['payload_sha256'],self.sha)
            self.job=dict(q,id='batch_abc123',status='validating')
            return 200,self.job
        if route=='/v1/batches?limit=100':
            return 200,dict(data=[self.job])
        if route=='/v1/batches/batch_abc123':
            return 200,dict(self.job,status='completed',output_file_id='file-output')
        if route=='/v1/files/file-output/content':
            return 200,list(reversed(self.events))
        raise AssertionError('invalid route')
    def process(self,wave):
        with patch.object(b.official,'modification_time',return_value=self.stamp),patch.object(b,'fetch',side_effect=self.fake):
            return b.process(self.db,self.rows,wave,'fixture',self.stamp)
    def test_realistic(self):
        self.reserve()
        self.reserve()
        self.assertEqual(b.run.balances(self.db,'openai','pilot')[0]-self.base[0],322980000)
        self.assertEqual(self.process(0),'validating')
        self.assertEqual(len(self.events),1)
        self.db.close();self.db=sqlite3.connect(self.path)
        self.assertEqual(self.process(0),'reconciled')
        self.assertEqual(self.process(1),'validating')
        self.assertEqual(len(self.events),7)
        self.assertEqual(self.process(1),'reconciled')
        self.assertEqual(self.process(1),'reconciled')
        self.assertEqual(self.calls.count(('POST','/v1/batches')),2)
        self.assertEqual(sum(x['batch_estimate_nd'] for x in b.summary(self.db)),2400000)
    def test_funding_and_hold(self):
        with self.db:self.db.execute("INSERT INTO holds VALUES('openai','test_hold')")
        self.assertRaises(Failure,self.reserve)
        with self.db:
            self.db.execute("DELETE FROM holds WHERE provider='openai'")
            self.db.execute("UPDATE openai_funding SET evidence=?",(json.dumps(dict(self.evidence,available_promo_cents=1)),))
        self.assertRaises(Failure,self.reserve)
        with self.db:
            self.db.execute("UPDATE openai_funding SET evidence=?",(json.dumps(dict(self.evidence,
                 expires_utc=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=1)).strftime('%Y-%m-%dT%H:%M:%SZ'))),))
        self.assertRaises(Failure,self.reserve)
        self.assertEqual(self.base,b.run.balances(self.db,'openai','pilot'))
    def test_unknown(self):
        self.reserve();self.process(0);self.events=[]
        self.assertEqual(self.process(0),'terminal_review')
        self.assertEqual(b.run.balances(self.db,'openai','pilot')[0]-self.base[0],322980000)
        self.assertEqual(b.summary(self.db)[1]['state'],'reserved')
    def test_duplicate_and_drift(self):
        self.reserve();self.process(0);self.events*=2
        self.assertRaises(Failure,self.process,0)
        self.events=self.events[:1];self.events[0]['response']['body']['model']='deepseek-flash'
        self.assertRaises(Failure,self.process,0)
        self.assertEqual(b.run.balances(self.db,'openai','pilot')[0]-self.base[0],322980000)
    def test_unconfirmed_post(self):
        self.reserve();self.process(0)
        with self.db:self.db.execute("UPDATE sol_batches SET state='posting',batch_id=NULL WHERE wave=0")
        self.assertEqual(self.process(0),'validating')
        self.assertEqual(self.process(0),'reconciled')
        self.assertEqual(self.calls.count(('POST','/v1/batches')),1)
    def test_route_and_redaction(self):
        self.assertRaises(Failure,b.fetch,'fixture','POST','/v1/responses')
        self.assertRaises(Failure,b.fetch,'fixture','GET','https://other')
        self.assertEqual(b.safe_code({'code':'unreviewed text','message':'sensitive'}),'other')

    def test_canary_gate(self):
        self.reserve()
        with self.assertRaises(Failure):self.process(1)
        self.assertEqual(self.calls,[])
    def test_cancel_and_expire(self):
        self.reserve();self.process(0);self.process(0);self.process(1)
        held=b.run.balances(self.db,'openai','pilot')[0]
        job=dict(self.job,status='cancelled')
        b.reconcile(self.db,self.rows,1,job,self.events[:2])
        records=b.summary(self.db)
        self.assertEqual(records[1]['state'],'terminal_review')
        self.assertEqual(records[1]['statuses'],{'completed':2,'uncertain_charge':5})
        self.assertEqual(self.process(1),'terminal_review')
        self.assertEqual(self.calls.count(('POST','/v1/batches')),2)
        self.assertLess(b.run.balances(self.db,'openai','pilot')[0],held)
        unresolved=self.db.execute('SELECT count(*) FROM requests WHERE charge=reservation AND key IN (SELECT key FROM sol_members WHERE wave=1)').fetchone()
        self.assertEqual(unresolved,(5,))
    def test_expired_without_output(self):
        self.reserve();self.process(0)
        b.reconcile(self.db,self.rows,0,dict(self.job,status='expired'),[])
        self.assertEqual(self.process(0),'terminal_review')
        self.assertEqual(b.run.balances(self.db,'openai','pilot')[0],self.base[0]+322980000)
    def test_sync_competitor(self):
        self.reserve()
        for i in range(40,48):
            key,rid,body=self.rows[i]
            self.assertFalse(b.run.reserve(self.db,key,b.MODEL,b.EFFORT,'pilot',b.PIN,rid,b.run.reservation(body)))
        self.assertEqual(b.run.balances(self.db,'openai','pilot')[0],self.base[0]+322980000)
    def test_multiple_job_claims(self):
        from concurrent.futures import ThreadPoolExecutor
        def claim(n):
            db=sqlite3.connect(self.path,timeout=30)
            try:b.reserve(db,self.rows,self.stamp)
            finally:db.close()
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(claim,range(16)))
        self.assertEqual(self.db.execute('SELECT count(*) FROM sol_members').fetchone(),(8,))
        self.assertEqual(b.run.balances(self.db,'openai','pilot')[0],self.base[0]+322980000)

if __name__=='__main__':unittest.main()
