import tempfile,unittest
from pathlib import Path
from .bridge import initialize,request,read,BridgeError,error_details,authorize_one_retry
from .contracts import INITIAL,validate_initial,validate_option

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.d=Path(self.tmp.name)/'api';initialize(self.d);self.calls=0
    def transport(self,body,key):
        self.calls+=1
        return 200,{'usage':{'prompt_tokens':100,'completion_tokens':50,'total_tokens':150},'choices':[{'finish_reason':'stop','message':{'content':'{"option":"rule"}'}}]}
    def messages(self,n):return [{'role':'user','content':f'JSON {n}'}]
    def test_cache_and_quota(self):
        for n in range(3):request(self.d,'feedback',self.messages(n),validate_option,self.transport)
        request(self.d,'feedback',self.messages(0),validate_option,self.transport)
        self.assertEqual(self.calls,3)
        with self.assertRaises(BridgeError):request(self.d,'feedback',self.messages(4),validate_option,self.transport)
        self.assertEqual(self.calls,3)
    def test_failure_reserved_and_not_retried(self):
        def fail(body,key):self.calls+=1;raise TimeoutError('secret error must not be logged')
        with self.assertRaises(BridgeError):request(self.d,'initial',self.messages(0),validate_option,fail)
        with self.assertRaises(BridgeError):request(self.d,'initial',self.messages(0),validate_option,fail)
        self.assertEqual(self.calls,1);ledger=read(self.d/'ledger.json')
        self.assertEqual(ledger['requests'][0]['reserved_tokens'],3024)
        self.assertNotIn('secret',str(ledger))
    def test_http_rejection_halts(self):
        with self.assertRaises(BridgeError):request(self.d,'initial',self.messages(0),validate_option,lambda b,k:(401,None))
        with self.assertRaises(BridgeError):request(self.d,'feedback',self.messages(1),validate_option,self.transport)
        self.assertEqual(self.calls,0)
    def test_error_details_redact_and_retain(self):
        key='examplelongkeypart.examplelongsecret'
        details=error_details({'error':{'code':'1113','message':'balance low '+key+' Bearer hidden-token'}},key,'60')
        self.assertEqual(details['error_code'],'1113')
        self.assertEqual(details['retry_after'],'60')
        self.assertNotIn('examplelong',details['error_message'])
        self.assertNotIn('hidden-token',details['error_message'])
    def test_explicit_retry_consumes_original_budget(self):
        fail=lambda b,k:(429,{'error_code':'1302','error_message':'limited','retry_after':'60'})
        with self.assertRaises(BridgeError):request(self.d,'initial',self.messages(0),validate_option,fail)
        authorize_one_retry(self.d,'Explicit user request to diagnose one retry')
        with self.assertRaises(BridgeError):request(self.d,'repair',self.messages(0),validate_option,fail)
        ledger=read(self.d/'ledger.json')
        self.assertEqual(len(ledger['requests']),2)
        self.assertEqual(sum(r['reserved_tokens'] for r in ledger['requests']),6048)
        self.assertTrue(ledger['halted'])
        self.assertEqual(ledger['retry_authorization']['remaining_uses'],0)
        self.assertEqual(ledger['requests'][1]['provider_error_message'],'limited')
        with self.assertRaises(BridgeError):request(self.d,'repair',self.messages(1),validate_option,self.transport)
        self.assertEqual(self.calls,0)
    def test_overlong_input_no_call(self):
        with self.assertRaises(BridgeError):request(self.d,'initial',[{'role':'user','content':'x'*2000}],validate_option,self.transport)
        self.assertEqual(self.calls,0)
    def test_initial_fits_budget_and_validates(self):
        from .bridge import canonical
        self.assertLessEqual(len(canonical(INITIAL).encode())+512,2000)
        validate_initial({'weights':[[.05,.01,.025],[.01,.05,.025],[.025,.025,.05]],'option':'rule'})
        with self.assertRaises(ValueError):validate_initial({'weights':[[0,0,0]]*3,'option':'rule'})
    def test_incomplete_output_keeps_usage(self):
        def truncated(b,k):
            status,p=self.transport(b,k);p['choices'][0]['finish_reason']='length';return status,p
        with self.assertRaises(BridgeError):request(self.d,'initial',self.messages(0),validate_option,truncated)
        self.assertEqual(read(self.d/'ledger.json')['requests'][0]['usage']['total_tokens'],150)

if __name__=='__main__':unittest.main()
