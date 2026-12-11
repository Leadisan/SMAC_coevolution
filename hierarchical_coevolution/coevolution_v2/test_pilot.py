import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from .learner import Actor,Critic,save,update,read,write
from .recurrent import Policy
from .upper import validate

class Tests(unittest.TestCase):
    def test_recurrent_export_and_real_sequence_update(self):
        torch.manual_seed(2);torch.set_num_threads(1)
        a,c=Actor(),Critic();opt=torch.optim.Adam(list(a.parameters())+list(c.parameters()),lr=3e-4,eps=1e-5)
        rng=np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save(root/'init',a,c,opt,7,0,{'status':'initialized'});p=Policy(root/'init/policy.json',2)
            rows=[];states=[rng.normal(size=151).astype('float32') for _ in range(5)]
            h=torch.zeros(5,64)
            for i in range(4):
                obs=rng.normal(size=(5,124)).astype('float32');mask=np.ones((5,11),int);mask[:,0]=0
                actions,lp,v=p.act(obs,states[i],mask,rng)
                x,s=p.augment(obs,states[i]);_,ns=p.augment(obs,states[i+1])
                with torch.no_grad():
                    logits,h=a(torch.tensor(x),h);dist=torch.distributions.Categorical(logits=logits.masked_fill(~torch.tensor(mask).bool(),-1e9))
                    np.testing.assert_allclose(lp,dist.log_prob(torch.tensor(actions)).numpy(),atol=1e-6)
                    np.testing.assert_allclose(p.hidden,h.numpy(),atol=1e-6)
                    self.assertAlmostEqual(v,c(torch.tensor(s)).item(),places=5)
                rows.append({'obs':x.tolist(),'critic_obs':s.tolist(),'next_critic_obs':ns.tolist(),'avail_actions':mask.tolist(),'actions':actions,'actor_active':[True]*5,'old_log_probs':lp,'old_value':v,'hidden_before':p.hidden_before.tolist(),'reward':float(i),'bootstrap_mask':int(i<3),'trace_mask':int(i<3),'option_id':'one','env_step':i+1})
            write(root/'rollout.json',{'transitions':rows,'checkpoint_sha256':p.checkpoint_sha256,'policy_version':0,'env_steps':4})
            update(root/'init/checkpoint.pt',root/'rollout.json',root/'trained',7)
            self.assertGreater(read(root/'trained/update.json')['actor_delta_l2'],0)
            self.assertEqual(read(root/'trained/update.json')['sequence_count'],1)
            p.reset();self.assertEqual(float(p.hidden.sum()),0.)
    def test_reject_malformed_upper(self):
        with self.assertRaises(AssertionError):validate({'deploy':{'stages':[]},'improve':[]})

if __name__=='__main__':unittest.main()
