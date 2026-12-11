"""CPU-only checks of outcome-weighted BC; fixtures are not SC2 games."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rl_v4.paths import HERE, configure_runtime
configure_runtime()
from rl_v4.bc_filtered import (main, load_cell_weights, public_initial_cell, source_metadata,
                               select_training, load_demonstration, WeightedEpisode,
                               weighted_imitation_loss)
from rl_v4.data import shard_files, development_split, read_inputs, tensor_batch
from rl_v4.model import load_checkpoint
from rl_v3.baseline import G_ARM_SHA256
from rl_v3.model import model_from_config as legacy_model_from_config
from rl_v3.numpy_inference import NumpyPolicy as LegacyNumpyPolicy

METRICS = {}


def expert_fixture(folder, race, index, outcome=None):
    """Each even/odd pair shares an opening but has opposite outcome labels."""
    if race == 'protoss':
        from rl_v3.features import FeatureBuilder
        types, hp, shields = [73,74,74,4,73], [100,80,80,200,100], [50,80,80,150,50]
    else:
        from zerg_rl.features import FeatureBuilder
        types, hp, shields = [105,107,107,9,105], [35,90,90,30,35], [0]*5
    group = index//2
    if group%2:
        types[3], hp[3], shields[3] = types[1], hp[1], shields[1]
    builder, frames = FeatureBuilder(), []
    for t in range(3):
        own = {f'u{i}':[types[i],[8.+i*.7+(8. if i==4 and group>=2 else 0.)+t*.05, 8.+i*.3],
                         hp[i],shields[i],float(t)] for i in range(5)}
        row = dict(step=t+1, allies=own, visible_enemies={}, masks=[[0,1,1,1,1,1,0,0,0,0,0]]*5)
        base = np.asarray([1,2,3,4,5],np.int64)
        frame = builder.build(row,base)
        builder.commit(base)
        frame.update(base_action=base, actions=base.copy(), control_mask=np.zeros(5,bool),
                     effective_legal=frame['legal'].copy(), terminated=np.bool_(t==2),
                     truncated=np.bool_(False))
        frames.append(frame)
    arrays = {key:np.stack([r[key] for r in frames]) for key in frames[0]}
    meta = dict(purpose='training',race=race,panel='g8_bc_fixture',
                outcome=outcome or ('win' if index%2==0 else 'loss'),mode='expert',
                g_arm_sha256=G_ARM_SHA256,expert_sha256='f'*64,sc2_seed=2190001000+index,
                initial_state_sha256=sha256(('opening'+str(group)).encode()).hexdigest(),
                scenario_sha256=sha256(('scenario'+str(group)).encode()).hexdigest())
    path = folder/f'{race}_{index}.npz'
    np.savez_compressed(path,**arrays,metadata_json=np.asarray(json.dumps(meta)))
    return path


class FilteredBCTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory(prefix='g8_bc_',dir=HERE/'runs')
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def sources(self,race='protoss'):
        return shard_files([expert_fixture(self.folder,race,i) for i in range(8)],race)

    def test_public_cells_two_races_ignore_outcome_and_final_frames(self):
        for race in ('protoss','zerg'):
            sources = self.sources(race)
            expected = ('compact|has_','compact|no_','spread|has_','spread|no_')
            suffix = 'colossus' if race=='protoss' else 'baneling'
            for i,src in enumerate(sources):
                outcome,cell = source_metadata(src,race)
                self.assertEqual(cell,expected[i//2]+suffix)
                with np.load(src.path) as d:
                    frame={k:d[k][0] for k in ('allies','alive','global')}
                frame['outcome']='opposite';frame['terminal_hp']={'hidden':1e9}
                self.assertEqual(public_initial_cell(frame,race),cell)
                bad=dict(frame,global_=frame['global'])
                bad['global']=frame['global'].copy();bad['global'][0]=.1
                with self.assertRaises(ValueError):public_initial_cell(bad,race)

    def test_split_before_filter_unfiltered_validation_and_zero_loss_equivalence(self):
        for race in ('protoss','zerg'):
            sources=self.sources(race)
            train,val=development_split(sources,.25,17)
            filtered,rows=select_training(train,race,wins_only=True)
            zero,_=select_training(train,race,loss_weight=0.)
            self.assertEqual([x.source.path for x in filtered],[x.source.path for x in zero])
            self.assertEqual(len(train),6);self.assertEqual(len(filtered),3)
            self.assertEqual({source_metadata(x,race)[0] for x in val},{'win','loss'})
            self.assertTrue({x.opening for x in train}.isdisjoint(x.opening for x in val))
            args=['--race',race,'--shards',str(self.folder),'--wins-only','--validation-fraction','.25',
                  '--output',str(self.folder/(race+'_dry.pt')),'--dry-run']
            # Restrict per-race files when both fixtures inhabit this directory.
            args=['--race',race,'--wins-only','--validation-fraction','.25',
                  '--output',str(self.folder/(race+'_dry.pt')),'--dry-run']
            for item in sources:args.extend(['--shards',str(item.path)])
            with redirect_stdout(io.StringIO()):report=main(args)
            self.assertEqual(report['train_after_filter'],3)
            self.assertEqual(report['validation_outcomes'],{'win':1,'loss':1})
            self.assertFalse((self.folder/(race+'_dry.pt')).exists())

    def test_nonwin_weight_includes_draw_timeout_and_cell_multiplier(self):
        files=[expert_fixture(self.folder,'protoss',i,outcome=outcome)
               for i,outcome in enumerate(('win','loss','draw','timeout'))]
        sources=shard_files(files)
        cfg=dict(version=1,race='protoss',default=1.,cells={'compact|has_colossus':2.})
        selected,_=select_training(sources,'protoss',loss_weight=.25,cell_weights=cfg)
        self.assertEqual([x.weight for x in selected],[2.,.5,.25,.25])
        only,_=select_training(sources,'protoss',wins_only=True,cell_weights=cfg)
        self.assertEqual(len(only),1);self.assertEqual(only[0].weight,2.)

    def test_cell_json_schema_and_weighted_objective(self):
        path=self.folder/'weights.json'
        path.write_text(json.dumps(dict(version=1,race='protoss',default=1.,cells={'spread|has_colossus':2.})))
        self.assertEqual(load_cell_weights(path,'protoss')['cells']['spread|has_colossus'],2.)
        for bad in (dict(version=1,race='zerg',cells={}),
                    dict(version=1,race='protoss',cells={'final_win':2}),
                    dict(version=1,race='protoss',cells={'spread|has_colossus':-1})):
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):load_cell_weights(path,'protoss')
        logits=torch.tensor([[[[0.,0.]],[[0.,2.]]]],requires_grad=True)
        labels=torch.zeros((1,2,1),dtype=torch.long)
        active=torch.ones((1,2,1),dtype=torch.bool)
        weighted,plain,total=weighted_imitation_loss(logits,labels,active,torch.tensor([[1.,.25]]))
        nll=torch.logsumexp(logits,dim=-1).squeeze(-1)
        self.assertAlmostEqual(float(weighted),(float(nll[0,0])+.25*float(nll[0,1]))/1.25,places=6)
        self.assertAlmostEqual(total,1.25)
        weighted.backward();self.assertIsNotNone(logits.grad)
        # A one-game minibatch must retain its relative dataset weight.
        one=logits[:,:1].detach().clone().requires_grad_(True)
        low,_,_=weighted_imitation_loss(one,labels[:,:1],active[:,:1],torch.tensor([[.25]]),normalizer=.625)
        high,_,_=weighted_imitation_loss(one,labels[:,:1],active[:,:1],torch.tensor([[1.]]),normalizer=.625)
        self.assertAlmostEqual(float(high/low),4.,places=6)

    def test_illegal_teacher_mixed_executor_and_incomplete_episode_rejected(self):
        src=self.sources()[0]
        with np.load(src.path) as d:original={k:d[k] for k in d.files}
        mutations=[('base_action',lambda x:x.__setitem__((0,0),0)),
                   ('control_mask',lambda x:x.__setitem__((0,0),True)),
                   ('terminated',lambda x:x.__setitem__(-1,False))]
        for i,(key,mutate) in enumerate(mutations):
            values={k:v.copy() for k,v in original.items()};mutate(values[key])
            file=self.folder/f'bad{i}.npz';np.savez_compressed(file,**values)
            bad_source=shard_files([file])[0]
            item=WeightedEpisode(bad_source,'win','compact|has_colossus',1.)
            with self.assertRaises(ValueError):load_demonstration(item,'protoss')

    def test_formal_source_rejected_before_bc_split(self):
        formal=self.folder/'final_holdout';formal.mkdir()
        path=expert_fixture(formal,'protoss',0)
        with self.assertRaises(ValueError):
            main(['--shards',str(path),'--output',str(self.folder/'blocked.pt'),'--dry-run'])

    def test_cpu_microtrain_export_legacy_roundtrip_both_races(self):
        for race in ('protoss','zerg'):
            sources=self.sources(race)
            destination=self.folder/(race+'_trained.pt')
            args=['--race',race,'--loss-weight','.25','--epochs','1','--hidden-dim','16',
                  '--batch-size','2','--validation-fraction','.25','--device','cpu',
                  '--output',str(destination)]
            for source in sources:args+=['--shards',str(source.path)]
            with redirect_stdout(io.StringIO()):report=main(args)
            model,saved=load_checkpoint(destination)
            old=legacy_model_from_config(saved['config'])
            old.load_state_dict(saved['state_dict'])
            self.assertEqual(model.config.num_latents,0)
            self.assertEqual(saved['training']['snapshot'],'best_unfiltered_validation')
            candidate=WeightedEpisode(sources[0],'win',source_metadata(sources[0],race)[1],1.)
            episode=load_demonstration(candidate,race)
            batch=tensor_batch([episode])
            with torch.no_grad():
                a,b=model(batch),old(batch)
            for key in a:self.assertTrue(torch.equal(a[key],b[key]),key)
            np_policy=LegacyNumpyPolicy.load(destination.with_suffix('.npz'))
            public={k:v[None] for k,v in read_inputs(episode,race).items()}
            inferred=np_policy.forward(public)
            self.assertEqual(inferred['logits'].shape,(1,3,5,11))
            self.assertTrue(np.isfinite(report['history'][0]['validation']['nll']))
            METRICS[race+'_legacy_torch_max_error']=0.


if __name__=='__main__':unittest.main()
