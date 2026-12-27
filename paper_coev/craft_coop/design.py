from common import *
assert not (OUT/'design.json').exists()
hashes={p.name:sha(p) for p in list(M.glob('*.py'))+[M/'env.sh']}
for path in ('train.npy','dev.npy','test.npy','splits.txt'):
    hashes['../runs/craft_coop_p1/'+path]=sha(OUT/path)
for s in SEEDS:
    assert not (seedpath(s)/'r1.json').exists()
    for label in ['base','uniform']:
        for ext in ('.json','.npz','_dev.npz'):
            p=seedpath(s)/(label+ext)
            hashes['../runs/craft_coop_p1/'+p.parent.name+'/'+p.name]=sha(p)
save_json(OUT/'design.json',dict(title='Craftax-Coop controlled sword microtask P1',
    recorded_after='Independent engineering pilots and 16 base/uniform dev runs. Before any main GPT call, joint training or test.',
    task='Native ticks from controlled plots with 3 roles and a starter wood pickaxe, full native trade and craft, event success=stone sword level 2 within 10 ticks',
    seeds=SEEDS,updates=STEPS,batch=1024,ticks=10,plans=PLANS,roles=ROLES,rewards=REWARDS,
    main='feedback minus precommit on 4096 held-out layouts paired by team and simulation seed. Two-way resampling by team and layout. No test selection.',
    conditions='Both get the same base policies, base dev and shared GPT-selected 4 joint updates starting after 2 base updates. Precommit fixes a single role, reward and request strategy for final 4 PPO batches before joint training. Feedback makes its choice after observing new measurements. Frozen partners, identical seeds, both evaluated on all six schedules and deployed on best dev success (tie by plan order). All-role uniform PPO has equal environment ticks but more active actor gradients.',
    diagnostics=['Before specialization, apply both proposed schedules to joint weights and contrast to the first GPT proposal.','Measure change in the value of the schedule before vs after joint update.','Swap only the new focused role with its immediate parent, keeping selected schedule and partners fixed.','Isolate role selection by using the precommitted plan and reward with feedback-selected role.','Measure alternative roles at the same reward and plan after locking all choices. No diagnostics fed back.'],
    split='All three displacement tuples disjoint between engineering pilots and formal panels and between train/dev/test. Same six-schedule dev bank for both methods. Native test simulation keys 92000000..92000003 split by episode and tick. Non-OOD.',
    limitations='The first joint step changes three policies together. This minimal two-round experiment has one adaptive training choice. The timing rules, spatial targets, trade and crafting are predefined; PPO learns navigation and producer interactions. Costs of model input differ.',
    vendor_commit='e1d94376eb1354342d3066849b7e045838419a50',hashes=hashes))
