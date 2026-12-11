"""Verify underlying replays, summarize developer-selected cohorts and paired outcomes."""
from collections import Counter
from pathlib import Path
import json
from first_full import OUT, ROOT, STUDY, PLANS, read, save, sha

def main():
    results={}; covered=set(); manifests={}; seen={}
    for group in ('scheduler','course'):
        folder=OUT/group;proto=read(folder/'protocol.json'); rows=read(folder/'scene_detail.json')
        assert len(rows)==128 and len(set((x['scene'],x['plan']) for x in rows))==128
        seeds={x['seed'] for x in rows};assert len(seeds)==64 and not seeds&covered
        covered.update(seeds);manifests[group]=proto['manifest_sha']
        snaps=read(folder/'summary.json')
        for r in PLANS:
            sub=[x for x in rows if x['plan']==r]
            assert len(sub)==64
            stats=snaps[str(r)]
            for snap,other in ((stats['counts']['one_vs_p0'],stats['counts']['repeated_vs_p0']),):
                assert stats['wins']['one']-stats['wins']['p0']==snap['net'] and stats['wins']['repeated']-stats['wins']['p0']==other['net']
            idx={(x['scene'],x['plan']):x for x in proto['cases']}
            for x in sub:
                c=idx[x['scene'],r]
                for ref in [x['one_shot'],c['p0'],c['repeated']]:
                    name=ref['receipt']
                    if name not in seen:
                        p=STUDY/name;rec=read(p); ep=rec['episode']
                        assert ep['complete'] and ep['sc2_seed']==x['seed'] and ep['steps']==ref['steps']
                        rp=Path(ep['replay']); rp=rp if rp.is_absolute() else ROOT/rp
                        assert sha(rp)==rec['archive']['replay_sha256']==ref['replay_sha'] and sha(p)==ref['receipt_sha']
                        seen[name]=ref['replay_sha']
            first_late=[x['scene'] for x in sub if x['first_joint_difference_one_vs_p0'] is not None and x['first_joint_difference_one_vs_p0']>x['anchor']]
            changed_follow_up=[x['scene'] for x in sub if len(x['repeat_steps'])>1 and x['first_joint_difference_repeated_vs_one'] is not None and x['first_joint_difference_repeated_vs_one']>x['repeat_steps'][1]]
            results[f'{group}_r{r}']=dict(**stats,first_action_later_than_anchor=first_late,
                  repeated_first_difference_later_than_second_trigger=changed_follow_up)
    evidence={'cohorts':manifests,'independent_development_scenes':len(covered),'verified_unique_replay_receipts':len(seen),'metrics':results}
    save(OUT/'summary.json',evidence)
    head=['# 开发整局中的首次暂缓与重复暂缓','',
        '整批纳入调度开发 64 局和课程开发 64 局，两批不重叠。所有比较固定 K1（方向训练种子 172）、角色和目标绑定、后续规则。每个区间同时比较 P0 立即启动、每局仅满足条件的首次延期一拍、之后可重复延期。没有触发的开局也计入 64 局。课程与调度数据都曾用于开发或选规则。','',
        '| 开发批次 | 距离条件 | P0 / 首次 / 重复获胜局数 | 首次对 P0 转胜 / 转为未胜 | 重复对 P0 转胜 / 转为未胜 | 重复对首次转胜 / 转为未胜 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    labels={'scheduler':'调度','course':'课程'}
    for k,v in results.items():
        c,r=k.split('_r'); w=v['wins'];counts=v['counts']
        def ratio(which):
            a=counts[which];return f"{len(a['gains'])} / {len(a['losses'])}"
        head.append(f"| {labels[c]} | {PLANS[int(r)]} | {w['p0']} / {w['one']} / {w['repeated']} | {ratio('one_vs_p0')} | {ratio('repeated_vs_p0')} | {ratio('repeated_vs_one')} |")
    head.extend(['','两批合计，窄区间的每局首次延期得到 69/128 胜，P0 得到 64/128 胜，配对为 6 局转胜、1 局转为未胜。重复延期为 68/128 胜。宽区间的首次延期和 P0 都是 64/128 胜，重复延期为 61/128 胜。','',
              '按调度、课程两批分别计算，相较 P0，窄区间首次延期净增 3、2 胜，重复延期净增 3、1 胜；宽区间首次延期为 +1、−1 胜，重复延期为 +1、−4 胜。若继续比较时机，窄区间每局至多暂缓一次可作为待确认候选。','',
              '宽区间 fit_distance 为 [1.15, 4.89]，窄区间 glm_distance 为 [3.3, 4.3]。转胜和转为未胜按各开局配对；未胜包含平局。','',
              '| 开发批次 | 距离条件 | 有首次延期 / 有重复延期的开局 | 仅首次相对 P0 原生动作实际不同的开局 | 首次当拍即不同 / 后续才不同 | 重复相对仅首次原生动作不同的开局 |',
              '| --- | --- | ---: | ---: | ---: | ---: |'])
    for k,v in results.items():
        c,r=k.split('_r')
        head.append(f"| {labels[c]} | {PLANS[int(r)]} | {v['triggered']} / {v['multi_trigger']} | {v['first_v_p0_changed']} | {v['first_v_p0_changed_at_anchor']} / {len(v['first_action_later_than_anchor'])} | {v['repeated_v_first_changed']} |")
    head.extend(['','每个首次分支与 P0 对齐到首次延期当拍；与重复策略对齐到第二次延期当拍。保存首个实际不同的五人动作步号。若动作始终相同，则核对终局类型和总步数。原生单次分支根据场景、条件首次触发步和固定模型复用；某条件在完整回放中恰好只延期一次时，直接复用其完整回放。合计新增 108 局原生对局，8 个进程并发。','',
                '[完整数字与逐项复核](summary.json) · [调度开局逐局明细](scheduler/scene_detail.json) · [课程开局逐局明细](course/scene_detail.json)'])
    (OUT/'REPORT_ZH.md').write_text('\n'.join(head)+'\n')

if __name__=='__main__':main()
