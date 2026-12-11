from analyze import *
def final_summary():
    from final_metrics import compose
    rounds=compose();assert len(rounds)==7
    main=read(HERE/'testD_Holm.json');ref=read(HERE/'testD_R2_reference_Holm.json')
    previous=read(HERE/'audit_testB_forecast_vs_tree1.json')['strata']['all']
    reference=read(HERE/'audit_testD_screen_snipe_vs_forecast.json')['strata']['all']
    sides={}
    for arm in ('split_new','crossplan_wing'):
        p=read(HERE/f'audit_testD_{arm}_vs_forecast.json');sides[arm]=dict(raw=p['strata']['all']['after'],rate=p['strata']['all']['after']/300,vs_R2_adjusted_p=ref[arm],vs_R2_paired_delta=p['strata']['all']['delta'])
    content=dict(audited_rounds=rounds,testD_vs_R3_adjusted=main,testD_vs_R2_adjusted=ref,testD_R2_wins=reference['before'],testD_R3_wins=reference['after'],R4=sides,claimed_threshold_met=any(r['target'] for r in rounds),development_artifacts=read(HERE/'dev_artifact_audit.json'),default_while_R4_unconfirmed='forecast',three_different_optimization_seeds=False)
    (HERE/'final_audit.json').write_text(json.dumps(content,indent=2))
    return content
if __name__=='__main__':print(final_summary()['R4'])
