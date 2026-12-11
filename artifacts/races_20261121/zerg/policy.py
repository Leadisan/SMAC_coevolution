class Original:
    needs_base=True
    def act(self,state,orders):return orders,'original'
def make_policy(arm):
    if arm=='base':return Original()
    if arm in ('forecast','forecast2','forecast3','volley','duelplan'):
        from forecast import Policy
        return Policy(arm)
    if arm in ('single4','single8','single_stop','pair_end','triple_end','end_all'):
        from endgame import Policy
        return Policy(arm)
    if arm.startswith('isolate_'):
        from isolate import Policy
        return Policy(arm)
    if arm in ('split_new','split_old'):
        from split_upper import Policy
        return Policy(arm)
    if arm.startswith('guardfire_'):
        from rescue_fire import Policy
        return Policy(arm)
    if arm=='group_transfer':
        from group_transfer import Policy
        return Policy(arm)
    if arm.startswith('rescue_'):
        from rescue import Policy
        return Policy(arm)
    if arm in ('multi2','multi3'):
        from joint_moves import Policy
        return Policy(arm)
    if arm.startswith(('opening_','crossplan_')):
        from opening_cross import Policy
        return Policy(arm)
    if arm.startswith('localnet_'):
        from local_net import Policy
        return Policy(arm)
    if arm.startswith('focus_'):
        from focus import Policy
        return Policy(arm)
    if arm.startswith('auto_'):
        from autonomy import Policy
        return Policy(arm)
    if arm.startswith('layer_'):
        from layered import Policy
        return Policy(arm)
    if arm.startswith('fog_'):
        from arrival import Policy
        return Policy(arm)
    if arm.startswith('edge_'):
        from edgefire import Policy
        return Policy(arm)
    if arm.startswith('screen_'):
        from intercept import Policy
        return Policy(arm)
    if arm in ('time4','time6'):
        from timing import Policy
        return Policy(arm)
    if arm.startswith('lure_'):
        from lure_policy import Policy
        return Policy(arm)
    if arm.startswith('branch_'):
        from branch import Policy
        return Policy(arm)
    if arm.startswith('line'):
        from staging import Policy
        return Policy(arm)
    if arm.startswith('stall_'):
        from stall import Policy
        return Policy(arm)
    if arm.startswith('aggro_'):
        from aggro import Policy
        return Policy(arm)
    if arm.startswith('value_'):
        from value import Policy
        return Policy(arm)
    if arm.startswith('tree'):
        from dispatch import Router
        return Router(arm)
    import runner_skill
    if arm in runner_skill.MODES:return runner_skill.Policy(arm)
    import quorum
    if arm in quorum.CONFIG:return quorum.Policy(arm)
    import corner
    if arm in corner.CONFIG:return corner.Policy(arm)
    import flank
    if arm in flank.CFG:return flank.Policy(arm)
    import grouping
    if arm in grouping.CFG:return grouping.Policy(arm)
    import coord
    if arm in coord.CONFIG:return coord.Policy(arm)
    from candidate import Policy
    return Policy(arm)
