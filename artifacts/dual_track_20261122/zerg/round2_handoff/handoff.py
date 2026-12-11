"""One-decision handoff across two Zerg game skills. The frozen decision trees still advance."""
from dual_policy import DualPolicy
from candidate import index,attack
class Handoff:
    needs_base=False
    def __init__(self,enabled):
        self.combo=DualPolicy('refined_both')
        self.enabled=enabled
        self.previous_entry=None
        self.effective=False
    def act(self,s,unused):
        orders,log=self.combo.act(s,None)
        entry=log['entry']
        if entry:
            self.previous_entry=entry
            self.effective |= bool(entry['changed'])
            return orders,log
        if self.previous_entry is None:
            return orders,log
        old=self.previous_entry;actual=self.effective
        self.previous_entry=None; self.effective=False
        old_target=old['enemy'];partner=old['partner']; tree=log['tree']
        hold=[];bind={};live=s['allies'];targets=s['visible_enemies']
        called=tree is not None
        support=False
        if live[partner]['alive'] and old_target in targets:
            support=bool(s['relations'][partner][old_target]['in_weapon_range'] is True)
        for member in (old['actor'],partner):
            ready=live[member]['alive'] and live[member]['weapon_cooldown_loops']<=8
            legal=bool(live[member]['alive'] and old_target in targets and s['relations'][member][old_target]['smac_attack_available'])
            i=index(member);bound=log['base'][i]==attack(old_target)
            moved=orders[i]!=log['base'][i]
            bind[member]=dict(ready=ready,legal=legal,base_bound=bound,tree_changes=bool(called and moved),weapon_cooldown=live[member]['weapon_cooldown_loops'])
            if actual and called and support and ready and legal and bound and moved:
                hold.append(member)
        # Any collision changes at most one actor in one beat. All four other commands and the clock stay intact.
        changed=hold[:1]
        if self.enabled and changed:
            i=index(changed[0]);orders=orders.copy();orders[i]=log['base'][i]
        log['handoff']=dict(effective_entry=actual,source_actor=old['actor'],source_partner=partner,source_enemy=old_target,
                           tree_called=called,tree_enemy=tree['enemy'] if called else None,partner_in_range=support,public_requirements=bind,eligible=changed,
                           applied=changed if self.enabled else [])
        return orders,log
