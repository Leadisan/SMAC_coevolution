"""GLM r002. The bound first shooter stays in contact until its replacement is ready."""
import math
from group_policy import GroupSkill,hittable,index,endpoint,reach

class GuardedRelay(GroupSkill):
    def act_row(self,row,original):
        prior=len(self.events)
        out=super().act_row(row,original)
        if len(self.events)==prior or self.arm!='guarded':
            return out
        event=self.events[-1]; b=self.binding; unit=row['allies'][b['front']]; support=row['allies'][b['cover']]
        primary=row['visible_enemies'][b['primary']]
        # Retain the exact focus/relay variant apart from this extra guard.
        from group_policy import threats,retreat,dist
        front=b['front']; cover=b['cover']; target=b['primary']; dangers=threats(row,front)
        if unit[4]<=8 or not dangers or not hittable(row,cover,target):
            return out
        direction=retreat(row,front,min(dangers,key=lambda e:dist(unit,row['visible_enemies'][e])))
        if direction is None:return out
        bound=min(reach(unit,primary),{4:7.,73:2.,74:6.}[unit[0]])
        gap=math.dist(endpoint(unit,direction),primary[1])
        event['guard_test']={'cover_cooldown':support[4],'projected_gap':round(gap,4),'legal_range':bound}
        if support[4]<=8 and gap<=bound:
            out[index(front)]=direction
            event.update(role='cover_move',mover=front,orders=out.copy())
        else:
            # No effective handoff: both units keep their underlying roles.
            out=original.copy();event.update(role='guard_rejected',mover=None,orders=out.copy())
        return out
