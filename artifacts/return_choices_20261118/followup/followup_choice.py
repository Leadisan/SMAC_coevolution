"""Only first eligible opportunity of each invocation can receive one frozen exception."""
def applies(predicate,anchor):
    legal=anchor['legal_attacks']
    bound=6+anchor['target']
    assert bound in legal
    if predicate=='rule_alternate_attack':
        return anchor['rule_action'] in legal and anchor['rule_action']!=bound
    if predicate=='only_bound':
        return legal==[bound]
    raise ValueError(predicate)

def choose(action,predicate,anchor):
    assert (action,predicate) in {('switch','rule_alternate_attack'),('wait','only_bound')}
    if not applies(predicate,anchor):
        return 'immediate'
    if action=='switch':
        assert anchor['rule_action']==anchor['alternate_action'] and anchor['rule_action']>=6
    return action
