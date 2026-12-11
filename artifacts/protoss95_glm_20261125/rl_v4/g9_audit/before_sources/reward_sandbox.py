"""Round-2 numeric reward DSL: parse Python syntax, never import/exec hook code.

Signature: def reward(ctx): return finite_number. ctx contains only the keys in
PUBLIC_KEYS. No imports, attribute access, loops, comprehensions, globals, file
I/O, recursion or dynamic field names are permitted. A bounded AST interpreter
provides resource limits in addition to a syntax whitelist. The cap limits the
sum of absolute auxiliary rewards per episode (not merely the signed sum).
"""
import ast
import hashlib
import math
from pathlib import Path
import sys
import numpy as np
from .paths import HERE, ROOT
from .public_geometry import public_relative_features

PUBLIC_KEYS = frozenset(('step', 'latent_z', 'relative_features', 'actions', 'alive',
                         'enemy_visible', 'next_relative_features', 'next_alive'))
SAFE_CALLS = frozenset(('abs', 'min', 'max', 'sum', 'len', 'float', 'clip'))
MAX_NODES, MAX_OPERATIONS, MAX_NUMBER = 512, 2048, 1e12


def public_reward_steps(ep):
    """Explicit projection; raw trajectory dictionaries never reach a hook.

    Last next_* values equal the current values: terminal hidden observations
    and terminal victory flags are never inferred or exposed by this interface.
    Only actual executed primitive commands (not G/current policy labels) enter.
    """
    features = public_relative_features(ep)
    actions = np.asarray(ep['actions'], np.int64)
    alive, visible = np.asarray(ep['alive'], bool), np.asarray(ep['enemy_mask'], bool)
    valid = np.asarray(ep['valid'], bool)
    latent = np.asarray(ep.get('latent_z', np.full(valid.shape, -1, np.int64)))
    if latent.shape != valid.shape or latent.dtype.kind not in 'iu' or np.any(latent < -1):
        raise ValueError('reward latent_z must be an integer per step, with -1 for K=0')
    if features.ndim != 2 or actions.shape != alive.shape or alive.shape != (len(valid),5):
        raise ValueError('reward projection requires a whole episode')
    if not valid.all():
        raise ValueError('reward projection requires an unpadded episode')
    result = []
    for t in range(len(valid)):
        nxt = min(t+1, len(valid)-1)
        result.append(dict(step=t, latent_z=int(latent[t]), relative_features=features[t].tolist(),
                           actions=actions[t].tolist(), alive=alive[t].astype(int).tolist(),
                           enemy_visible=visible[t].astype(int).tolist(),
                           next_relative_features=features[nxt].tolist(),
                           next_alive=alive[nxt].astype(int).tolist()))
    return result


def _find_source(module):
    """Resolve a module file without find_spec/import (which can run __init__)."""
    if module.endswith('.py') or '/' in module:
        candidates = [Path(module)]
    elif all(part.isidentifier() and not part.startswith('_') for part in module.split('.')):
        candidates = [Path(base).joinpath(*module.split('.')).with_suffix('.py')
                      for base in (str(HERE), *sys.path) if base]
    else:
        raise ValueError('invalid reward module')
    for path in candidates:
        path = path.expanduser().resolve()
        if path.is_file():
            if not path.is_relative_to(ROOT):
                raise ValueError('reward source must be under RSI-STAR')
            return path
    raise FileNotFoundError(module)


class _Validator(ast.NodeVisitor):
    def __init__(self, argument, locals_):
        self.argument, self.locals = argument, locals_

    def generic_visit(self, node):
        allowed = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
                   ast.Assign, ast.If, ast.IfExp, ast.Expr, ast.Name, ast.Load,
                   ast.Store, ast.Constant, ast.Subscript, ast.List, ast.Tuple,
                   ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Call,
                   ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd,
                   ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
                   ast.Gt, ast.GtE)
        if not isinstance(node, allowed):
            raise ValueError('forbidden reward syntax: '+type(node).__name__)
        super().generic_visit(node)

    def visit_Name(self, node):
        if node.id.startswith('_') or node.id not in self.locals | SAFE_CALLS | {self.argument}:
            raise ValueError('forbidden reward name: '+node.id)

    def visit_Subscript(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == self.argument:
            if not isinstance(node.slice, ast.Constant) or node.slice.value not in PUBLIC_KEYS:
                raise ValueError('reward can read only literal whitelisted public fields')
        self.generic_visit(node)

    def visit_Call(self, node):
        if (not isinstance(node.func, ast.Name) or node.func.id not in SAFE_CALLS
                or node.keywords or len(node.args)>4):
            raise ValueError('forbidden reward call')
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            if node.value not in PUBLIC_KEYS:
                raise ValueError('forbidden reward string')
        elif type(node.value) not in (int, float, bool) or not math.isfinite(node.value) or abs(node.value)>MAX_NUMBER:
            raise ValueError('invalid reward literal')


class _Interpreter:
    def __init__(self, env):
        self.env, self.operations = env, 0

    @staticmethod
    def number(value):
        if type(value) not in (int,float,bool) or not math.isfinite(value) or abs(value)>MAX_NUMBER:
            raise ValueError('reward arithmetic requires bounded finite numbers')
        return value

    def expr(self, node):
        self.operations += 1
        if self.operations > MAX_OPERATIONS:
            raise ValueError('reward operation budget exceeded')
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise ValueError('unassigned reward local')
            return self.env[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.expr(x) for x in node.elts]
        if isinstance(node, ast.Subscript):
            value, index = self.expr(node.value), self.expr(node.slice)
            if isinstance(value, dict):
                if index not in PUBLIC_KEYS:
                    raise ValueError('private reward field')
            elif type(value) not in (list,tuple) or type(index) is not int:
                raise ValueError('invalid numeric reward subscript')
            try:
                return value[index]
            except (IndexError, KeyError, TypeError) as error:
                raise ValueError('invalid reward index') from error
        if isinstance(node, ast.UnaryOp):
            value = self.number(self.expr(node.operand))
            if isinstance(node.op, ast.USub):return -value
            if isinstance(node.op, ast.UAdd):return value
            return not value
        if isinstance(node, ast.BinOp):
            a,b = self.number(self.expr(node.left)), self.number(self.expr(node.right))
            if isinstance(node.op, ast.Add):out = a+b
            elif isinstance(node.op, ast.Sub):out = a-b
            elif isinstance(node.op, ast.Mult):out = a*b
            else:
                if b == 0:raise ValueError('reward division by zero')
                out = a/b
            return self.number(out)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(bool(self.number(self.expr(x))) for x in node.values)
            return any(bool(self.number(self.expr(x))) for x in node.values)
        if isinstance(node, ast.Compare):
            left = self.number(self.expr(node.left))
            for op, item in zip(node.ops,node.comparators):
                right = self.number(self.expr(item))
                if isinstance(op,ast.Eq):ok = left==right
                elif isinstance(op,ast.NotEq):ok = left!=right
                elif isinstance(op,ast.Lt):ok = left<right
                elif isinstance(op,ast.LtE):ok = left<=right
                elif isinstance(op,ast.Gt):ok = left>right
                else:ok = left>=right
                if not ok:return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self.expr(node.body if self.number(self.expr(node.test)) else node.orelse)
        if isinstance(node, ast.Call):
            values = [self.expr(x) for x in node.args]
            name = node.func.id
            if name == 'len':
                if len(values)!=1 or type(values[0]) not in (list,tuple):raise ValueError('invalid len')
                return len(values[0])
            if name in ('sum','min','max'):
                seq = values[0] if len(values)==1 and type(values[0]) in (list,tuple) else values
                if not seq or len(seq)>512:raise ValueError('invalid reward reduction')
                seq = [self.number(x) for x in seq]
                if name=='sum':return self.number(sum(seq))
                return min(seq) if name=='min' else max(seq)
            values = [self.number(x) for x in values]
            if name=='abs' and len(values)==1:return abs(values[0])
            if name=='float' and len(values)==1:return float(values[0])
            if name=='clip' and len(values)==3 and values[1]<=values[2]:
                return min(max(values[0],values[1]),values[2])
            raise ValueError('invalid reward function arguments')
        raise ValueError('unsupported reward expression')

    def block(self, body):
        for node in body:
            if isinstance(node, ast.Return):return True,self.number(self.expr(node.value))
            if isinstance(node, ast.Assign):
                self.env[node.targets[0].id] = self.expr(node.value)
            elif isinstance(node, ast.If):
                finished,value = self.block(node.body if self.number(self.expr(node.test)) else node.orelse)
                if finished:return True,value
            else:raise ValueError('unsupported reward statement')
        return False,None


class RewardSandbox:
    def __init__(self, source, function='reward', cap=.25):
        if not np.isfinite(cap) or cap < 0:
            raise ValueError('reward cap must be nonnegative finite')
        if len(source.encode())>32768:
            raise ValueError('reward source too large')
        try:tree = ast.parse(source)
        except (SyntaxError,RecursionError) as error:raise ValueError('invalid reward source') from error
        if len(list(ast.walk(tree)))>MAX_NODES:
            raise ValueError('reward AST too large')
        if (len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef)
                or tree.body[0].name!=function):
            raise ValueError('reward source must contain exactly the requested function')
        fn = tree.body[0]
        if (fn.decorator_list or fn.returns is not None or fn.type_comment or fn.args.defaults
                or fn.args.kw_defaults or fn.args.kwonlyargs or fn.args.posonlyargs
                or fn.args.vararg or fn.args.kwarg or len(fn.args.args)!=1
                or fn.args.args[0].annotation is not None):
            raise ValueError('expected def reward(ctx) without annotations/defaults/decorators')
        argument = fn.args.args[0].arg
        if argument.startswith('_') or argument in SAFE_CALLS:
            raise ValueError('invalid reward argument')
        locals_ = set()
        for node in ast.walk(fn):
            if isinstance(node,ast.Assign):
                if (len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name)
                        or node.targets[0].id==argument or node.targets[0].id in SAFE_CALLS):
                    raise ValueError('only simple local assignments allowed')
                locals_.add(node.targets[0].id)
        _Validator(argument,locals_).visit(tree)
        self.body,self.argument,self.cap = fn.body,argument,float(cap)
        self.source_sha256 = hashlib.sha256(source.encode()).hexdigest()
        self.source_path = None

    @classmethod
    def from_spec(cls, spec, cap=.25):
        if ':' not in spec:raise ValueError('reward-hook must be module:fn')
        module,function = spec.rsplit(':',1)
        path = _find_source(module)
        if path.stat().st_size>32768:raise ValueError('reward source too large')
        instance = cls(path.read_text(),function,cap)
        instance.source_path = str(path)
        return instance

    def __call__(self, context):
        if set(context)!=PUBLIC_KEYS:
            raise ValueError('reward context must exactly match its public schema')
        if type(context['latent_z']) is not int or context['latent_z'] < -1:
            raise ValueError('reward latent_z must be an integer >= -1')
        clean = {}
        for name,value in context.items():
            if type(value) in (list,tuple):
                if len(value)>512:raise ValueError('reward input too large')
                clean[name] = [_Interpreter.number(x) for x in value]
            else:clean[name] = _Interpreter.number(value)
        finished,value = _Interpreter({self.argument:clean}).block(self.body)
        if not finished:raise ValueError('reward function did not return')
        return float(value)

    def episode_rewards(self, public_steps,active=None):
        remaining = self.cap
        rewards = []
        if active is None:active=np.ones(len(public_steps),bool)
        active=np.asarray(active,bool)
        if active.shape!=(len(public_steps),):raise ValueError('invalid reward active mask')
        for step,enabled in zip(public_steps,active):
            if not enabled:
                rewards.append(0.)
                continue
            value = self(step)
            clipped = math.copysign(min(abs(value),remaining),value)
            remaining = max(0.,remaining-abs(clipped))
            rewards.append(clipped)
        # float64 preserves the L1 cap at ordinary machine precision.
        return np.asarray(rewards,np.float64)
