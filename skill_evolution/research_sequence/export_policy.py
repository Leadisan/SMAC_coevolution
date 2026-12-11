"""Export the frozen H1 JSON return tree for review; not the online evaluator."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from skill_evolution.timing_study.learning import choose


def source(model):
    threshold = model['paired_tree']['threshold']
    lines = ['"""Exported H1 invocation tree. Values estimate paired terminal win differences.',
             'Fixed-target attack commitment under the documented shared BASE/executor.',
             'None means skip; integers mean control-step launch delays.',
             '"""', '', 'def decide(features):']
    leaves = []
    def emit(node, depth):
        indent = '    '*depth
        if 'feature' in node:
            lines.append(f'{indent}if features[{node["feature"]!r}] <= {node["threshold"]!r}:')
            emit(node['left'], depth+1)
            lines.append(indent+'else:')
            emit(node['right'], depth+1)
        else:
            values = node['value']
            decision = None
            if node['samples'] >= 4 and max(values) > threshold:
                decision = (0,2,4)[max(range(3), key=lambda i: values[i])]
            lines.append(f'{indent}# training scene groups={node["samples"]}; estimated deltas [now,d2,d4]={values!r}')
            lines.append(f'{indent}return {decision!r}')
            leaves.append({'support_groups': node['samples'], 'estimated_win_deltas': values, 'decision': decision})
    emit(model['paired_tree']['tree'], 1)
    return '\n'.join(lines)+'\n', leaves


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    model=json.loads(args.model.read_text())
    text,leaves=source(model)
    namespace={}
    exec(compile(text,str(args.output),'exec'),namespace)
    checked=0
    for group in model['development_audit']['groups']:
        if group['features'] is not None:
            assert namespace['decide'](group['features'])==choose(model,'paired_tree',group['features'])
            checked+=1
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:stream.write(text)
    report={'model_sha256':hashlib.sha256(args.model.read_bytes()).hexdigest(),
            'export_sha256':hashlib.sha256(args.output.read_bytes()).hexdigest(),
            'export_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'development_anchor_decisions_checked':checked,'all_checked_decisions_equal':True,
            'leaf_count':len(leaves),'leaves':leaves,
            'scope':'Review artifact; frozen online evaluation uses original JSON tree. Decision equivalence is not efficacy.'}
    with args.output.with_suffix('.audit.json').open('x') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
