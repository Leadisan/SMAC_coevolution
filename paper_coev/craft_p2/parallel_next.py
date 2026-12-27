"""Dispatch the same independent requests in parallel, at the training barrier."""
import upper2
from controls import *
from concurrent.futures import ThreadPoolExecutor
import sys
labels={'openrun':['full2'],'mid2':['full3'],'mid3':['full4','late4']}
def one(arg):
    s,k=arg
    upper2.ask(s,k[:-1],int(k[-1]))
if __name__=='__main__':
    todo=[(s,k) for k in labels[sys.argv[1]] for s in SEEDS]
    with ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(one,todo))
