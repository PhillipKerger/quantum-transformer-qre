from common import *
def selected(model,route):
    return next(r['candidate'] for r in read('locked.json')['choices'] if r['model']==model and r['route']==route and r['tv_cap']==CFG['means']['max_predictive_tv'])
