import sys, json, runpy
sys.argv = ['pkg_contexts.py', 'dist/submission_v163_titlelock_refill36_candidate', 'ctx_v163', 'samples25', 'scidqa60', 'spiqaB60']
try:
    runpy.run_path('optimizer/pkg_contexts.py', run_name='__main__')
finally:
    log = sys.modules['main'].TITLE_LOCK_LOG
    json.dump(log, open('results/evaluator_v2_20261014/ctx_v163/title_lock_log.json', 'w', encoding='utf-8'), indent=1)
    print('TITLE_LOCKS', len(log), flush=True)
