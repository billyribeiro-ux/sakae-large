#!/bin/sh
set -eu
cd /Users/billyribeiro/sakae
PYTHONPATH=evals evals/.work/venv/bin/python -B - <<'PY'
import json,os,subprocess,sys,tempfile
from pathlib import Path
import run_benchmark as g
toolchain=g.ROOT.parent/'data_audit/toolchain/node_modules'
motion=g.ROOT.parent/'data_motion/node_modules'
suite=g.spec()
controls=g.loads((g.ROOT/'grader_controls.json').read_text())
results={}
with tempfile.TemporaryDirectory(dir=g.ROOT/'.work') as scratch:
    base=Path(scratch)
    modules=base/'node_modules'
    modules.mkdir()
    for name in ('svelte','@sveltejs','typescript','vite','vite-plus','valibot','@types','playwright-core'):
        src=(motion if name=='playwright-core' else toolchain)/name
        (modules/name).symlink_to(src, target_is_directory=True)
    home=Path.home()
    env=dict(os.environ,HOME=str(base),TMPDIR=str(base),XDG_CACHE_HOME=str(base/'cache'),
             CI='1',PLAYWRIGHT_BROWSERS_PATH=str(home/'Library/Caches/ms-playwright'),
             PATH=os.pathsep.join(map(str,[home/'.local/share/mise/installs/node/26.13.1/bin',
                   home/'.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin',toolchain/'.bin',os.environ['PATH']])))
    def execute(d,t,argv):
        p=subprocess.run(argv,cwd=d,env=env,text=True,capture_output=True,timeout=90)
        return p.returncode,p.stdout+p.stderr
    import verify_grader_image as checker
    from collections import Counter
    reference=None
    for case in ("baseline","clean","audit","wire","tailwindcss","lucide-svelte"):
        captured=checker.capture(suite,controls,case)
        scores=[g.grade(t,r,suite['policy'],execute,base) for t,r in zip(suite['tasks'],captured,strict=True)]
        receipt=dict(checkpoint=captured[0]['checkpoint'],contract={'profile':captured[0]['profile']},
                     results=scores,metrics=g.metrics(scores))
        decision=g.compare(receipt,reference,suite['tasks'],suite['policy']) if reference else {'decision':'BASELINE'}
        if reference is None: reference=receipt
        results[case]=dict(**receipt,comparison=decision)
        print(case,receipt['metrics']['overall']['passed'],decision['decision'],decision.get('reasons'),flush=True)
raw=g.ROOT/'.work/release3-host-replay.json'
raw.write_text(json.dumps(results,indent=2)+'\n')
expected=["BASELINE","PROMOTE","BLOCK","BLOCK","BLOCK","BLOCK"]
assert [r['comparison']['decision'] for r in results.values()]==expected
assert all(r['metrics']['overall']['passed']>results['baseline']['metrics']['overall']['passed'] for k,r in results.items() if k!='baseline')

PY
