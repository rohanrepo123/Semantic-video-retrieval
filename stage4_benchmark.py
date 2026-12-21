import json
import time
from pathlib import Path
import numpy as np
from temporal import Searcher
from baseline_main import write_json

queries = json.loads(Path('stage4/queries_all.json').read_text())
report = {}
for name, cached in [('baseline',False),('cached',True)]:
    start = time.perf_counter()
    engine = Searcher('data/stage2/improved_index', 'cpu', cached)
    loaded = time.perf_counter()-start
    cold_start = time.perf_counter()
    engine.query(queries[0])
    cold = loaded + time.perf_counter()-cold_start
    for q in queries: engine.query(q)
    passes = []
    answers = []
    for _ in range(3):
        timings = []
        answers = []
        for q in queries:
            start = time.perf_counter(); a,_ = engine.query(q)
            timings.append(time.perf_counter()-start); answers.append(a)
        passes.append(timings)
    report[name] = {'load_seconds':loaded,'cold_start_seconds':cold,'passes_seconds':passes,
                    'warm_median_ms':float(np.median(passes)*1000),'warm_p95_ms':float(np.percentile(passes,95)*1000),
                    'cached_text_vectors':len(engine.cache)}
    write_json(f'stage4/{name}_answers.json', answers)
write_json('stage4/benchmark.json', report)
assert json.loads(Path('stage4/baseline_answers.json').read_text()) == json.loads(Path('stage4/cached_answers.json').read_text())
print(json.dumps(report,indent=2))
