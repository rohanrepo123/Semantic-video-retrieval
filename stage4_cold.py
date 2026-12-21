import time
start=time.perf_counter()
import json,sys
from pathlib import Path
from temporal import Searcher
from baseline_main import write_json
engine=Searcher('data/stage2/improved_index','cpu',sys.argv[1]=='cached')
q=json.loads(Path('stage4/queries_all.json').read_text())[0]
a,_=engine.query(q)
write_json('stage4/cold_'+sys.argv[1]+'.json',{'seconds_from_script_start_to_first_answer':time.perf_counter()-start,'answer':a,'mode':sys.argv[1],'note':'Fresh Python process; OS filesystem cache not flushed; no model download.'})
