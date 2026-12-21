"""Temporal clause retrieval with ordered evidence and optional query-vector caching."""
import json
import re
import time
from pathlib import Path
import numpy as np
from retrieval import Encoder, normalize
from stage2_retrieval import fuse_scores
from baseline_main import write_json


def clauses(text):
    leading = re.match(r"^after\s+(.+?),\s*(?:show|find)?\s*(.+)$", text, re.I)
    if leading:
        return leading[2], leading[1], "after"
    match = re.match(r"^(.+?)\s+(before|after)\s+(.+)$", text, re.I)
    if match:
        return match[1].rstrip(","), match[3], match[2].lower()
    return text, None, None


def ordered_scores(target, anchor, frames, relation):
    scores = np.full(len(frames), -np.inf)
    witnesses = np.full(len(frames), -1, dtype=int)
    for video in sorted({f['video'] for f in frames}):
        indices = sorted((i for i,f in enumerate(frames) if f['video']==video), key=lambda i: frames[i]['seconds'])
        if relation == 'before':
            indices.reverse()
        best = None
        for i in indices:
            if best is not None:
                scores[i] = .7 * target[i] + .3 * anchor[best]
                witnesses[i] = best
            if best is None or anchor[i] > anchor[best]:
                best = i
    return scores, witnesses


class Searcher:
    def __init__(self, index, device='auto', cache=True):
        with np.load(Path(index)/'frames.npz', allow_pickle=False) as data:
            self.embeddings = normalize(data['embeddings'])
            self.meta = json.loads(str(data['metadata'].item()))
        self.frames = self.meta['frames']
        self.encoder = Encoder(self.meta['model'], self.meta['revision'], device)
        self.cache_enabled = cache
        self.cache = {}
        self.threshold = json.loads((Path(__file__).parent/'stage3/rejection_config.json').read_text())['threshold']

    def scores(self, text):
        if self.cache_enabled and text in self.cache:
            vector = self.cache[text]
        else:
            vector = self.encoder.encode(texts=[text])[0]
            if self.cache_enabled:
                self.cache[text] = vector
        scores = self.embeddings @ vector
        return fuse_scores(scores, self.meta['local_weight']) if scores.ndim == 2 else scores

    def query(self, query):
        target, anchor, relation = clauses(query['text'])
        scores = self.scores(target)
        witnesses = None
        if anchor:
            scores, witnesses = ordered_scores(scores, self.scores(anchor), self.frames, relation)
        i = int(np.argmax(scores))
        frame = self.frames[i]
        score = float(scores[i])
        answer = {'id':query['id'], 'status':'NOT_FOUND'}
        if np.isfinite(score) and score >= self.threshold:
            answer = {'id':query['id'], 'status':'FOUND', 'video_id':Path(frame['video']).stem,
                      'time_s':frame['seconds'], 'score':score}
        evidence = {'id':query['id'], 'target_clause':target, 'anchor_clause':anchor,
                    'relation':relation, 'candidate':{'video':frame['video'],'seconds':frame['seconds']},
                    'score':score if np.isfinite(score) else None}
        if witnesses is not None and witnesses[i]>=0:
            f = self.frames[witnesses[i]]
            evidence['anchor'] = {'video':f['video'],'seconds':f['seconds']}
        return answer, evidence


def search(args):
    start = time.perf_counter()
    engine = Searcher(args.index, args.device)
    queries = json.loads(Path(args.queries).read_text(encoding='utf-8-sig'))
    answers, evidence = [], []
    times = []
    for query in queries:
        t = time.perf_counter()
        answer, detail = engine.query(query)
        times.append(time.perf_counter()-t)
        answers.append(answer); evidence.append(detail)
    write_json(args.out, answers)
    write_json(Path(args.out).with_suffix('.temporal.json'), evidence)
    write_json(Path(args.out).with_suffix('.timing.json'), {'total_seconds':time.perf_counter()-start,'individual_seconds':times})
