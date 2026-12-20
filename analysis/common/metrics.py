from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score

_SCORER = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
_SMOOTH = SmoothingFunction().method1

def to_string(val):
    if val is None:
        return ''
    if isinstance(val, dict):
        return str(val.get('text', '')) if 'text' in val else str(val)
    if isinstance(val, list):
        return ' '.join(str(x) for x in val)
    return str(val) if val else ''

def compute_rouge(pred, ref):
    if not pred or not ref:
        return {'rouge1': 0, 'rouge2': 0, 'rougeL': 0}
    s = _SCORER.score(to_string(ref), to_string(pred))
    return {'rouge1': s['rouge1'].fmeasure, 'rouge2': s['rouge2'].fmeasure,
            'rougeL': s['rougeL'].fmeasure}

def compute_bleu(pred, ref):
    pred, ref = to_string(pred), to_string(ref)
    if not pred or not ref:
        return 0
    try:
        return sentence_bleu([ref.lower().split()], pred.lower().split(),
                             smoothing_function=_SMOOTH)
    except Exception:
        return 0

def compute_meteor(pred, ref):
    pred, ref = to_string(pred), to_string(ref)
    if not pred or not ref:
        return 0
    try:
        return meteor_score([ref.lower().split()], pred.lower().split())
    except Exception:
        return 0

def ngram_metrics(pred, ref):
    r = compute_rouge(pred, ref)
    r['bleu'] = compute_bleu(pred, ref)
    r['meteor'] = compute_meteor(pred, ref)
    return r

def bertscore_batch(preds, refs, batch_size=256, device="cuda:0"):
    from bert_score import score as bert_score
    out = []
    for i in range(0, len(preds), batch_size):
        P, R, F1 = bert_score([to_string(p) for p in preds[i:i + batch_size]],
                              [to_string(r) for r in refs[i:i + batch_size]],
                              lang="en", verbose=False, device=device)
        out.extend(F1.tolist())
    return out
