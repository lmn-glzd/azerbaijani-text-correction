"""Word-level error analysis of selected runs.

For every example the prediction is aligned to the reference (word-level Levenshtein with backtrace) in the
evaluation view (raw for Facebook, normalized for ASR). Every remaining word error is put in one category:
  case        substitution that differs only in letter case                      (raw view only)
  punct       substitution that differs only in punctuation (and case)           (raw view only)
  azletter    substitution that differs only in Azerbaijani-specific letters vs their ASCII forms
              (after lowercasing and removing punctuation)
  ending      same word start (common prefix >= 3 chars and >= half of the shorter word), different ending
  lexical     any other substitution
  deletion    reference word missing from the prediction
  insertion   extra word in the prediction
Preservation is analysed on the inputs whose raw text already equals the raw reference: each model output is
exact (identical), surface (differs only in case/punctuation/whitespace) or lexical (anything else).
"""
import json, sys, os, unicodedata, collections

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs')
AZ2ASCII = str.maketrans({'ə': 'e', 'ı': 'i', 'ö': 'o', 'ü': 'u', 'ş': 's', 'ç': 'c', 'ğ': 'g',
                          'Ə': 'E', 'Ö': 'O', 'Ü': 'U', 'Ş': 'S', 'Ç': 'C', 'Ğ': 'G', 'İ': 'I'})

def keep(c):
    cat = unicodedata.category(c)
    return cat.startswith('L') or cat == 'Nd' or c == '_' or c.isspace()

def lower_like_dotnet(s):
    # .NET ToLowerInvariant (used by the paper's evaluation scripts) leaves U+0130 'İ' unchanged,
    # whereas Python lower() turns it into 'i' + U+0307; keep it as .NET does.
    return ''.join(c if c == 'İ' else c.lower() for c in s)

def norm(s):  # the ASR evaluation view, as in analyze_archive.ps1
    s = lower_like_dotnet(unicodedata.normalize('NFC', s))
    s = ''.join(c if keep(c) else ' ' for c in s)
    return ' '.join(s.split())

def strip_punct(w):
    return ''.join(c for c in w if keep(c))

def align(a, b):
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]: ops.append(('S', a[i - 1], b[j - 1]))
            i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(('I', a[i - 1], None)); i -= 1      # extra prediction word
        else:
            ops.append(('D', None, b[j - 1])); j -= 1      # missing reference word
    return ops

def classify(p, r, raw):
    if raw and p.lower() == r.lower(): return 'case'
    if raw and strip_punct(p).lower() == strip_punct(r).lower(): return 'punct'
    pl, rl = strip_punct(p).lower(), strip_punct(r).lower()
    if pl.translate(AZ2ASCII) == rl.translate(AZ2ASCII): return 'azletter'
    k = 0
    while k < min(len(pl), len(rl)) and pl[k] == rl[k]: k += 1
    if k >= 3 and k >= min(len(pl), len(rl)) / 2: return 'ending'
    return 'lexical'

def analyse(path, asr, use_input=False):
    cnt = collections.Counter(); nref = 0
    pres = collections.Counter(); long_out = 0; n = 0
    for line in open(path, encoding='utf8'):
        r = json.loads(line); n += 1
        inp, ref, pred = r['author_text'], r['editor_text'], r['raw_response'] or ''
        if use_input: pred = inp
        P, R = (norm(pred), norm(ref)) if asr else (pred, ref)
        pw, rw = P.split(), R.split()
        nref += len(rw)
        for op, p, q in align(pw, rw):
            cnt['insertion' if op == 'I' else 'deletion' if op == 'D' else classify(p, q, not asr)] += 1
        if len(pred) > 2 * max(len(ref), 1) and len(pred) - len(ref) > 20: long_out += 1
        if inp == ref:  # input already correct in raw text
            if pred == ref: pres['exact'] += 1
            elif norm(pred) == norm(ref): pres['surface'] += 1
            else: pres['lexical'] += 1
    return cnt, nref, pres, long_out, n

RUNS = [
    ('Facebook', 'Unchanged input', 'zeroshot/runs/facebook-test-Gemma4-31B', False),
    ('ASR', 'Unchanged input', 'zeroshot/runs/asr-test-Gemma4-31B', True),
    ('Facebook', 'FT Qwen3.5-9B (default)', 'finetuned/results/eval-Qwen3.5-9B-facebook-default', False),
    ('Facebook', 'FT Llama-3.2-1B (source)', 'finetuned/results/eval-Llama3.2-1B-facebook-facebook', False),
    ('Facebook', 'ZS Gemma4-31B', 'zeroshot/runs/facebook-test-Gemma4-31B', False),
    ('ASR', 'FT Qwen3.5-27B (source)', 'finetuned/results/eval-Qwen3.5-27B-asr-asr', True),
    ('ASR', 'FT Llama-3.2-1B (source)', 'finetuned/results/eval-Llama3.2-1B-asr-asr', True),
    ('ASR', 'ZS Gemma4-31B', 'zeroshot/runs/asr-test-Gemma4-31B', True),
]
CATS = ['case', 'punct', 'azletter', 'ending', 'lexical', 'deletion', 'insertion']
out = {}
for src, label, run, asr in RUNS:
    cnt, nref, pres, long_out, n = analyse(os.path.join(ROOT, run, 'results.jsonl'), asr, label == 'Unchanged input')
    tot = sum(cnt.values())
    print(f'\n== {src} | {label} | examples={n} ref_words={nref} word_errors={tot} (WER {tot / nref:.4f})')
    print('   ' + '  '.join(f'{c}={cnt[c]} ({100 * cnt[c] / tot:.1f}%)' for c in CATS))
    pt = sum(pres.values())
    print(f'   unchanged-input examples={pt}: ' + '  '.join(f'{k}={pres[k]} ({100 * pres[k] / pt:.1f}%)' for k in ('exact', 'surface', 'lexical')))
    print(f'   outputs >2x reference length (+20 chars): {long_out} ({100 * long_out / n:.2f}%)')
    out[label + ' | ' + src] = dict(cnt=dict(cnt), nref=nref, pres=dict(pres), long=long_out, n=n)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'error_analysis.json'), 'w'), indent=1)
