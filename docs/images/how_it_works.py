"""Draws how-it-works-light.svg and how-it-works-dark.svg beside this file. An illustration; sizes are those of the README."""
import os
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
C = {'light': dict(t='#1f2328', m='#59636e', bg='#ffffff', edge='#d1d9e0', line='#818b98', blue='#0969da', bf='#ddf4ff', hot='#bc4c00', hf='#fff1e5', green='#1a7f37', gf='#dafbe1', box='#f6f8fa'),
     'dark': dict(t='#f0f6fc', m='#9198a1', bg='#0d1117', edge='#3d444d', line='#9198a1', blue='#4493f8', bf='#0c2d52', hot='#db6d28', hf='#3d2010', green='#3fb950', gf='#12361f', box='#151b23')}
ALT = ("Animation of textkv. Saving: the model reads the text once, the notes of the later layers are also predicted from the first layers, "
       "and only the difference between the two is stored next to the text. Loading: the first layers run again, the prediction is repeated and the stored difference is added.")
ROWS, COLS = 7, 12
def make(c):
    o = ['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="424" viewBox="0 0 880 424" font-family="%s" role="img" aria-label="%s"><style>@media (prefers-reduced-motion:no-preference){'
         '.dash{stroke-dasharray:7 5;animation:flow 1s linear infinite}@keyframes flow{to{stroke-dashoffset:-12}}' % (FONT, ALT)]
    for r in range(ROWS):                    # layers appear from the first to the last; complete at time 0
        a = 10 + r * 9
        o.append('@keyframes r%d{0%%,5%%{opacity:1}7%%,%d%%{opacity:.12}%d%%,100%%{opacity:1}}.r%d{animation:r%d 9s infinite}' % (r, a, a + 4, r, r))
    o.append('}</style>')
    T = lambda x, y, t, s=13, f='t', w=400, a='start': o.append('<text x="%s" y="%s" font-size="%s" font-weight="%s" text-anchor="%s" fill="%s">%s</text>' % (x, y, s, w, a, c[f], t))
    R = lambda x, y, w, h, f, e, k='', rx=6: o.append('<rect%s x="%s" y="%s" width="%s" height="%s" rx="%s" fill="%s" stroke="%s"/>' % (' class="%s"' % k if k else '', x, y, w, h, rx, c[f], c[e]))
    def arrow(x, y, x2): o.append('<path class="dash" d="M%s %sH%s" fill="none" stroke="%s" stroke-width="1.8"/><path d="M%s %sl-9 -5v10z" fill="%s"/>' % (x, y, x2 - 8, c['line'], x2, y, c['line']))
    def grid(x, y, kind):
        for r in range(ROWS):
            yy = y + (ROWS - 1 - r) * 17
            for k in range(COLS):
                if kind == 'notes': R(x + k * 15, yy, 13, 14, 'bf' if r < 2 else 'box', 'blue' if r < 2 else 'line', 'r%d' % r, 2)
                else:
                    on = r >= 2 and (r * 5 + k * 7) % 11 == 0
                    R(x + k * 15, yy, 13, 14, 'hf' if on else 'box', 'hot' if on else 'edge', 'r%d' % r, 2)
    R(.5, .5, 879, 423, 'bg', 'edge', '', 10); T(24, 34, 'Saving', 15.5, 't', 600)
    R(24, 84, 110, 74, 'box', 'line'); T(79, 116, 'Long text', 14, 't', 600, 'middle'); T(79, 136, 'token ids', 12, 'm', 400, 'middle'); arrow(140, 121, 176)
    T(184, 52, 'Notes of the model (KV cache)', 12.5, 'm'); grid(184, 62, 'notes')
    T(184, 200, 'blue: first layers, not stored', 12, 'm'); T(184, 217, 'grey: others, compared with a guess', 12, 'm'); arrow(370, 121, 406)
    T(414, 52, 'What the prediction missed', 12.5, 'm'); grid(414, 62, 'miss'); T(414, 200, 'small, most round to zero', 12, 'm'); arrow(600, 121, 636)
    R(644, 70, 212, 102, 'bf', 'blue'); T(750, 98, 'File: text + correction', 14, 't', 600, 'middle'); T(750, 122, '22.6 MB', 17, 't', 600, 'middle')
    T(750, 142, 'the cache itself: 1.45 GB', 12, 'm', 400, 'middle'); T(750, 159, '25,000 tokens, Qwen2.5-7B', 12, 'm', 400, 'middle')
    o.append('<path d="M24 238H856" stroke="%s"/>' % c['edge']); T(24, 268, 'Loading', 15.5, 't', 600)
    B = lambda x, w, a, b, f='box', e='line': (R(x, 284, w, 58, f, e), T(x + w / 2, 309, a, 13.5, 't', 600 if f != 'box' else 400, 'middle'), T(x + w / 2, 328, b, 12 if f != 'box' else 13.5, 'm' if f != 'box' else 't', 400, 'middle'))
    B(24, 110, 'File', '64x smaller', 'bf', 'blue'); arrow(140, 313, 176); B(184, 180, 'Run only the', 'first layers'); arrow(370, 313, 406)
    B(414, 180, 'Predict the rest,', 'add the correction'); arrow(600, 313, 636); B(644, 212, 'Cache ready to use', 'close to the original, not identical', 'gf', 'green')
    o.append('<path d="M24 362H856" stroke="%s"/>' % c['edge']); T(24, 390, 'LongBench, 400 prompts, research code', 12.5, 'm')
    for x, n, v, k in ((290, 'full cache', 60.4, 'line'), (560, 'textkv, 64x smaller', 60.2, 'blue')):
        o.append('<rect x="%s" y="380" width="%.1f" height="12" rx="3" fill="%s"/>' % (x, v * 2, c[k])); T(x + v * 2 + 8, 391, '%.1f' % v, 13, 't', 600); T(x, 409, n, 12, 'm')
    return '\n'.join(o + ['</svg>']) + '\n'
for k, c in C.items(): open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'how-it-works-%s.svg' % k), 'w', encoding='utf-8', newline='\n').write(make(c))
