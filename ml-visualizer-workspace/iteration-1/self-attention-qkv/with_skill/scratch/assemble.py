import re
t=open('/home/claire/Documents/Projects/visualise/.claude/skills/ml-visualizer/assets/template.html').read()
css=open('lesson.css').read(); main=open('main.html').read(); js=open('lesson.js').read()
t=t.replace('{{TITLE}} · ML Visual Lab</title>','Self-Attention, Step by Step · ML Visual Lab</title>')
t=t.replace('{{ONE_SENTENCE_DESCRIPTION}}','An interactive walk through scaled dot-product self-attention (Q, K, V, scaling, softmax, weighted sum) on the sentence "the cat sat on the mat".')
t=re.sub(r'<!-- SLOT: add <script src>.*?-->\n','',t)
t=t.replace('/* SLOT: lesson-specific CSS goes here (keep it small; reuse the classes above). Delete this comment. */',css)
a=t.index('<main>'); b=t.index('</main>')+len('</main>'); t=t[:a]+main.rstrip('\n')+t[b:]
t=re.sub(r'\{\{TITLE\}\} · ML Visual Lab\. Dependencies: KaTeX 0\.16\.9<!-- SLOT:.*?-->','Self-Attention, Step by Step · ML Visual Lab. Dependencies: KaTeX 0.16.9 (math), Google Fonts (Inter, JetBrains Mono)',t)
a=t.index("const { palette, onTheme"); b=t.index("MLViz.ready();\n</script>")+len("MLViz.ready();\n"); t=t[:a]+js.rstrip('\n')+'\n'+t[b:]
assert not re.findall(r'SLOT|\{\{',t)
open('../self-attention.html','w').write(t)
