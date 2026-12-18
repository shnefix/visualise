import re
T=open('/home/claire/Documents/Projects/visualise/.claude/skills/ml-visualizer/assets/template.html').read()
css=open('scratch/lesson_css.css').read(); body=open('scratch/lesson_body.html').read(); js=open('scratch/lesson_js.js').read()
T=T.replace('{{TITLE}} · ML Visual Lab</title>','k-means clustering · ML Visual Lab</title>')
T=T.replace('{{ONE_SENTENCE_DESCRIPTION}}','Interactive k-means lab: change k, step through assign and update iterations and watch the centroids converge.')
T=re.sub(r'<!-- SLOT: add <script src>.*?-->\n','',T)
T=re.sub(r'/\* SLOT: lesson-specific CSS.*?\*/',css,T)
a=T.index('<main>'); b=T.index('<script type="module">')
T=T[:a]+body+'\n'+T[b:]
a=T.index('<script type="module">')+len('<script type="module">'); b=T.index('</script>',a)
T=T[:a]+'\n'+js+T[b:]
open('kmeans-clustering.html','w').write(T)
