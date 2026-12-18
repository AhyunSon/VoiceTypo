# perform_app.js = the team recogniser port taken from live_part2.js (VT constants .. vtClassify, calibration) + perform_core.js
src = open('live_part2.js', encoding='utf8').read()
a = src[src.index('const VT = {'):src.index('// the analyser used for the meters')]
b = src[src.index('function vtCalStart()'):src.index('function vtCalShow(')]
core = open('perform_core.js', encoding='utf8').read()
head = core[:core.index('/* ------------------------------------------------------------------ settings */')]
rest = core[len(head):]
open('perform_app.js', 'w', encoding='utf8', newline='\n').write(head + '/* ---- team recogniser (02_formant port, from live_part2.js) ---- */\n' + a + b + '\n' + rest)
print('perform_app.js', len(head + a + b + rest))
