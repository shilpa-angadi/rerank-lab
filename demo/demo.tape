Output demo/demo.gif

Set Theme { "name": "light", "background": "#ffffff", "foreground": "#1f2328", "cursor": "#1f2328", "selection": "#b6d7ff", "black": "#24292e", "red": "#cf222e", "green": "#116329", "yellow": "#9a6700", "blue": "#0969da", "magenta": "#8250df", "cyan": "#1b7c83", "white": "#6e7781", "brightBlack": "#57606a", "brightRed": "#cf222e", "brightGreen": "#116329", "brightYellow": "#9a6700", "brightBlue": "#0969da", "brightMagenta": "#8250df", "brightCyan": "#1b7c83", "brightWhite": "#24292f" }
Set Shell "bash"
Set FontSize 14
Set Width 1240
Set Height 760
Set Padding 24

Hide
Type "source .venv/bin/activate" Enter
Type "PS1='$ '" Enter
Type "Q='In domesticated populations of Saccharomyces cerevisiae, whole chromosome aneuploidy is very uncommon.'" Enter
Type "clear" Enter
Show

Sleep 700ms
Type "# stage 1: BM25 alone. The right paper is not in the top 5." Enter
Sleep 900ms
Type 'rerank-lab query "$Q" --retriever bm25 --no-rerank --top 5' Enter
Sleep 6s
Type "# stage 2: add the cross-encoder. It lifts the exact paper to rank 1." Enter
Sleep 900ms
Type 'rerank-lab query "$Q" --retriever bm25 --rerank --k 20 --top 5' Enter
Sleep 7s
Sleep 1500ms
