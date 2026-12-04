# LaTeX Preamble

Source-owned LaTeX declarations injected by the locked Template producer
before Pandoc compilation. Keep this file limited to declarations the
manuscript uses.

```latex
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{amsthm}
\usepackage{listings}
\usepackage{tocloft}
\setlength{\cftbeforesecskip}{1pt}
\definecolor{ChessferenceLink}{HTML}{C1121F}
\AtBeginDocument{\hypersetup{linkcolor=ChessferenceLink,citecolor=ChessferenceLink,
  urlcolor=ChessferenceLink,anchorcolor=ChessferenceLink,filecolor=ChessferenceLink}}

% The render driver supplies a single date for the PDF and HTML editions.
\InputIfFileExists{chessference-render-date.tex}{}{}

\newtheorem{theorem}{Theorem}
\newtheorem{definition}{Definition}
\newtheorem{remark}{Remark}
\newtheorem{example}{Example}
```
