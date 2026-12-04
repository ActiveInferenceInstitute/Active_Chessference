# src/gnn_chess/engines — agent guidance

UCI bridge (SPEC §13.1, §20.5).

- External engines run only through `UCIEngine` (leased subprocess, CPU and
  memory limits); never import an engine runtime.
- The shim must keep identifying itself as Active_Chessference.
