"""Loopback web dashboard: play the GNN agent, analyse positions, inspect models (SPEC §20.4)."""

from gnn_chess.dashboard.server import DashboardServer, main, serve_in_thread

__all__ = ["DashboardServer", "main", "serve_in_thread"]
