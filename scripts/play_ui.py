"""Flask-based human-vs-AI play UI for MCR.

Usage:
    python3 scripts/play_ui.py --checkpoint checkpoints/policy_it00050.pt
    python3 scripts/play_ui.py                       # no model -> uniform prior

Open http://localhost:5000/ in a browser.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functools import wraps                                  # noqa: E402

from flask import Flask, g, jsonify, request, send_from_directory  # noqa: E402

from game import Action, ActionKind, NUM_PLAYERS, to_code  # noqa: E402
from game.engine import Phase  # noqa: E402
from play_ui.ai import ModelInference, action_to_idx  # noqa: E402
from play_ui.auth import AuthStore  # noqa: E402
from play_ui.session import Session, SessionManager, _action_label, fan_estimate, hu_fan_preview  # noqa: E402

INDEX_HTML = ROOT / "play_ui" / "index.html"


def _action_dict(a: Action) -> dict:
    return {
        "idx": action_to_idx(a),
        "kind": a.kind.name,
        "tile": int(a.tile),
        "chi_mid": int(a.chi_mid),
        "label": _action_label(a),
    }


def _player_dict(sess: Session, p: int) -> dict:
    ps = sess.engine.state.players[p]
    hand_ids = ps.hand_tiles()
    melds = [
        {
            "kind": m.kind.name,
            "tile": int(m.tile),
            "tile_code": to_code(int(m.tile)),
            "from_player": int(m.from_player),
            "concealed": bool(m.concealed),
        }
        for m in ps.melds
    ]
    return {
        "seat": p,
        "hand": hand_ids,
        "hand_codes": [to_code(t) for t in hand_ids],
        "hand_size": len(hand_ids),
        "melds": melds,
        "discards": list(ps.discards),
        "discards_codes": [to_code(t) for t in ps.discards],
    }


def _engine_dict(sess: Session) -> dict:
    s = sess.engine.state
    return {
        "phase": sess.engine.phase.name,
        "current_actor": sess.engine.current_actor if sess.engine.phase != Phase.DONE else -1,
        "prevalent_wind": s.prevalent_wind,
        "dealer": s.dealer,
        "last_discard": int(s.last_discard),
        "last_discard_code": to_code(int(s.last_discard)) if s.last_discard >= 0 else None,
        "last_discarder": int(s.last_discarder),
        "last_drawn_tile": int(s.last_drawn_tile),
        "last_drawn_code": to_code(int(s.last_drawn_tile)) if s.last_drawn_tile >= 0 else None,
        "wall_remaining": s.total_wall_remaining(),
        "wall_per_player": [s.wall_size(p) for p in range(NUM_PLAYERS)],
        "turn_count": s.turn_count,
        "pending_bu_gang_tile": int(s.pending_bu_gang_tile),
        "pending_bu_gang_player": int(s.pending_bu_gang_player),
        "players": [_player_dict(sess, p) for p in range(NUM_PLAYERS)],
    }


def _session_summary(sess: Session) -> dict:
    return {
        "sid": sess.sid,
        "name": sess.name,
        "human_seat": sess.human_seat,
        "game_idx": sess.game_idx,
        "dealer": sess.current_dealer,
        "started": sess.started,
        "cumulative_score": sess.cumulative_score,
        "wins": sess.wins,
        "losses": sess.losses,
        "draws": sess.draws,
        "terminal": sess.engine.state.terminal,
    }


def _state_payload(sess: Session, model: ModelInference, *, fast: bool = False) -> dict:
    s = sess.engine.state
    terminal = s.terminal
    decision = None
    if not terminal:
        actor = sess.engine.current_actor
        legal = sess.engine.legal_actions()
        is_human = (actor == sess.human_seat)
        # `fast` = caller wants engine state without the slow model.score forward
        # pass and fan_estimate search. Used for the initial deal so the cascade
        # animation can play immediately; probs/fan are fetched in a follow-up.
        probs = None
        if is_human and not fast:
            probs = model.score(sess.engine, actor)
        actions = []
        for a in legal:
            d = _action_dict(a)
            if probs is not None:
                d["prob"] = float(probs[d["idx"]])
            else:
                d["prob"] = None
            actions.append(d)
        decision = {
            "is_human_turn": is_human,
            "actor": actor,
            "phase": sess.engine.phase.name,
            "legal_actions": actions,
            "model_loaded": model.loaded,
            "fast": fast,
        }
        if is_human and not fast:
            est = fan_estimate(sess.engine, actor)
            if est is not None:
                est = dict(est)
                if "breakdown" in est:
                    est["breakdown"] = [{"name": n, "fan": f} for n, f in est["breakdown"]]
                if "visible_breakdown" in est:
                    est["visible_breakdown"] = [{"name": n, "fan": f} for n, f in est["visible_breakdown"]]
                decision["fan_estimate"] = est
    result = None
    if terminal and sess.last_result is not None:
        r = sess.last_result
        result = {
            "winner": r.winner,
            "hu_kind": r.hu_kind,
            "fan_total": r.fan_total,
            "fan_breakdown": [
                {"name": name, "fan": int(fan)}
                for (fan, name) in r.fan_breakdown
            ] if r.fan_breakdown else [],
            "score_delta": r.score_delta,
            "win_reward": r.win_reward,
        }
    return {
        "session": _session_summary(sess),
        "engine": _engine_dict(sess),
        "terminal": terminal,
        "result": result,
        "decision": decision,
        "history": [
            {"seat": h.seat, "label": h.label, "is_human": h.is_human,
             "game_idx": h.game_idx, "kind": h.kind, "tile": h.tile}
            for h in sess.history
        ],
    }


def _extract_token() -> str | None:
    h = request.headers.get("Authorization", "")
    if h.startswith("Bearer "):
        return h[len("Bearer "):].strip() or None
    # Fall back to query param so the page can also dev-test in browser.
    return request.args.get("token") or None


def create_app(checkpoint: str | None, model_key: str, device: str,
               stochastic_ai: bool, users_file: str) -> Flask:
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False
    manager = SessionManager()
    model = ModelInference(checkpoint, model_key=model_key, device=device)
    auth = AuthStore(users_file)
    app.config["MANAGER"] = manager
    app.config["MODEL"] = model
    app.config["AUTH"] = auth
    app.config["STOCHASTIC_AI"] = stochastic_ai

    def require_auth(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            token = _extract_token()
            username = auth.whoami(token)
            if not username:
                return jsonify({"error": "unauthorized"}), 401
            g.username = username
            return fn(*args, **kwargs)
        return wrapped

    @app.get("/")
    def index():
        return send_from_directory(str(INDEX_HTML.parent), "index.html")

    @app.get("/api/info")
    def info():
        return jsonify({
            "model_loaded": model.loaded,
            "checkpoint": model.checkpoint_path,
            "model_key": model.model_key,
            "device": str(model.device),
            "stochastic_ai": bool(app.config["STOCHASTIC_AI"]),
        })

    # ---- auth ----

    @app.post("/api/login")
    def login():
        body = request.get_json(silent=True) or {}
        username = (body.get("username") or "").strip()
        if not username:
            return jsonify({"error": "missing username"}), 400
        try:
            rec = auth.login(username)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify(rec)

    @app.get("/api/me")
    @require_auth
    def me():
        return jsonify({"username": g.username})

    # ---- sessions (scoped to user) ----

    @app.get("/api/sessions")
    @require_auth
    def list_sessions():
        return jsonify([_session_summary(s) for s in manager.list(owner=g.username)])

    @app.post("/api/sessions")
    @require_auth
    def create_session():
        body = request.get_json(silent=True) or {}
        name = body.get("name")
        human_seat = int(body.get("human_seat", 0))
        seed = body.get("seed")
        if seed is not None:
            seed = int(seed)
        sess = manager.create(owner=g.username, name=name,
                              human_seat=human_seat, seed=seed)
        # NB: do not auto-step here — the session is in the "pre-game lobby"
        # state until the client calls /start.
        return jsonify(_state_payload(sess, model))

    @app.delete("/api/sessions/<sid>")
    @require_auth
    def delete_session(sid: str):
        try:
            manager.delete(sid, owner=g.username)
        except PermissionError:
            return jsonify({"error": "forbidden"}), 403
        return jsonify({"ok": True})

    @app.get("/api/sessions/<sid>/state")
    @require_auth
    def get_state(sid: str):
        try:
            sess = manager.get(sid, owner=g.username)
        except KeyError:
            return jsonify({"error": "not_found"}), 404
        except PermissionError:
            return jsonify({"error": "forbidden"}), 403
        with sess.lock:
            return jsonify(_state_payload(sess, model))

    @app.post("/api/sessions/<sid>/act")
    @require_auth
    def act(sid: str):
        try:
            sess = manager.get(sid, owner=g.username)
        except KeyError:
            return jsonify({"error": "not_found"}), 404
        except PermissionError:
            return jsonify({"error": "forbidden"}), 403
        body = request.get_json(silent=True) or {}
        action_idx = body.get("action_idx")
        if action_idx is None:
            return jsonify({"error": "missing action_idx"}), 400
        action_idx = int(action_idx)
        with sess.lock:
            if sess.engine.state.terminal:
                return jsonify({"error": "game_terminal"}), 400
            if sess.engine.current_actor != sess.human_seat:
                return jsonify({"error": "not_human_turn"}), 400
            legal = sess.engine.legal_actions()
            chosen = next((a for a in legal if action_to_idx(a) == action_idx), None)
            if chosen is None:
                return jsonify({"error": "illegal_action", "legal": [_action_dict(a) for a in legal]}), 400
            sess.apply_action(chosen)
            fast = request.args.get("fast") == "1"
            return jsonify(_state_payload(sess, model, fast=fast))

    @app.post("/api/sessions/<sid>/ai_step")
    @require_auth
    def ai_step(sid: str):
        """Run ONE AI action and return state. `fast=1` skips the ~1s model
        forward pass + fan_estimate search — the client should then fetch
        /state once control settles on the human."""
        try:
            sess = manager.get(sid, owner=g.username)
        except KeyError:
            return jsonify({"error": "not_found"}), 404
        except PermissionError:
            return jsonify({"error": "forbidden"}), 403
        fast = request.args.get("fast") == "1"
        with sess.lock:
            if not sess.started:
                payload = _state_payload(sess, model, fast=fast)
                payload["advanced"] = False
                return jsonify(payload)
            advanced = sess.step_one_ai(model, stochastic=app.config["STOCHASTIC_AI"])
            payload = _state_payload(sess, model, fast=fast)
            payload["advanced"] = advanced
            return jsonify(payload)

    @app.post("/api/sessions/<sid>/new_game")
    @require_auth
    def new_game(sid: str):
        try:
            sess = manager.get(sid, owner=g.username)
        except KeyError:
            return jsonify({"error": "not_found"}), 404
        except PermissionError:
            return jsonify({"error": "forbidden"}), 403
        with sess.lock:
            sess.start_new_game()
            # Don't auto-step — new game lands in lobby until /start.
            return jsonify(_state_payload(sess, model))

    @app.post("/api/sessions/<sid>/start")
    @require_auth
    def start_game(sid: str):
        try:
            sess = manager.get(sid, owner=g.username)
        except KeyError:
            return jsonify({"error": "not_found"}), 404
        except PermissionError:
            return jsonify({"error": "forbidden"}), 403
        fast = request.args.get("fast") == "1"
        with sess.lock:
            sess.start()
            return jsonify(_state_payload(sess, model, fast=fast))

    return app


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None,
                   help="path to a .pt policy checkpoint (optional)")
    p.add_argument("--model", default="cnn_lstm",
                   help="MODEL_REGISTRY key (default: cnn_lstm — matches v3 training)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--deterministic_ai", action="store_true",
                   help="AI plays argmax instead of sampling")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--users_file", default=str(ROOT / "play_ui" / "users.json"),
                   help="JSON file storing username->token records")
    args = p.parse_args()

    app = create_app(
        checkpoint=args.checkpoint,
        model_key=args.model,
        device=args.device,
        stochastic_ai=not args.deterministic_ai,
        users_file=args.users_file,
    )
    print(f"[play_ui] starting on http://{args.host}:{args.port}/")
    if args.checkpoint:
        print(f"[play_ui] model: {args.checkpoint}")
    else:
        print(f"[play_ui] no checkpoint — uniform-over-legal prior")
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
