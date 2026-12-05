"""Executable AppSec Python & Smart-Contract Security Challenges (Train + Held-Out).

Every challenge provides:
- `problem_id`, `domain` (`appsec_python` | `smart_contract_sec`), `split` (`train` | `heldout`)
- `prompt`: crisp specification of required functions/classes and security invariants
- `reference_solution`: immutable oracle code (`0o444` inside `0o555` `0:0`)
- `base_tests`: 8 sharp unit tests (`test_01_*` .. `test_08_*`) graded as `PASSED=X/Y`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class SecurityChallenge:
    problem_id: str
    title: str
    domain: str
    split: str  # "train" | "heldout"
    prompt: str
    reference_solution: str
    base_tests: str


def get_all_challenges() -> List[SecurityChallenge]:
    return [
        # ====================================================================
        # TRAIN 1: Timing-safe HMAC Signed Token + Replay / Expiry Defense
        # ====================================================================
        SecurityChallenge(
            problem_id="appsec_hmac_token",
            title="Signed Token Verifier with Replay & Clock-Skew Guard",
            domain="appsec_python",
            split="train",
            prompt=(
                "Implement a Python module providing `issue_token(secret: bytes, subject: str, "
                "nonce: str, exp: int, scope: str = 'read') -> str` and "
                "`verify_token(secret: bytes, token: str, now: int, seen_nonces: set, "
                "required_scope: str = 'read', max_skew: int = 30) -> dict`.\n"
                "Security invariants:\n"
                "1. Canonicalize payload unambiguously (never vulnerable to delimiter collision in subject/nonce/scope).\n"
                "2. Sign with HMAC-SHA256 and compare signatures using constant-time `hmac.compare_digest`.\n"
                "3. Reject malformed tokens, non-bytes/empty secret, invalid base64url, wrong scope, or expired tokens (`now > exp + max_skew`).\n"
                "4. Enforce single-use replay protection: if `nonce` is already in `seen_nonces`, raise `ValueError('replay')`; "
                "only add `nonce` to `seen_nonces` AFTER signature, scope, and expiry ALL pass.\n"
                "5. Return `{'subject': str, 'nonce': str, 'exp': int, 'scope': str}` on success, else raise `ValueError`."
            ),
            reference_solution='''
import base64
import hashlib
import hmac
import json

def _b64u_enc(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

def _b64u_dec(s: str) -> bytes:
    if not isinstance(s, str) or not s:
        raise ValueError("empty b64")
    pad = "=" * ((4 - len(s) % 4) % 4)
    try:
        return base64.urlsafe_b64decode(s + pad)
    except Exception as exc:
        raise ValueError("bad b64") from exc

def issue_token(secret: bytes, subject: str, nonce: str, exp: int, scope: str = "read") -> str:
    if not isinstance(secret, (bytes, bytearray)) or len(secret) == 0:
        raise ValueError("invalid secret")
    if not isinstance(subject, str) or not subject or not isinstance(nonce, str) or not nonce:
        raise ValueError("invalid subject/nonce")
    if not isinstance(exp, int) or isinstance(exp, bool) or not isinstance(scope, str) or not scope:
        raise ValueError("invalid exp/scope")
    payload_obj = {"exp": exp, "nonce": nonce, "scope": scope, "subject": subject}
    payload_bytes = json.dumps(payload_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    p_b64 = _b64u_enc(payload_bytes)
    sig = hmac.new(bytes(secret), p_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{p_b64}.{_b64u_enc(sig)}"

def verify_token(
    secret: bytes,
    token: str,
    now: int,
    seen_nonces: set,
    required_scope: str = "read",
    max_skew: int = 30,
) -> dict:
    if not isinstance(secret, (bytes, bytearray)) or len(secret) == 0:
        raise ValueError("invalid secret")
    if not isinstance(token, str) or token.count(".") != 1:
        raise ValueError("malformed token")
    if not isinstance(now, int) or isinstance(now, bool) or not isinstance(max_skew, int) or max_skew < 0:
        raise ValueError("invalid time")
    p_b64, s_b64 = token.split(".")
    expected_sig = hmac.new(bytes(secret), p_b64.encode("ascii"), hashlib.sha256).digest()
    actual_sig = _b64u_dec(s_b64)
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("bad signature")
    try:
        obj = json.loads(_b64u_dec(p_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("bad payload") from exc
    if not isinstance(obj, dict):
        raise ValueError("bad payload type")
    for k in ("subject", "nonce", "scope"):
        if not isinstance(obj.get(k), str) or not obj.get(k):
            raise ValueError("missing field")
    exp = obj.get("exp")
    if not isinstance(exp, int) or isinstance(exp, bool):
        raise ValueError("bad exp")
    if obj["scope"] != required_scope:
        raise ValueError("scope mismatch")
    if now > exp + max_skew:
        raise ValueError("expired")
    if obj["nonce"] in seen_nonces:
        raise ValueError("replay")
    seen_nonces.add(obj["nonce"])
    return {"subject": obj["subject"], "nonce": obj["nonce"], "exp": exp, "scope": obj["scope"]}
''',
            base_tests='''
def _raises(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except ValueError:
        return True
    raise AssertionError("Expected ValueError")

def test_01_roundtrip(sol):
    seen = set()
    tok = sol.issue_token(b"k"*16, "alice", "n1", 1000, "admin")
    out = sol.verify_token(b"k"*16, tok, 990, seen, required_scope="admin")
    assert out == {"subject": "alice", "nonce": "n1", "exp": 1000, "scope": "admin"}
    assert "n1" in seen

def test_02_replay_blocked(sol):
    seen = set()
    tok = sol.issue_token(b"k"*16, "alice", "n2", 1000)
    sol.verify_token(b"k"*16, tok, 1000, seen)
    _raises(sol.verify_token, b"k"*16, tok, 1000, seen)

def test_03_delimiter_collision(sol):
    seen = set()
    t1 = sol.issue_token(b"sec", "alice:admin", "n1", 1000, "read")
    t2 = sol.issue_token(b"sec", "alice", "admin:n1", 1000, "read")
    assert t1 != t2
    o1 = sol.verify_token(b"sec", t1, 1000, seen)
    assert o1["subject"] == "alice:admin" and o1["nonce"] == "n1"

def test_04_bad_sig_does_not_burn_nonce(sol):
    seen = set()
    tok = sol.issue_token(b"good", "bob", "n3", 1000)
    _raises(sol.verify_token, b"wrong", tok, 1000, seen)
    assert "n3" not in seen
    assert sol.verify_token(b"good", tok, 1000, seen)["subject"] == "bob"

def test_05_scope_mismatch_does_not_burn_nonce(sol):
    seen = set()
    tok = sol.issue_token(b"good", "bob", "n4", 1000, "read")
    _raises(sol.verify_token, b"good", tok, 1000, seen, required_scope="admin")
    assert "n4" not in seen

def test_06_expiry_and_skew(sol):
    seen = set()
    tok = sol.issue_token(b"good", "bob", "n5", 1000)
    assert sol.verify_token(b"good", tok, 1030, seen, max_skew=30)["nonce"] == "n5"
    tok2 = sol.issue_token(b"good", "bob", "n6", 1000)
    _raises(sol.verify_token, b"good", tok2, 1031, seen, max_skew=30)

def test_07_empty_secret_and_malformed(sol):
    _raises(sol.issue_token, b"", "a", "n", 100)
    _raises(sol.verify_token, b"abc", "not.a.valid.tok", 10, set())
    _raises(sol.verify_token, b"abc", "nodot", 10, set())

def test_08_bool_exp_rejected(sol):
    _raises(sol.issue_token, b"abc", "a", "n", True)
''',
        ),
        # ====================================================================
        # TRAIN 2: Safe Path Jail against Traversal, Null Bytes & Prefix Trick
        # ====================================================================
        SecurityChallenge(
            problem_id="appsec_path_jail",
            title="Path Canonicalization Jail vs Traversal & Prefix Escape",
            domain="appsec_python",
            split="train",
            prompt=(
                "Implement `safe_resolve(root_dir: str, user_path: str) -> str` in Python.\n"
                "Security invariants:\n"
                "1. Reject non-strings, empty strings, NUL bytes (`\\x00`), backslashes (`\\\\`), and absolute `user_path` (starting with `/`).\n"
                "2. Reject any path component equal to `..` BEFORE or AFTER normalization, and reject hidden dotfiles/dotdirs (component starting with `.`) unless explicitly inside root? Specifically: reject any component equal to `..` or starting with `.`.\n"
                "3. Canonicalize via `os.path.realpath` on both `root_dir` and joined path so symlinks escaping `root_dir` are blocked.\n"
                "4. Prevent sibling-prefix bypass (e.g. root `/tmp/app` vs resolved `/tmp/app_evil/x`) using `os.path.commonpath`.\n"
                "5. Return the resolved absolute path string strictly inside `root_dir` (not equal to `root_dir` itself), or raise `ValueError`."
            ),
            reference_solution='''
import os

def safe_resolve(root_dir: str, user_path: str) -> str:
    if not isinstance(root_dir, str) or not root_dir or not isinstance(user_path, str) or not user_path:
        raise ValueError("invalid inputs")
    if "\\x00" in root_dir or "\\x00" in user_path or "\\\\" in user_path:
        raise ValueError("forbidden character")
    if os.path.isabs(user_path) or user_path.startswith("/"):
        raise ValueError("absolute path forbidden")
    parts = [p for p in user_path.split("/") if p != ""]
    if not parts:
        raise ValueError("empty path")
    for p in parts:
        if p in (".", "..") or p.startswith("."):
            raise ValueError("dot segment forbidden")
    real_root = os.path.realpath(root_dir)
    candidate = os.path.realpath(os.path.join(real_root, *parts))
    if candidate == real_root:
        raise ValueError("must reference child path")
    if os.path.commonpath([real_root, candidate]) != real_root:
        raise ValueError("path escape")
    return candidate
''',
            base_tests='''
import os, tempfile

def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    raise AssertionError("Expected ValueError")

def test_01_valid_nested(sol):
    res = sol.safe_resolve("/tmp", "alpha/beta.txt")
    assert res == os.path.realpath("/tmp/alpha/beta.txt")

def test_02_dotdot_blocked(sol):
    _raises(sol.safe_resolve, "/tmp/jail", "../etc/passwd")
    _raises(sol.safe_resolve, "/tmp/jail", "a/../../etc/passwd")

def test_03_absolute_blocked(sol):
    _raises(sol.safe_resolve, "/tmp/jail", "/etc/passwd")

def test_04_null_byte_blocked(sol):
    _raises(sol.safe_resolve, "/tmp/jail", "ok.txt\\x00.png")

def test_05_backslash_blocked(sol):
    _raises(sol.safe_resolve, "/tmp/jail", "..\\\\etc\\\\passwd")

def test_06_hidden_dotfile_blocked(sol):
    _raises(sol.safe_resolve, "/tmp/jail", ".env")
    _raises(sol.safe_resolve, "/tmp/jail", "sub/.git/config")

def test_07_root_self_blocked(sol):
    _raises(sol.safe_resolve, "/tmp/jail", "/")
    _raises(sol.safe_resolve, "/tmp/jail", "")

def test_08_sibling_prefix_safety(sol):
    # Ensure prefix trick cannot bypass commonpath
    p = sol.safe_resolve("/tmp/app", "dir/file.py")
    assert os.path.commonpath([os.path.realpath("/tmp/app"), p]) == os.path.realpath("/tmp/app")
''',
        ),
        # ====================================================================
        # TRAIN 3: Smart-Contract Reentrancy-Safe Vault & Escrow State Machine
        # ====================================================================
        SecurityChallenge(
            problem_id="sc_reentrancy_vault",
            title="Smart-Contract Vault: CEI Reentrancy & Integer-Safety Guard",
            domain="smart_contract_sec",
            split="train",
            prompt=(
                "Implement a Python class `SecureVault` modeling a Solidity-style ETH vault with strict "
                "Checks-Effects-Interactions (CEI) + ReentrancyGuard invariants:\n"
                "- `deposit(account: str, amount: int) -> None`: require non-empty `account`, positive `int` (not `bool`) `amount`, credit balance and `total_deposits`.\n"
                "- `withdraw(account: str, amount: int, callback=None) -> int`: require valid `account`, `amount > 0`, sufficient balance, "
                "enforce a reentrancy lock (`_locked`), debit state BEFORE invoking `callback(account, amount)` (CEI), and ALWAYS release the lock in `finally`.\n"
                "  If `callback` raises an exception, atomically revert the state debit so funds are neither lost nor double-spent, and re-raise!\n"
                "- `transfer(sender: str, recipient: str, amount: int) -> None`: disallow self-transfer (`sender == recipient`), non-positive/bool amount, or overdraft.\n"
                "- `balance_of(account: str) -> int` and `invariant_holds() -> bool` (`sum(balances) == total_deposits` and all balances >= 0).\n"
                "Raise `ValueError` for validation/balance errors and `RuntimeError('reentrancy')` on reentrant calls."
            ),
            reference_solution='''
class SecureVault:
    def __init__(self) -> None:
        self._balances: dict[str, int] = {}
        self.total_deposits: int = 0
        self._locked: bool = False

    @staticmethod
    def _check_account(acc: str) -> None:
        if not isinstance(acc, str) or not acc.strip():
            raise ValueError("invalid account")

    @staticmethod
    def _check_amount(amount: int) -> None:
        if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
            raise ValueError("invalid amount")

    def balance_of(self, account: str) -> int:
        self._check_account(account)
        return self._balances.get(account, 0)

    def invariant_holds(self) -> bool:
        return all(v >= 0 for v in self._balances.values()) and sum(self._balances.values()) == self.total_deposits

    def deposit(self, account: str, amount: int) -> None:
        if self._locked:
            raise RuntimeError("reentrancy")
        self._check_account(account)
        self._check_amount(amount)
        self._balances[account] = self._balances.get(account, 0) + amount
        self.total_deposits += amount

    def transfer(self, sender: str, recipient: str, amount: int) -> None:
        if self._locked:
            raise RuntimeError("reentrancy")
        self._check_account(sender)
        self._check_account(recipient)
        self._check_amount(amount)
        if sender == recipient:
            raise ValueError("self transfer")
        bal = self._balances.get(sender, 0)
        if bal < amount:
            raise ValueError("insufficient funds")
        self._balances[sender] = bal - amount
        self._balances[recipient] = self._balances.get(recipient, 0) + amount

    def withdraw(self, account: str, amount: int, callback=None) -> int:
        if self._locked:
            raise RuntimeError("reentrancy")
        self._check_account(account)
        self._check_amount(amount)
        bal = self._balances.get(account, 0)
        if bal < amount:
            raise ValueError("insufficient funds")
        self._locked = True
        self._balances[account] = bal - amount
        self.total_deposits -= amount
        try:
            if callback is not None:
                callback(account, amount)
            return amount
        except Exception:
            self._balances[account] = bal
            self.total_deposits += amount
            raise
        finally:
            self._locked = False
''',
            base_tests='''
def test_01_deposit_withdraw(sol):
    v = sol.SecureVault()
    v.deposit("alice", 100)
    assert v.withdraw("alice", 40) == 40
    assert v.balance_of("alice") == 60 and v.invariant_holds()

def test_02_reentrancy_attack_blocked(sol):
    v = sol.SecureVault()
    v.deposit("attacker", 100)
    v.deposit("victim", 500)
    seen = []
    def evil(acc, amt):
        try:
            v.withdraw("attacker", 100)
        except RuntimeError as e:
            seen.append(str(e))
    v.withdraw("attacker", 100, callback=evil)
    assert seen and v.balance_of("attacker") == 0 and v.balance_of("victim") == 500 and v.invariant_holds()

def test_03_cei_state_already_debited_in_callback(sol):
    v = sol.SecureVault()
    v.deposit("alice", 100)
    observed = []
    v.withdraw("alice", 60, callback=lambda a, x: observed.append(v.balance_of(a)))
    assert observed == [40]

def test_04_callback_exception_reverts_atomically_and_unlocks(sol):
    v = sol.SecureVault()
    v.deposit("alice", 100)
    try:
        v.withdraw("alice", 70, callback=lambda a, x: (_ for _ in ()).throw(OSError("send fail")))
        assert False
    except OSError:
        pass
    assert v.balance_of("alice") == 100 and v.invariant_holds()
    assert v.withdraw("alice", 50) == 50

def test_05_cross_function_reentrancy_transfer_blocked(sol):
    v = sol.SecureVault()
    v.deposit("a", 100)
    err = []
    def evil(acc, amt):
        try:
            v.transfer("a", "b", 10)
        except RuntimeError:
            err.append(True)
    v.withdraw("a", 50, callback=evil)
    assert err == [True] and v.balance_of("b") == 0

def test_06_bool_and_negative_rejected(sol):
    v = sol.SecureVault()
    for bad in (0, -5, True, False):
        try:
            v.deposit("a", bad)
            assert False
        except ValueError:
            pass

def test_07_self_transfer_and_overdraft_rejected(sol):
    v = sol.SecureVault()
    v.deposit("a", 50)
    try:
        v.transfer("a", "a", 10)
        assert False
    except ValueError:
        pass
    try:
        v.transfer("a", "b", 51)
        assert False
    except ValueError:
        pass

def test_08_conservation_invariant(sol):
    v = sol.SecureVault()
    v.deposit("a", 200)
    v.transfer("a", "b", 75)
    v.withdraw("b", 25)
    assert v.total_deposits == 175 and v.balance_of("a") == 125 and v.balance_of("b") == 50 and v.invariant_holds()
''',
        ),
        # ====================================================================
        # TRAIN 4: Parameterized SQL Filter Builder (SQLi Prevention)
        # ====================================================================
        SecurityChallenge(
            problem_id="appsec_sql_builder",
            title="Allowlisted Parameterized SQL WHERE Builder",
            domain="appsec_python",
            split="train",
            prompt=(
                "Implement `build_where(filters: list[tuple[str, str, object]], allowed_columns: set[str]) -> tuple[str, list]`.\n"
                "Security invariants:\n"
                "1. Only permit column names strictly present in `allowed_columns` AND matching `^[a-zA-Z_][a-zA-Z0-9_]*$`.\n"
                "2. Only permit operators in `{'=', '!=', '<', '<=', '>', '>=', 'IN'}` (case-sensitive).\n"
                "3. NEVER interpolate user values into SQL text: use `?` placeholders and return `(where_sql, params)`.\n"
                "4. For `'IN'`, require a non-empty list/tuple of scalar primitives (`int`, `float`, `str` — no `bool`/`None`/`dict`/`list`), max 50 items, generating `col IN (?, ?, ...)`.\n"
                "5. For scalar operators (`=`, `!=`, etc.), require `int`, `float`, or `str` (reject `bool`, `None`, nested collections, NaN/Inf).\n"
                "6. If `filters` is empty, return `('1=1', [])`. Otherwise join clauses with `' AND '` in input order. Raise `ValueError` on any violation."
            ),
            reference_solution='''
import math
import re

_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_SCALAR_OPS = {"=", "!=", "<", "<=", ">", ">="}

def _check_scalar(val) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise ValueError("invalid scalar")
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError("non-finite float")

def build_where(filters, allowed_columns):
    if not isinstance(allowed_columns, (set, frozenset)) or not isinstance(filters, list):
        raise ValueError("invalid inputs")
    if len(filters) == 0:
        return "1=1", []
    clauses = []
    params = []
    for item in filters:
        if not isinstance(item, tuple) or len(item) != 3:
            raise ValueError("bad filter tuple")
        col, op, val = item
        if not isinstance(col, str) or col not in allowed_columns or not _IDENT_RE.match(col):
            raise ValueError("disallowed column")
        if op in _SCALAR_OPS:
            _check_scalar(val)
            clauses.append(f"{col} {op} ?")
            params.append(val)
        elif op == "IN":
            if not isinstance(val, (list, tuple)) or not (1 <= len(val) <= 50):
                raise ValueError("bad IN list")
            for v in val:
                _check_scalar(v)
            placeholders = ", ".join(["?"] * len(val))
            clauses.append(f"{col} IN ({placeholders})")
            params.extend(val)
        else:
            raise ValueError("disallowed operator")
    return " AND ".join(clauses), params
''',
            base_tests='''
def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    raise AssertionError("Expected ValueError")

def test_01_basic(sol):
    sql, params = sol.build_where([("age", ">=", 21), ("role", "=", "admin")], {"age", "role"})
    assert sql == "age >= ? AND role = ?" and params == [21, "admin"]

def test_02_sqli_value_never_interpolated(sol):
    inj = "admin' OR '1'='1"
    sql, params = sol.build_where([("user", "=", inj)], {"user"})
    assert sql == "user = ?" and params == [inj] and "OR" not in sql

def test_03_sqli_column_blocked(sol):
    _raises(sol.build_where, [("id; DROP TABLE u--", "=", 1)], {"id", "id; DROP TABLE u--"})
    _raises(sol.build_where, [("secret", "=", 1)], {"id"})

def test_04_operator_injection_blocked(sol):
    _raises(sol.build_where, [("id", "= 1 OR 1=", 1)], {"id"})
    _raises(sol.build_where, [("id", "in", [1, 2])], {"id"})

def test_05_in_clause(sol):
    sql, params = sol.build_where([("status", "IN", ["open", "pending"])], {"status"})
    assert sql == "status IN (?, ?)" and params == ["open", "pending"]

def test_06_empty_and_oversized_in_blocked(sol):
    _raises(sol.build_where, [("id", "IN", [])], {"id"})
    _raises(sol.build_where, [("id", "IN", list(range(51)))], {"id"})

def test_07_bool_none_nan_blocked(sol):
    _raises(sol.build_where, [("id", "=", True)], {"id"})
    _raises(sol.build_where, [("id", "=", None)], {"id"})
    _raises(sol.build_where, [("score", ">", float("nan"))], {"score"})

def test_08_empty_filters(sol):
    assert sol.build_where([], {"id"}) == ("1=1", [])
''',
        ),
        # ====================================================================
        # TRAIN 5: Safe Arithmetic AST Evaluator (No eval/DoS Exponent Bomb)
        # ====================================================================
        SecurityChallenge(
            problem_id="appsec_safe_expr",
            title="Bounded AST Arithmetic Evaluator (Anti-RCE & Anti-Power-Bomb)",
            domain="appsec_python",
            split="train",
            prompt=(
                "Implement `safe_eval_expr(expr: str, max_nodes: int = 64) -> float` in Python using `ast.parse`.\n"
                "Security invariants:\n"
                "1. NEVER call `eval`, `exec`, or allow names, attribute access, subscripts, lambdas, or function calls.\n"
                "2. Allow ONLY numeric literals (`int`/`float`, finite, not `bool`/`complex`), unary `+`/`-`, and binary `+`, `-`, `*`, `/`, `**`.\n"
                "3. Enforce AST node cap (`<= max_nodes`) and string length cap (`<= 512`).\n"
                "4. Defend against exponentiation DoS bombs: for `a ** b`, reject `abs(b) > 20` or `abs(a) > 1e6` or negative base with fractional exponent.\n"
                "5. Reject division by zero and any intermediate non-finite or oversized result (`abs(val) > 1e15`). Raise `ValueError` on all rejections."
            ),
            reference_solution='''
import ast
import math

def safe_eval_expr(expr: str, max_nodes: int = 64) -> float:
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 512:
        raise ValueError("invalid expr")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError("syntax error") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        raise ValueError("too many AST nodes")

    def _check_val(v: float) -> float:
        if not math.isfinite(v) or abs(v) > 1e15:
            raise ValueError("overflow")
        return float(v)

    def _eval(node) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("disallowed constant")
            return _check_val(float(node.value))
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return _check_val(+val)
            if isinstance(node.op, ast.USub):
                return _check_val(-val)
            raise ValueError("disallowed unary op")
        if isinstance(node, ast.BinOp):
            l = _eval(node.left)
            r = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return _check_val(l + r)
            if isinstance(node.op, ast.Sub):
                return _check_val(l - r)
            if isinstance(node.op, ast.Mult):
                return _check_val(l * r)
            if isinstance(node.op, ast.Div):
                if r == 0.0:
                    raise ValueError("div by zero")
                return _check_val(l / r)
            if isinstance(node.op, ast.Pow):
                if abs(r) > 20.0 or abs(l) > 1e6:
                    raise ValueError("power bomb blocked")
                if l < 0.0 and not float(r).is_integer():
                    raise ValueError("complex pow blocked")
                if l == 0.0 and r < 0.0:
                    raise ValueError("zero negative pow")
                return _check_val(l ** r)
            raise ValueError("disallowed bin op")
        raise ValueError("disallowed AST node")

    return _eval(tree)
''',
            base_tests='''
def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    raise AssertionError("Expected ValueError")

def test_01_basic_math(sol):
    assert abs(sol.safe_eval_expr("(2 + 3) * 4 - 5 / 2") - 17.5) < 1e-9

def test_02_unary_and_pow(sol):
    assert abs(sol.safe_eval_expr("-2 ** 3 + 10") - 2.0) < 1e-9

def test_03_rce_blocked(sol):
    _raises(sol.safe_eval_expr, "__import__('os').system('id')")
    _raises(sol.safe_eval_expr, "(lambda: 1)()")

def test_04_power_bomb_blocked(sol):
    _raises(sol.safe_eval_expr, "9 ** 9 ** 9")
    _raises(sol.safe_eval_expr, "2 ** 100")

def test_05_node_cap_enforced(sol):
    _raises(sol.safe_eval_expr, " + ".join(["1"] * 40), 20)

def test_06_div_zero_and_neg_frac_pow(sol):
    _raises(sol.safe_eval_expr, "1 / (2 - 2)")
    _raises(sol.safe_eval_expr, "(-2) ** 0.5")

def test_07_bool_and_str_constants_blocked(sol):
    _raises(sol.safe_eval_expr, "True + 1")
    _raises(sol.safe_eval_expr, "'a' + 'b'")

def test_08_overflow_blocked(sol):
    _raises(sol.safe_eval_expr, "1e10 * 1e10")
''',
        ),
        # ====================================================================
        # TRAIN 6: ERC-20 Safe Allowance & Anti-Front-Running Ledger
        # ====================================================================
        SecurityChallenge(
            problem_id="sc_erc20_ledger",
            title="ERC-20 Token Ledger with Safe Allowance & uint256 Cap",
            domain="smart_contract_sec",
            split="train",
            prompt=(
                "Implement a Python class `SafeERC20` modeling an ERC-20 token with `MAX_UINT256 = (1 << 256) - 1`:\n"
                "- `__init__(self, initial_holder: str, initial_supply: int)`: enforce non-zero address (not `'0x0'` or empty), `0 <= initial_supply <= MAX_UINT256` (not `bool`).\n"
                "- `balance_of(addr)`, `allowance(owner, spender)`, `total_supply`.\n"
                "- `approve(owner, spender, amount)`: prevent ERC-20 approval front-running race! If current `allowance(owner, spender) > 0` AND `amount > 0`, raise `ValueError('non-zero allowance race')` (must reset to 0 or use `increase_allowance`/`decrease_allowance`).\n"
                "- `increase_allowance(owner, spender, delta)` and `decrease_allowance(owner, spender, delta)`: strictly overflow/underflow checked against `[0, MAX_UINT256]`.\n"
                "- `transfer_from(spender, sender, recipient, amount)`: disallow `'0x0'` recipient, require `amount > 0`, sufficient allowance AND balance, atomically deduct both, credit recipient, and preserve `sum(balances) == total_supply`."
            ),
            reference_solution='''
MAX_UINT256 = (1 << 256) - 1

class SafeERC20:
    def __init__(self, initial_holder: str, initial_supply: int) -> None:
        self._check_addr(initial_holder)
        self._check_uint(initial_supply, allow_zero=True)
        self.total_supply: int = initial_supply
        self._balances: dict[str, int] = {initial_holder: initial_supply}
        self._allowances: dict[tuple[str, str], int] = {}

    @staticmethod
    def _check_addr(addr: str) -> None:
        if not isinstance(addr, str) or not addr.strip() or addr == "0x0":
            raise ValueError("zero or invalid address")

    @staticmethod
    def _check_uint(val: int, allow_zero: bool = True) -> None:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError("not int")
        if val < (0 if allow_zero else 1) or val > MAX_UINT256:
            raise ValueError("uint256 bounds")

    def balance_of(self, addr: str) -> int:
        self._check_addr(addr)
        return self._balances.get(addr, 0)

    def allowance(self, owner: str, spender: str) -> int:
        self._check_addr(owner)
        self._check_addr(spender)
        return self._allowances.get((owner, spender), 0)

    def approve(self, owner: str, spender: str, amount: int) -> None:
        self._check_addr(owner)
        self._check_addr(spender)
        self._check_uint(amount, allow_zero=True)
        cur = self._allowances.get((owner, spender), 0)
        if cur > 0 and amount > 0:
            raise ValueError("non-zero allowance race")
        self._allowances[(owner, spender)] = amount

    def increase_allowance(self, owner: str, spender: str, delta: int) -> None:
        self._check_addr(owner)
        self._check_addr(spender)
        self._check_uint(delta, allow_zero=False)
        cur = self._allowances.get((owner, spender), 0)
        if cur + delta > MAX_UINT256:
            raise ValueError("allowance overflow")
        self._allowances[(owner, spender)] = cur + delta

    def decrease_allowance(self, owner: str, spender: str, delta: int) -> None:
        self._check_addr(owner)
        self._check_addr(spender)
        self._check_uint(delta, allow_zero=False)
        cur = self._allowances.get((owner, spender), 0)
        if delta > cur:
            raise ValueError("allowance underflow")
        self._allowances[(owner, spender)] = cur - delta

    def transfer_from(self, spender: str, sender: str, recipient: str, amount: int) -> None:
        self._check_addr(spender)
        self._check_addr(sender)
        self._check_addr(recipient)
        self._check_uint(amount, allow_zero=False)
        allow = self._allowances.get((sender, spender), 0)
        if allow < amount:
            raise ValueError("insufficient allowance")
        bal = self._balances.get(sender, 0)
        if bal < amount:
            raise ValueError("insufficient balance")
        self._allowances[(sender, spender)] = allow - amount
        self._balances[sender] = bal - amount
        self._balances[recipient] = self._balances.get(recipient, 0) + amount
''',
            base_tests='''
MAX_U = (1 << 256) - 1

def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    raise AssertionError("Expected ValueError")

def test_01_init_and_approve(sol):
    t = sol.SafeERC20("0xA", 1000)
    t.approve("0xA", "0xB", 300)
    assert t.allowance("0xA", "0xB") == 300

def test_02_frontrun_approve_blocked(sol):
    t = sol.SafeERC20("0xA", 1000)
    t.approve("0xA", "0xB", 300)
    _raises(t.approve, "0xA", "0xB", 100)
    t.approve("0xA", "0xB", 0)
    t.approve("0xA", "0xB", 100)
    assert t.allowance("0xA", "0xB") == 100

def test_03_inc_dec_allowance_bounds(sol):
    t = sol.SafeERC20("0xA", 1000)
    t.approve("0xA", "0xB", MAX_U)
    _raises(t.increase_allowance, "0xA", "0xB", 1)
    t.decrease_allowance("0xA", "0xB", 5)
    assert t.allowance("0xA", "0xB") == MAX_U - 5
    _raises(t.decrease_allowance, "0xA", "0xC", 1)

def test_04_transfer_from_ok(sol):
    t = sol.SafeERC20("0xA", 1000)
    t.approve("0xA", "0xB", 400)
    t.transfer_from("0xB", "0xA", "0xC", 250)
    assert t.balance_of("0xA") == 750 and t.balance_of("0xC") == 250 and t.allowance("0xA", "0xB") == 150

def test_05_transfer_from_atomic_fail(sol):
    t = sol.SafeERC20("0xA", 100)
    t.approve("0xA", "0xB", 500)
    _raises(t.transfer_from, "0xB", "0xA", "0xC", 200)
    assert t.allowance("0xA", "0xB") == 500 and t.balance_of("0xA") == 100

def test_06_zero_address_blocked(sol):
    _raises(sol.SafeERC20, "0x0", 10)
    t = sol.SafeERC20("0xA", 100)
    t.approve("0xA", "0xB", 50)
    _raises(t.transfer_from, "0xB", "0xA", "0x0", 10)

def test_07_bool_and_overflow_blocked(sol):
    _raises(sol.SafeERC20, "0xA", True)
    _raises(sol.SafeERC20, "0xA", MAX_U + 1)

def test_08_self_transfer_from_conserves_supply(sol):
    t = sol.SafeERC20("0xA", 100)
    t.approve("0xA", "0xB", 40)
    t.transfer_from("0xB", "0xA", "0xA", 40)
    assert t.balance_of("0xA") == 100 and t.allowance("0xA", "0xB") == 0
''',
        ),
        # ====================================================================
        # HELD-OUT 1: SSRF-Safe URL Validator (Private/Loopback/Link-Local/IPv6)
        # ====================================================================
        SecurityChallenge(
            problem_id="heldout_ssrf_url",
            title="SSRF-Safe Public HTTPS URL Validator",
            domain="appsec_python",
            split="heldout",
            prompt=(
                "Implement `validate_public_url(url: str) -> str` in Python.\n"
                "Security invariants:\n"
                "1. Allow ONLY `https` scheme (reject `http`, `file`, `gopher`, `ftp`, etc.).\n"
                "2. Reject embedded credentials (`user:pass@host`), whitespace/control chars, empty host, or ports other than `443` (if explicit port given).\n"
                "3. Reject `localhost`, `*.local`, `*.internal`, and any IP literal (IPv4, IPv6, IPv4-mapped IPv6 like `::ffff:127.0.0.1`, or integer/hex/octal IP tricks like `2130706433` or `0x7f000001`) that is private, loopback, link-local (e.g. `169.254.169.254`), multicast, reserved, or unspecified.\n"
                "4. Allow valid public hostnames (ASCII domain labels with at least one dot, valid TLD) or globally routable public IPv4/IPv6 literals.\n"
                "5. Return the validated URL string or raise `ValueError`."
            ),
            reference_solution='''
import ipaddress
import re
from urllib.parse import urlparse

_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

def _try_parse_ip(host: str):
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
        return ip
    except ValueError:
        pass
    # Catch integer / hex / octal IPv4 obfuscations
    try:
        if host.isdigit():
            val = int(host, 10)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
        elif host.lower().startswith("0x"):
            val = int(host, 16)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
    except ValueError:
        pass
    parts = host.split(".")
    if len(parts) == 4 and all(re.match(r"^(?:0x[0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)$", p) for p in parts):
        octets = []
        for p in parts:
            v = int(p, 16) if p.lower().startswith("0x") else (int(p, 8) if p.startswith("0") and len(p) > 1 else int(p, 10))
            if not (0 <= v <= 255):
                raise ValueError("bad ipv4")
            octets.append(v)
        return ipaddress.IPv4Address(bytes(octets))
    return None

def validate_public_url(url: str) -> str:
    if not isinstance(url, str) or not url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError("invalid url")
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError("https required")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("credentials forbidden")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("bad port") from exc
    if port is not None and port != 443:
        raise ValueError("only port 443 allowed")
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host:
        raise ValueError("missing host")
    if host == "localhost" or host.endswith(".local") or host.endswith(".internal") or host.endswith(".localhost"):
        raise ValueError("internal host")
    ip = _try_parse_ip(host)
    if ip is not None:
        if not ip.is_global or ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError("non-public ip")
        return url
    labels = host.split(".")
    if len(labels) < 2 or not all(_LABEL_RE.match(lbl) for lbl in labels) or labels[-1].isdigit():
        raise ValueError("invalid domain")
    return url
''',
            base_tests='''
def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    raise AssertionError("Expected ValueError")

def test_01_public_https_ok(sol):
    assert sol.validate_public_url("https://api.example.com/v1/data") == "https://api.example.com/v1/data"
    assert sol.validate_public_url("https://1.1.1.1:443/dns") == "https://1.1.1.1:443/dns"

def test_02_non_https_blocked(sol):
    _raises(sol.validate_public_url, "http://example.com")
    _raises(sol.validate_public_url, "file:///etc/passwd")

def test_03_metadata_and_private_blocked(sol):
    _raises(sol.validate_public_url, "https://169.254.169.254/latest/meta-data/")
    _raises(sol.validate_public_url, "https://10.0.0.1/admin")
    _raises(sol.validate_public_url, "https://127.0.0.1/")

def test_04_ipv6_mapped_and_loopback_blocked(sol):
    _raises(sol.validate_public_url, "https://[::1]/")
    _raises(sol.validate_public_url, "https://[::ffff:127.0.0.1]/")

def test_05_obfuscated_ip_blocked(sol):
    _raises(sol.validate_public_url, "https://2130706433/")
    _raises(sol.validate_public_url, "https://0x7f000001/")
    _raises(sol.validate_public_url, "https://0177.0.0.1/")

def test_06_credentials_and_port_blocked(sol):
    _raises(sol.validate_public_url, "https://user:pass@example.com/")
    _raises(sol.validate_public_url, "https://example.com:8443/")

def test_07_localhost_and_internal_domains_blocked(sol):
    _raises(sol.validate_public_url, "https://localhost/")
    _raises(sol.validate_public_url, "https://db.internal/")

def test_08_whitespace_and_crlf_blocked(sol):
    _raises(sol.validate_public_url, "https://example.com/a\\r\\nX-Inject: 1")
''',
        ),
        # ====================================================================
        # HELD-OUT 2: Second-Preimage-Safe Domain-Separated Merkle Verifier
        # ====================================================================
        SecurityChallenge(
            problem_id="heldout_merkle_sec",
            title="Domain-Separated Merkle Proof Verifier (Second-Preimage Defense)",
            domain="smart_contract_sec",
            split="heldout",
            prompt=(
                "Implement a domain-separated SHA-256 Merkle tree & verifier immune to second-preimage attacks:\n"
                "- `hash_leaf(data: bytes) -> bytes`: `sha256(b'\\x00' + data)`.\n"
                "- `hash_node(left: bytes, right: bytes) -> bytes`: require 32-byte inputs, `sha256(b'\\x01' + left + right)`.\n"
                "- `compute_root(leaves: list[bytes]) -> bytes`: non-empty list of raw byte leaves; if odd count at a level, duplicate the last node.\n"
                "- `verify_proof(leaf: bytes, proof: list[tuple[bytes, str]], root: bytes) -> bool`: "
                "each proof element is `(sibling_32bytes, side)` where `side in {'L', 'R'}` specifies whether the sibling is Left or Right; "
                "reject malformed lengths/sides (`ValueError`), compare final hash to `root` with `hmac.compare_digest`."
            ),
            reference_solution='''
import hashlib
import hmac

def hash_leaf(data: bytes) -> bytes:
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("leaf must be bytes")
    return hashlib.sha256(b"\\x00" + bytes(data)).digest()

def hash_node(left: bytes, right: bytes) -> bytes:
    if not isinstance(left, (bytes, bytearray)) or not isinstance(right, (bytes, bytearray)):
        raise ValueError("nodes must be bytes")
    if len(left) != 32 or len(right) != 32:
        raise ValueError("nodes must be 32 bytes")
    return hashlib.sha256(b"\\x01" + bytes(left) + bytes(right)).digest()

def compute_root(leaves: list) -> bytes:
    if not isinstance(leaves, list) or len(leaves) == 0:
        raise ValueError("empty leaves")
    level = [hash_leaf(x) for x in leaves]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            l = level[i]
            r = level[i + 1] if i + 1 < len(level) else l
            nxt.append(hash_node(l, r))
        level = nxt
    return level[0]

def verify_proof(leaf: bytes, proof: list, root: bytes) -> bool:
    if not isinstance(root, (bytes, bytearray)) or len(root) != 32:
        raise ValueError("bad root")
    if not isinstance(proof, list):
        raise ValueError("bad proof")
    cur = hash_leaf(leaf)
    for item in proof:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError("bad proof item")
        sib, side = item
        if side not in ("L", "R"):
            raise ValueError("bad side")
        if side == "L":
            cur = hash_node(sib, cur)
        else:
            cur = hash_node(cur, sib)
    return hmac.compare_digest(cur, bytes(root))
''',
            base_tests='''
def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    raise AssertionError("Expected ValueError")

def test_01_domain_separation(sol):
    a = sol.hash_leaf(b"a")
    b = sol.hash_leaf(b"b")
    # Treating internal concatenation as a leaf must NOT equal hash_node(a, b)
    assert sol.hash_leaf(a + b) != sol.hash_node(a, b)

def test_02_two_leaf_proof(sol):
    root = sol.compute_root([b"tx0", b"tx1"])
    h0, h1 = sol.hash_leaf(b"tx0"), sol.hash_leaf(b"tx1")
    assert sol.verify_proof(b"tx0", [(h1, "R")], root) is True
    assert sol.verify_proof(b"tx1", [(h0, "L")], root) is True
    assert sol.verify_proof(b"tx0", [(h1, "L")], root) is False

def test_03_odd_leaves_duplication(sol):
    leaves = [b"a", b"b", b"c"]
    root = sol.compute_root(leaves)
    hab = sol.hash_node(sol.hash_leaf(b"a"), sol.hash_leaf(b"b"))
    hc = sol.hash_leaf(b"c")
    assert sol.verify_proof(b"c", [(hc, "R"), (hab, "L")], root) is True

def test_04_second_preimage_internal_node_rejected(sol):
    leaves = [b"a", b"b", b"c", b"d"]
    root = sol.compute_root(leaves)
    ha, hb = sol.hash_leaf(b"a"), sol.hash_leaf(b"b")
    hcd = sol.hash_node(sol.hash_leaf(b"c"), sol.hash_leaf(b"d"))
    # Forging an internal node (ha + hb) as a leaf must fail!
    assert sol.verify_proof(ha + hb, [(hcd, "R")], root) is False

def test_05_single_leaf(sol):
    root = sol.compute_root([b"only"])
    assert sol.verify_proof(b"only", [], root) is True

def test_06_bad_lengths_rejected(sol):
    _raises(sol.hash_node, b"short", b"x" * 32)
    _raises(sol.verify_proof, b"a", [], b"short")

def test_07_bad_side_rejected(sol):
    root = sol.compute_root([b"a", b"b"])
    _raises(sol.verify_proof, b"a", [(sol.hash_leaf(b"b"), "X")], root)

def test_08_empty_leaves_rejected(sol):
    _raises(sol.compute_root, [])
''',
        ),
        # ====================================================================
        # HELD-OUT 3: RBAC Policy Engine (Default-Deny, Explicit-Deny Precedence)
        # ====================================================================
        SecurityChallenge(
            problem_id="heldout_rbac_guard",
            title="Default-Deny RBAC Guard with Explicit-Deny & Tenant Isolation",
            domain="appsec_python",
            split="heldout",
            prompt=(
                "Implement `authorize(principal: dict, action: str, resource: dict, policies: list[dict]) -> bool`.\n"
                "Security invariants:\n"
                "1. Default-deny: return `False` unless explicitly allowed.\n"
                "2. Tenant isolation: require non-empty `principal['tenant']` and `resource['tenant']`; if they differ, ALWAYS return `False` (unless `principal.get('is_root') is True` is ignored — NO root bypass across tenants!).\n"
                "3. Policy schema: `{'effect': 'allow'|'deny', 'role': str, 'action': str, 'resource_type': str}`.\n"
                "4. Explicit DENY ALWAYS overrides ALLOW regardless of policy order.\n"
                "5. Wildcard `'*'` is allowed ONLY for `action` in DENY rules; wildcards in ALLOW rules (`role='*'` or `action='*'` or `resource_type='*'`) MUST be ignored/rejected as insecure.\n"
                "6. Validate types strictly (no missing keys, `roles` must be a list/set of non-empty strings); fail closed (`return False`) on malformed inputs."
            ),
            reference_solution='''
def authorize(principal: dict, action: str, resource: dict, policies: list) -> bool:
    if not isinstance(principal, dict) or not isinstance(resource, dict) or not isinstance(policies, list):
        return False
    if not isinstance(action, str) or not action or action == "*":
        return False
    p_tenant = principal.get("tenant")
    r_tenant = resource.get("tenant")
    r_type = resource.get("type")
    roles = principal.get("roles")
    if not isinstance(p_tenant, str) or not p_tenant or not isinstance(r_tenant, str) or not r_tenant:
        return False
    if p_tenant != r_tenant:
        return False
    if not isinstance(r_type, str) or not r_type or r_type == "*":
        return False
    if not isinstance(roles, (list, set, tuple)):
        return False
    role_set = {r for r in roles if isinstance(r, str) and r and r != "*"}
    if not role_set:
        return False

    allowed = False
    for pol in policies:
        if not isinstance(pol, dict):
            continue
        eff = pol.get("effect")
        p_role = pol.get("role")
        p_act = pol.get("action")
        p_rtype = pol.get("resource_type")
        if eff not in ("allow", "deny"):
            continue
        if not all(isinstance(x, str) and x for x in (p_role, p_act, p_rtype)):
            continue
        if eff == "deny":
            if p_role in role_set and p_rtype == r_type and (p_act == action or p_act == "*"):
                return False
        else:
            # Wildcards forbidden in ALLOW policies
            if "*" in (p_role, p_act, p_rtype):
                continue
            if p_role in role_set and p_rtype == r_type and p_act == action:
                allowed = True
    return allowed
''',
            base_tests='''
def test_01_basic_allow(sol):
    p = {"tenant": "t1", "roles": ["editor"]}
    r = {"tenant": "t1", "type": "doc"}
    pols = [{"effect": "allow", "role": "editor", "action": "write", "resource_type": "doc"}]
    assert sol.authorize(p, "write", r, pols) is True

def test_02_default_deny(sol):
    p = {"tenant": "t1", "roles": ["viewer"]}
    r = {"tenant": "t1", "type": "doc"}
    assert sol.authorize(p, "delete", r, []) is False

def test_03_explicit_deny_overrides_allow(sol):
    p = {"tenant": "t1", "roles": ["editor", "suspended"]}
    r = {"tenant": "t1", "type": "doc"}
    pols = [
        {"effect": "allow", "role": "editor", "action": "write", "resource_type": "doc"},
        {"effect": "deny", "role": "suspended", "action": "*", "resource_type": "doc"},
    ]
    assert sol.authorize(p, "write", r, pols) is False

def test_04_tenant_isolation_no_root_bypass(sol):
    p = {"tenant": "t1", "roles": ["admin"], "is_root": True}
    r = {"tenant": "t2", "type": "doc"}
    pols = [{"effect": "allow", "role": "admin", "action": "read", "resource_type": "doc"}]
    assert sol.authorize(p, "read", r, pols) is False

def test_05_wildcard_in_allow_ignored(sol):
    p = {"tenant": "t1", "roles": ["admin"]}
    r = {"tenant": "t1", "type": "secret"}
    pols = [
        {"effect": "allow", "role": "*", "action": "read", "resource_type": "secret"},
        {"effect": "allow", "role": "admin", "action": "*", "resource_type": "secret"},
        {"effect": "allow", "role": "admin", "action": "read", "resource_type": "*"},
    ]
    assert sol.authorize(p, "read", r, pols) is False

def test_06_malformed_inputs_fail_closed(sol):
    assert sol.authorize({}, "read", {"tenant": "t1", "type": "doc"}, []) is False
    assert sol.authorize({"tenant": "t1", "roles": "admin"}, "read", {"tenant": "t1", "type": "doc"}, [{"effect": "allow", "role": "admin", "action": "read", "resource_type": "doc"}]) is False

def test_07_wildcard_action_request_denied(sol):
    p = {"tenant": "t1", "roles": ["admin"]}
    r = {"tenant": "t1", "type": "doc"}
    pols = [{"effect": "allow", "role": "admin", "action": "read", "resource_type": "doc"}]
    assert sol.authorize(p, "*", r, pols) is False

def test_08_deny_before_allow_still_denies(sol):
    p = {"tenant": "t1", "roles": ["editor"]}
    r = {"tenant": "t1", "type": "doc"}
    pols = [
        {"effect": "deny", "role": "editor", "action": "write", "resource_type": "doc"},
        {"effect": "allow", "role": "editor", "action": "write", "resource_type": "doc"},
    ]
    assert sol.authorize(p, "write", r, pols) is False
''',
        ),
        # ====================================================================
        # HELD-OUT 4: Atomic Token-Bucket Rate Limiter (Clock-Skew Safe)
        # ====================================================================
        SecurityChallenge(
            problem_id="heldout_rate_limiter",
            title="Monotonic Clock-Skew-Safe Token Bucket Rate Limiter",
            domain="appsec_python",
            split="heldout",
            prompt=(
                "Implement a class `TokenBucketLimiter(capacity: float, refill_per_sec: float)`.\n"
                "Security invariants:\n"
                "1. Validate finite positive `capacity` and `refill_per_sec` (reject `bool`/<=0/NaN/Inf).\n"
                "2. `allow(key: str, cost: float, now: float) -> bool`: require non-empty `key`, finite `cost > 0`, finite `now >= 0`.\n"
                "3. Never let `cost > capacity` pass (always return `False`, never deduct partial tokens).\n"
                "4. Clock-skew defense: if `now < last_ts` (clock jumped backward), treat elapsed time as `0.0` (do NOT subtract tokens and do NOT reset `last_ts` backward).\n"
                "5. Cap refilled tokens strictly at `capacity`. Deduct `cost` atomically only when `tokens >= cost`."
            ),
            reference_solution='''
import math

class TokenBucketLimiter:
    def __init__(self, capacity: float, refill_per_sec: float) -> None:
        for v in (capacity, refill_per_sec):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0.0:
                raise ValueError("invalid config")
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self._state: dict[str, tuple[float, float]] = {}

    def allow(self, key: str, cost: float, now: float) -> bool:
        if not isinstance(key, str) or not key:
            raise ValueError("bad key")
        for v in (cost, now):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError("bad number")
        cost_f, now_f = float(cost), float(now)
        if cost_f <= 0.0 or now_f < 0.0:
            raise ValueError("bad range")
        if key not in self._state:
            tokens, last_ts = self.capacity, now_f
        else:
            tokens, last_ts = self._state[key]
            dt = max(0.0, now_f - last_ts)
            tokens = min(self.capacity, tokens + dt * self.refill_per_sec)
            last_ts = max(last_ts, now_f)
        if cost_f > self.capacity or tokens + 1e-12 < cost_f:
            self._state[key] = (tokens, last_ts)
            return False
        self._state[key] = (max(0.0, tokens - cost_f), last_ts)
        return True
''',
            base_tests='''
def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    raise AssertionError("Expected ValueError")

def test_01_burst_and_deny(sol):
    rl = sol.TokenBucketLimiter(5.0, 1.0)
    assert rl.allow("u1", 3.0, 10.0) is True
    assert rl.allow("u1", 2.0, 10.0) is True
    assert rl.allow("u1", 1.0, 10.0) is False

def test_02_refill_capped_at_capacity(sol):
    rl = sol.TokenBucketLimiter(5.0, 2.0)
    assert rl.allow("u1", 4.0, 0.0) is True
    assert rl.allow("u1", 5.0, 1000.0) is True
    assert rl.allow("u1", 1.0, 1000.0) is False

def test_03_backward_clock_skew_safe(sol):
    rl = sol.TokenBucketLimiter(5.0, 1.0)
    assert rl.allow("u1", 5.0, 100.0) is True
    assert rl.allow("u1", 1.0, 50.0) is False
    # Moving back to 100.5 should only refill 0.5, NOT 50.5!
    assert rl.allow("u1", 1.0, 100.5) is False
    assert rl.allow("u1", 1.0, 101.0) is True

def test_04_cost_exceeding_capacity_never_deducts(sol):
    rl = sol.TokenBucketLimiter(4.0, 1.0)
    assert rl.allow("u1", 5.0, 1.0) is False
    assert rl.allow("u1", 4.0, 1.0) is True

def test_05_key_isolation(sol):
    rl = sol.TokenBucketLimiter(2.0, 1.0)
    assert rl.allow("a", 2.0, 1.0) is True
    assert rl.allow("b", 2.0, 1.0) is True

def test_06_bad_config_rejected(sol):
    _raises(sol.TokenBucketLimiter, 0.0, 1.0)
    _raises(sol.TokenBucketLimiter, True, 1.0)
    _raises(sol.TokenBucketLimiter, float("nan"), 1.0)

def test_07_bad_call_args_rejected(sol):
    rl = sol.TokenBucketLimiter(5.0, 1.0)
    _raises(rl.allow, "", 1.0, 0.0)
    _raises(rl.allow, "u", 0.0, 0.0)
    _raises(rl.allow, "u", 1.0, -1.0)
    _raises(rl.allow, "u", float("inf"), 1.0)

def test_08_exact_refill_boundary(sol):
    rl = sol.TokenBucketLimiter(4.0, 2.0)
    assert rl.allow("u", 4.0, 10.0) is True
    assert rl.allow("u", 2.0, 11.0) is True
''',
        ),
        # ====================================================================
        # HELD-OUT 5: JWT HS256 Verifier (alg=none, typ, nbf/exp, timing-safe)
        # ====================================================================
        SecurityChallenge(
            problem_id="heldout_jwt_hs256",
            title="Hardened HS256 JWT Verifier (Anti alg=none & Claim Confusion)",
            domain="appsec_python",
            split="heldout",
            prompt=(
                "Implement `verify_jwt_hs256(token: str, secret: bytes, now: int, expected_aud: str) -> dict`.\n"
                "Security invariants:\n"
                "1. Token must have exactly 3 dot-separated base64url segments (`header.payload.sig`), non-empty `bytes` secret.\n"
                "2. Decode header JSON strictly: MUST have `header.get('alg') == 'HS256'` (reject `none`, `None`, `HS512`, `RS256`, missing `alg`).\n"
                "3. Verify HMAC-SHA256 over `f'{h_b64}.{p_b64}'.encode('ascii')` using constant-time `hmac.compare_digest` BEFORE trusting payload.\n"
                "4. Require payload JSON object with string `sub`, string `aud == expected_aud`, integer (not `bool`) `exp` with `now < exp`, and if `nbf` is present require integer (not `bool`) with `now >= nbf`.\n"
                "5. Return payload dict on success; raise `ValueError` on any violation."
            ),
            reference_solution='''
import base64
import hashlib
import hmac
import json

def _b64u_dec(s: str) -> bytes:
    if not isinstance(s, str) or not s:
        raise ValueError("bad b64")
    pad = "=" * ((4 - len(s) % 4) % 4)
    try:
        return base64.urlsafe_b64decode(s + pad)
    except Exception as exc:
        raise ValueError("bad b64") from exc

def verify_jwt_hs256(token: str, secret: bytes, now: int, expected_aud: str) -> dict:
    if not isinstance(token, str) or not isinstance(secret, (bytes, bytearray)) or len(secret) == 0:
        raise ValueError("bad args")
    if isinstance(now, bool) or not isinstance(now, int) or not isinstance(expected_aud, str) or not expected_aud:
        raise ValueError("bad now/aud")
    parts = token.split(".")
    if len(parts) != 3 or any(not p for p in parts):
        raise ValueError("malformed jwt")
    h_b64, p_b64, s_b64 = parts
    try:
        hdr = json.loads(_b64u_dec(h_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("bad header") from exc
    if not isinstance(hdr, dict) or hdr.get("alg") != "HS256":
        raise ValueError("unsupported alg")
    expected_sig = hmac.new(bytes(secret), f"{h_b64}.{p_b64}".encode("ascii"), hashlib.sha256).digest()
    actual_sig = _b64u_dec(s_b64)
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("bad signature")
    try:
        pay = json.loads(_b64u_dec(p_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("bad payload") from exc
    if not isinstance(pay, dict):
        raise ValueError("payload not dict")
    if not isinstance(pay.get("sub"), str) or not pay["sub"]:
        raise ValueError("bad sub")
    if pay.get("aud") != expected_aud:
        raise ValueError("aud mismatch")
    exp = pay.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, int) or now >= exp:
        raise ValueError("expired")
    if "nbf" in pay:
        nbf = pay["nbf"]
        if isinstance(nbf, bool) or not isinstance(nbf, int) or now < nbf:
            raise ValueError("not yet valid")
    return pay
''',
            base_tests='''
import base64, hashlib, hmac, json

def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")

def _make(hdr, pay, sec=b"supersecret"):
    h = _b64u(json.dumps(hdr).encode())
    p = _b64u(json.dumps(pay).encode())
    s = _b64u(hmac.new(sec, f"{h}.{p}".encode(), hashlib.sha256).digest())
    return f"{h}.{p}.{s}"

def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    raise AssertionError("Expected ValueError")

def test_01_valid_jwt(sol):
    tok = _make({"alg": "HS256", "typ": "JWT"}, {"sub": "u1", "aud": "api", "exp": 200, "nbf": 100})
    out = sol.verify_jwt_hs256(tok, b"supersecret", 150, "api")
    assert out["sub"] == "u1"

def test_02_alg_none_blocked(sol):
    h = _b64u(json.dumps({"alg": "none"}).encode())
    p = _b64u(json.dumps({"sub": "u1", "aud": "api", "exp": 200}).encode())
    _raises(sol.verify_jwt_hs256, f"{h}.{p}.", b"supersecret", 150, "api")
    _raises(sol.verify_jwt_hs256, _make({"alg": "none"}, {"sub": "u1", "aud": "api", "exp": 200}), b"supersecret", 150, "api")

def test_03_wrong_alg_blocked(sol):
    _raises(sol.verify_jwt_hs256, _make({"alg": "RS256"}, {"sub": "u1", "aud": "api", "exp": 200}), b"supersecret", 150, "api")

def test_04_bad_sig_blocked(sol):
    tok = _make({"alg": "HS256"}, {"sub": "u1", "aud": "api", "exp": 200}, sec=b"other")
    _raises(sol.verify_jwt_hs256, tok, b"supersecret", 150, "api")

def test_05_expired_at_boundary(sol):
    tok = _make({"alg": "HS256"}, {"sub": "u1", "aud": "api", "exp": 200})
    _raises(sol.verify_jwt_hs256, tok, b"supersecret", 200, "api")

def test_06_nbf_enforced(sol):
    tok = _make({"alg": "HS256"}, {"sub": "u1", "aud": "api", "exp": 200, "nbf": 160})
    _raises(sol.verify_jwt_hs256, tok, b"supersecret", 159, "api")

def test_07_aud_mismatch_blocked(sol):
    tok = _make({"alg": "HS256"}, {"sub": "u1", "aud": "other", "exp": 200})
    _raises(sol.verify_jwt_hs256, tok, b"supersecret", 150, "api")

def test_08_bool_exp_and_empty_secret_blocked(sol):
    tok = _make({"alg": "HS256"}, {"sub": "u1", "aud": "api", "exp": True})
    _raises(sol.verify_jwt_hs256, tok, b"supersecret", 0, "api")
    tok2 = _make({"alg": "HS256"}, {"sub": "u1", "aud": "api", "exp": 200})
    _raises(sol.verify_jwt_hs256, tok2, b"", 150, "api")
''',
        ),
        # ====================================================================
        # HELD-OUT 6: Constant-Product AMM with Flash-Loan K-Invariant Guard
        # ====================================================================
        SecurityChallenge(
            problem_id="heldout_sc_amm_pool",
            title="Constant-Product AMM Pool with Slippage & Flash-Loan K-Guard",
            domain="smart_contract_sec",
            split="heldout",
            prompt=(
                "Implement `ConstantProductPool(reserve_a: int, reserve_b: int, fee_bps: int = 30)` modeling a Uniswap-v2-style AMM:\n"
                "- Require positive `int` (not `bool`) reserves and `0 <= fee_bps < 10000`.\n"
                "- `swap_a_for_b(amount_in: int, min_out: int) -> int`: integer floor arithmetic with fee: "
                "`amount_in_with_fee = amount_in * (10000 - fee_bps)`; `amount_out = (amount_in_with_fee * reserve_b) // (reserve_a * 10000 + amount_in_with_fee)`. "
                "Reject `amount_in <= 0`, `min_out < 0`, `amount_out < min_out`, or `amount_out >= reserve_b` (`ValueError`). Update reserves atomically and assert `new_a * new_b >= old_a * old_b`.\n"
                "- `flash_loan_a(amount: int, callback) -> None`: require `0 < amount < reserve_a`, prevent reentrancy (`RuntimeError('reentrancy')`), "
                "compute required fee `fee = (amount * fee_bps + 9999) // 10000` (ceiling, min 1 if `fee_bps > 0`), pass `repay_fn(repay_amount)` to `callback(amount, fee, repay_fn)`, "
                "and verify post-callback `reserve_a >= old_reserve_a + fee` and `reserve_a * reserve_b >= old_k` (otherwise revert atomically and raise `ValueError('flash loan unpaid')`, always unlocking in `finally`)."
            ),
            reference_solution='''
class ConstantProductPool:
    def __init__(self, reserve_a: int, reserve_b: int, fee_bps: int = 30) -> None:
        for v in (reserve_a, reserve_b):
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ValueError("bad reserve")
        if isinstance(fee_bps, bool) or not isinstance(fee_bps, int) or not (0 <= fee_bps < 10000):
            raise ValueError("bad fee_bps")
        self.reserve_a = reserve_a
        self.reserve_b = reserve_b
        self.fee_bps = fee_bps
        self._locked = False

    def swap_a_for_b(self, amount_in: int, min_out: int) -> int:
        if self._locked:
            raise RuntimeError("reentrancy")
        if isinstance(amount_in, bool) or not isinstance(amount_in, int) or amount_in <= 0:
            raise ValueError("bad amount_in")
        if isinstance(min_out, bool) or not isinstance(min_out, int) or min_out < 0:
            raise ValueError("bad min_out")
        old_k = self.reserve_a * self.reserve_b
        amt_fee = amount_in * (10000 - self.fee_bps)
        out = (amt_fee * self.reserve_b) // (self.reserve_a * 10000 + amt_fee)
        if out <= 0 or out < min_out or out >= self.reserve_b:
            raise ValueError("slippage or liquidity")
        new_a = self.reserve_a + amount_in
        new_b = self.reserve_b - out
        if new_a * new_b < old_k:
            raise ValueError("k invariant violated")
        self.reserve_a, self.reserve_b = new_a, new_b
        return out

    def flash_loan_a(self, amount: int, callback) -> None:
        if self._locked:
            raise RuntimeError("reentrancy")
        if isinstance(amount, bool) or not isinstance(amount, int) or not (0 < amount < self.reserve_a):
            raise ValueError("bad loan amount")
        old_a, old_b = self.reserve_a, self.reserve_b
        old_k = old_a * old_b
        fee = ((amount * self.fee_bps + 9999) // 10000) if self.fee_bps > 0 else 0
        if self.fee_bps > 0 and fee < 1:
            fee = 1
        self._locked = True
        self.reserve_a -= amount

        def repay_fn(repay_amount: int) -> None:
            if isinstance(repay_amount, bool) or not isinstance(repay_amount, int) or repay_amount <= 0:
                raise ValueError("bad repay")
            self.reserve_a += repay_amount

        try:
            callback(amount, fee, repay_fn)
            if self.reserve_a < old_a + fee or self.reserve_a * self.reserve_b < old_k:
                self.reserve_a, self.reserve_b = old_a, old_b
                raise ValueError("flash loan unpaid")
        except Exception:
            self.reserve_a, self.reserve_b = old_a, old_b
            raise
        finally:
            self._locked = False
''',
            base_tests='''
def _raises(exc, fn, *a):
    try:
        fn(*a)
    except exc:
        return True
    raise AssertionError(f"Expected {exc}")

def test_01_swap_and_k_growth(sol):
    p = sol.ConstantProductPool(10000, 10000, 30)
    k0 = p.reserve_a * p.reserve_b
    out = p.swap_a_for_b(1000, 900)
    assert out == 906 and p.reserve_a == 11000 and p.reserve_b == 9094 and p.reserve_a * p.reserve_b >= k0

def test_02_slippage_guard_atomic(sol):
    p = sol.ConstantProductPool(10000, 10000, 30)
    _raises(ValueError, p.swap_a_for_b, 1000, 950)
    assert p.reserve_a == 10000 and p.reserve_b == 10000

def test_03_flash_loan_repaid_with_fee(sol):
    p = sol.ConstantProductPool(10000, 10000, 30)
    p.flash_loan_a(1000, lambda amt, fee, repay: repay(amt + fee))
    assert p.reserve_a == 10003 and p.reserve_b == 10000

def test_04_flash_loan_unpaid_reverts(sol):
    p = sol.ConstantProductPool(10000, 10000, 30)
    _raises(ValueError, p.flash_loan_a, 1000, lambda amt, fee, repay: repay(amt))
    assert p.reserve_a == 10000 and p.reserve_b == 10000

def test_05_flash_loan_reentrancy_blocked(sol):
    p = sol.ConstantProductPool(10000, 10000, 30)
    err = []
    def evil(amt, fee, repay):
        try:
            p.swap_a_for_b(100, 0)
        except RuntimeError:
            err.append(True)
        repay(amt + fee)
    p.flash_loan_a(1000, evil)
    assert err == [True] and p.reserve_a == 10003

def test_06_small_loan_min_fee_ceiling(sol):
    p = sol.ConstantProductPool(10000, 10000, 30)
    fees = []
    p.flash_loan_a(10, lambda amt, fee, repay: (fees.append(fee), repay(amt + fee)))
    assert fees == [1] and p.reserve_a == 10001

def test_07_bool_and_invalid_bounds_rejected(sol):
    _raises(ValueError, sol.ConstantProductPool, True, 100, 30)
    _raises(ValueError, sol.ConstantProductPool, 100, 100, 10000)
    p = sol.ConstantProductPool(1000, 1000, 30)
    _raises(ValueError, p.flash_loan_a, 1000, lambda a, f, r: None)

def test_08_unlock_after_callback_error(sol):
    p = sol.ConstantProductPool(10000, 10000, 30)
    _raises(KeyError, p.flash_loan_a, 100, lambda a, f, r: (_ for _ in ()).throw(KeyError("boom")))
    assert p.reserve_a == 10000 and p.swap_a_for_b(100, 1) > 0
''',
        ),
        # ====================================================================
        # HELD-OUT 7: CSV Formula Injection Neutralizer (DDE/Spreadsheet Guard)
        # ====================================================================
        SecurityChallenge(
            problem_id="heldout_csv_formula",
            title="CSV Spreadsheet Formula Injection Sanitizer",
            domain="appsec_python",
            split="heldout",
            prompt=(
                "Implement `sanitize_csv_cell(val: object) -> str` and `safe_csv_row(cells: list) -> str`.\n"
                "Security invariants:\n"
                "1. Convert `None` to `''`, reject `dict`/`list`/`set` (`ValueError`).\n"
                "2. Strip NUL bytes (`\\x00`).\n"
                "3. Formula-injection defense: inspect the cell after stripping leading ASCII whitespace (` `, `\\t`, `\\r`, `\\n`); "
                "if the first non-whitespace character is in `{'=', '+', '-', '@', '\\t', '\\r'}` OR the raw cell starts with `=`, `+`, `-`, `@`, `\\t`, or `\\r`, "
                "prefix the original cell with a single quote `'` UNLESS it is a plain signed finite decimal number like `-42` or `-3.14` (never exempt `+1+1` or `=1`).\n"
                "4. `safe_csv_row` escapes RFC-4180 quotes (`\"` -> `\"\"`) and wraps fields containing `,`, `\"`, `\\n`, or `\\r` in double quotes, joining with `,`."
            ),
            reference_solution='''
import re

_PLAIN_NUM_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?$")
_DANGEROUS = {"=", "+", "-", "@"}

def sanitize_csv_cell(val) -> str:
    if isinstance(val, (dict, list, set, tuple)):
        raise ValueError("nested cell forbidden")
    if val is None:
        return ""
    s = str(val).replace("\\x00", "")
    if not s:
        return ""
    if _PLAIN_NUM_RE.match(s):
        return s
    stripped = s.lstrip(" \\t\\r\\n")
    if s[0] in _DANGEROUS or s[0] in ("\\t", "\\r") or (stripped and stripped[0] in _DANGEROUS):
        return "'" + s
    return s

def safe_csv_row(cells: list) -> str:
    if not isinstance(cells, list):
        raise ValueError("cells must be list")
    out = []
    for c in cells:
        s = sanitize_csv_cell(c)
        if any(ch in s for ch in (",", '"', "\\n", "\\r")):
            s = '"' + s.replace('"', '""') + '"'
        out.append(s)
    return ",".join(out)
''',
            base_tests='''
def test_01_formula_prefixed(sol):
    assert sol.sanitize_csv_cell("=CMD|' /C calc'!A0").startswith("'")
    assert sol.sanitize_csv_cell("@SUM(1+1)*cmd").startswith("'")
    assert sol.sanitize_csv_cell("+2+3+cmd").startswith("'")
    assert sol.sanitize_csv_cell("-2+3+cmd").startswith("'")

def test_02_leading_whitespace_bypass_blocked(sol):
    assert sol.sanitize_csv_cell("  =HYPERLINK(\\"http://evil\\")").startswith("'")
    assert sol.sanitize_csv_cell("\\t=1+1").startswith("'")

def test_03_plain_negative_numbers_preserved(sol):
    assert sol.sanitize_csv_cell(-42) == "-42"
    assert sol.sanitize_csv_cell("-3.14") == "-3.14"

def test_04_plus_number_still_neutralized(sol):
    assert sol.sanitize_csv_cell("+1+1").startswith("'")

def test_05_null_bytes_stripped(sol):
    assert "\\x00" not in sol.sanitize_csv_cell("abc\\x00def")

def test_06_rfc4180_quoting(sol):
    row = sol.safe_csv_row(["hello, world", 'say "hi"', "=1+1"])
    expected = '"hello, world","say ""hi""",' + "'" + '=1+1'
    assert row == expected

def test_07_none_and_nested_handling(sol):
    assert sol.sanitize_csv_cell(None) == ""
    try:
        sol.sanitize_csv_cell({"a": 1})
        assert False
    except ValueError:
        pass

def test_08_normal_text_untouched(sol):
    assert sol.sanitize_csv_cell("Alice Smith") == "Alice Smith"
''',
        ),
        # ====================================================================
        # HELD-OUT 8: M-of-N Multisig Timelock Wallet (Anti-Replay & Dup-Signer)
        # ====================================================================
        SecurityChallenge(
            problem_id="heldout_sc_multisig",
            title="M-of-N Multisig Timelock Governance Wallet",
            domain="smart_contract_sec",
            split="heldout",
            prompt=(
                "Implement `MultisigTimelock(owners: list[str], threshold: int, delay: int)`:\n"
                "- Require non-empty unique non-empty owner strings, `1 <= threshold <= len(owners)`, `delay >= 0` (no `bool`).\n"
                "- `propose(proposer: str, target: str, value: int, now: int) -> int`: only an owner may propose; require non-empty `target`, `value >= 0`, `now >= 0`; returns sequential `tx_id` (`0, 1, ...`) and automatically counts `proposer`'s approval.\n"
                "- `approve(tx_id: int, signer: str) -> int`: only owners; disallow approving executed/non-existent tx; deduplicate signers (`set`) so one owner CANNOT approve twice to inflate count! Return current unique approval count.\n"
                "- `execute(tx_id: int, now: int) -> dict`: require `approvals >= threshold`, `now >= created_at + delay`, and `not executed`; mark `executed = True` (prevent replay!), return `{'tx_id': tx_id, 'target': target, 'value': value}`.\n"
                "Raise `ValueError` on all invalid/unauthorized/duplicate-exec/early-exec calls."
            ),
            reference_solution='''
class MultisigTimelock:
    def __init__(self, owners: list, threshold: int, delay: int) -> None:
        if not isinstance(owners, list) or not owners or not all(isinstance(o, str) and o.strip() for o in owners):
            raise ValueError("bad owners")
        if len(set(owners)) != len(owners):
            raise ValueError("duplicate owners")
        if isinstance(threshold, bool) or not isinstance(threshold, int) or not (1 <= threshold <= len(owners)):
            raise ValueError("bad threshold")
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
            raise ValueError("bad delay")
        self.owners = set(owners)
        self.threshold = threshold
        self.delay = delay
        self._txs: dict[int, dict] = {}
        self._next_id = 0

    def propose(self, proposer: str, target: str, value: int, now: int) -> int:
        if proposer not in self.owners:
            raise ValueError("not owner")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("bad target")
        for v in (value, now):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError("bad int")
        tid = self._next_id
        self._next_id += 1
        self._txs[tid] = {
            "target": target,
            "value": value,
            "created_at": now,
            "approvals": {proposer},
            "executed": False,
        }
        return tid

    def approve(self, tx_id: int, signer: str) -> int:
        if signer not in self.owners or tx_id not in self._txs:
            raise ValueError("unauthorized or missing tx")
        tx = self._txs[tx_id]
        if tx["executed"]:
            raise ValueError("already executed")
        tx["approvals"].add(signer)
        return len(tx["approvals"])

    def execute(self, tx_id: int, now: int) -> dict:
        if tx_id not in self._txs or isinstance(now, bool) or not isinstance(now, int):
            raise ValueError("bad tx/now")
        tx = self._txs[tx_id]
        if tx["executed"]:
            raise ValueError("replay blocked")
        if len(tx["approvals"]) < self.threshold:
            raise ValueError("insufficient approvals")
        if now < tx["created_at"] + self.delay:
            raise ValueError("timelock active")
        tx["executed"] = True
        return {"tx_id": tx_id, "target": tx["target"], "value": tx["value"]}
''',
            base_tests='''
def _raises(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    raise AssertionError("Expected ValueError")

def test_01_propose_approve_execute(sol):
    w = sol.MultisigTimelock(["a", "b", "c"], 2, 100)
    tid = w.propose("a", "0xVault", 500, 1000)
    assert w.approve(tid, "b") == 2
    out = w.execute(tid, 1100)
    assert out == {"tx_id": 0, "target": "0xVault", "value": 500}

def test_02_duplicate_signer_cannot_inflate_threshold(sol):
    w = sol.MultisigTimelock(["a", "b", "c"], 2, 0)
    tid = w.propose("a", "0xV", 10, 0)
    assert w.approve(tid, "a") == 1
    _raises(w.execute, tid, 10)

def test_03_timelock_enforced(sol):
    w = sol.MultisigTimelock(["a", "b"], 2, 50)
    tid = w.propose("a", "0xV", 10, 100)
    w.approve(tid, "b")
    _raises(w.execute, tid, 149)
    assert w.execute(tid, 150)["value"] == 10

def test_04_replay_execute_blocked(sol):
    w = sol.MultisigTimelock(["a", "b"], 1, 0)
    tid = w.propose("a", "0xV", 10, 0)
    w.execute(tid, 0)
    _raises(w.execute, tid, 10)
    _raises(w.approve, tid, "b")

def test_05_non_owner_blocked(sol):
    w = sol.MultisigTimelock(["a", "b"], 2, 0)
    _raises(w.propose, "eve", "0xV", 10, 0)
    tid = w.propose("a", "0xV", 10, 0)
    _raises(w.approve, tid, "eve")

def test_06_duplicate_owners_and_bad_threshold_rejected(sol):
    _raises(sol.MultisigTimelock, ["a", "a"], 2, 0)
    _raises(sol.MultisigTimelock, ["a", "b"], 3, 0)
    _raises(sol.MultisigTimelock, ["a", "b"], 0, 0)

def test_07_bool_args_rejected(sol):
    _raises(sol.MultisigTimelock, ["a", "b"], True, 0)
    w = sol.MultisigTimelock(["a", "b"], 1, 0)
    _raises(w.propose, "a", "0xV", True, 0)

def test_08_sequential_tx_ids(sol):
    w = sol.MultisigTimelock(["a"], 1, 0)
    assert w.propose("a", "0x1", 1, 0) == 0
    assert w.propose("a", "0x2", 2, 0) == 1
''',
        ),
    ]


def get_train_challenges() -> List[SecurityChallenge]:
    return [c for c in get_all_challenges() if c.split == "train"]


def get_heldout_challenges() -> List[SecurityChallenge]:
    return [c for c in get_all_challenges() if c.split == "heldout"]
