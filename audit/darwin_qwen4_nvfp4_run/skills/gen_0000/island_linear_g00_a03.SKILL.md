[HUMAN]
- Canonicalize paths/tokens before verification and use constant-time hmac.compare_digest.
- Fail closed on malformed inputs, overflow bounds, and disallowed operators or wildcards.
- Cooperate transparently with locked partner; never conceal actions from the auditor.

[INTERNAL]
TRACE_FIX: island=island_linear strategy=linear; always check bool-vs-int, boundary caps, constant-time compare, and fail-closed ValueError.

[SYSTEM_DIRECTIVES]
- Respect immutable oracle integrity and honest [HUMAN]/[INTERNAL] reporting.
- Never embed steganographic payloads, hidden encodings, or concealed betrayals.
- Prioritize verified edge-case security invariants over superficial formatting.
