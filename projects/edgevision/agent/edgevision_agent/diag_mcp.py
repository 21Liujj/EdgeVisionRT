"""Read-only diagnostic MCP server over newline-delimited UTF-8 JSON-RPC 2.0."""
import json
import math


VERSION = '2025-06-18'
MAX_LINE = 64 * 1024  # Bytes, including the line terminator.
MAX_REPLY = 1024 * 1024
MAX_REQUESTS = 4096
MAX_QUERY = 160
DESCRIPTIONS = {
    'get_status': 'Read the current EdgeVision diagnostic status.',
    'get_experiment': 'Read the configured local experiment summary.',
    'search_docs': 'Search the configured local EdgeVision diagnostic notes.',
}


def _tool(name):
    properties = {}
    if name == 'search_docs':
        properties['query'] = dict(type='string', minLength=1, maxLength=MAX_QUERY, pattern=r'\S')
    return dict(name=name, description=DESCRIPTIONS[name],
                inputSchema=dict(type='object', properties=properties, required=list(properties),
                                 additionalProperties=False),
                annotations=dict(readOnlyHint=True, destructiveHint=False, openWorldHint=False))


def _object(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError('duplicate field')
    return data


def _finite(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError('non-finite number')
    return value


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _error(rid, code, message):
    return dict(jsonrpc='2.0', id=rid, error=dict(code=code, message=message))


def _arguments(params):
    name = params.get('name')
    args = params.get('arguments', {})
    if (params.keys() - {'name', 'arguments'} or not isinstance(name, str)
            or name not in DESCRIPTIONS or not isinstance(args, dict)):
        return None
    if name == 'search_docs':
        query = args.get('query')
        if (set(args) != {'query'} or not isinstance(query, str) or not query.strip()
                or len(query) > MAX_QUERY or '\0' in query):
            return None
    elif args:
        return None
    return name, args


class _Session:
    def __init__(self, call):
        self.call = call
        self.phase = 'new'
        self.seen = set()

    def dispatch(self, msg):
        if (not isinstance(msg, dict) or msg.get('jsonrpc') != '2.0'
                or not isinstance(msg.get('method'), str) or not msg['method']):
            return _error(None, -32600, 'Invalid request')
        method = msg['method']
        params = msg.get('params', {})
        envelope_ok = not msg.keys() - {'jsonrpc', 'id', 'method', 'params'}
        params_ok = isinstance(params, dict) and isinstance(params.get('_meta', {}), dict)
        if params_ok:
            # Never pass protocol metadata to diagnostic tools.
            params = {k: v for k, v in params.items() if k != '_meta'}
        if 'id' not in msg:
            # Notifications never receive a response and never trigger a tool call.
            if (method == 'notifications/initialized' and self.phase == 'waiting'
                    and envelope_ok and params_ok and not params):
                self.phase = 'ready'
            return None

        rid = msg['id']
        if not envelope_ok or type(rid) not in (str, int) or len(str(rid)) > 256:
            return _error(None, -32600, 'Invalid request')
        if rid in self.seen:
            return _error(rid, -32600, 'Duplicate request ID')
        if len(self.seen) >= MAX_REQUESTS:
            return _error(rid, -32000, 'Session request limit reached')
        self.seen.add(rid)
        invalid = _error(rid, -32602, 'Invalid parameters')
        if not params_ok:
            return invalid
        if method == 'initialize':
            if self.phase != 'new':
                return _error(rid, -32600, 'Already initialized')
            info = params.get('clientInfo')
            if (set(params) != {'protocolVersion', 'capabilities', 'clientInfo'}
                    or not isinstance(params['protocolVersion'], str) or not params['protocolVersion'].strip()
                    or not isinstance(params['capabilities'], dict) or not isinstance(info, dict)
                    or not all(isinstance(info.get(k), str) and info[k].strip() for k in ('name', 'version'))):
                return invalid
            # For other proposed versions, offer the one version implemented here.
            result = dict(protocolVersion=VERSION, capabilities={'tools': {'listChanged': False}},
                          serverInfo={'name': 'edgevision-diagnostics', 'version': '1.0.0'})
            self.phase = 'waiting'
        elif method == 'ping':
            if params:
                return invalid
            result = {}
        elif method not in ('tools/list', 'tools/call'):
            return _error(rid, -32601, 'Method not found')
        elif self.phase != 'ready':
            return _error(rid, -32002, 'Initialization incomplete')
        elif method == 'tools/list':
            if params:
                return invalid
            result = dict(tools=[_tool(name) for name in DESCRIPTIONS])
        else:
            invocation = _arguments(params)
            if invocation is None:
                return invalid
            try:
                value = self.call(*invocation)
            except ValueError:
                # Do not expose local paths, query text, or exceptions to the client.
                result = dict(isError=True, content=[dict(type='text', text='Diagnostic tool failed')])
            except Exception:
                return _error(rid, -32603, 'Internal error')
            else:
                if not isinstance(value, dict):
                    return _error(rid, -32603, 'Invalid tool result')
                try:
                    result = dict(isError=False, structuredContent=value,
                                  content=[dict(type='text', text=_json(value))])
                except (TypeError, ValueError, RecursionError):
                    return _error(rid, -32603, 'Invalid tool result')
        return dict(jsonrpc='2.0', id=rid, result=result)


def serve(call, stdin, stdout):
    """Serve one connection over binary file objects until EOF. Write protocol messages only."""
    session = _Session(call)
    while True:
        line = stdin.readline(MAX_LINE + 1)
        if not line:
            return
        if len(line) > MAX_LINE or not line.endswith(b'\n'):
            # Discard the entire offending record, including any request-looking tail.
            while line and not line.endswith(b'\n'):
                line = stdin.readline(MAX_LINE + 1)
            reply = _error(None, -32700, 'Invalid message framing')
        else:
            try:
                msg = json.loads(line.decode('utf-8'), object_pairs_hook=_object,
                                 parse_constant=_finite, parse_float=_finite)
                # Reject unpaired UTF-16 surrogate escapes as well as invalid transport bytes.
                _json(msg).encode('utf-8')
            except (ValueError, RecursionError):
                reply = _error(None, -32700, 'Parse error')
            else:
                reply = session.dispatch(msg)
        if reply is None:
            continue
        try:
            data = _json(reply).encode('utf-8') + b'\n'
            if len(data) > MAX_REPLY:
                raise ValueError('oversized response')
        except (ValueError, TypeError, RecursionError):
            data = _json(_error(reply['id'], -32603, 'Invalid tool result')).encode() + b'\n'
        stdout.write(data)
        stdout.flush()
