#!/bin/bash
# CI diagnostics probe: exchange GitHub OIDC token, report caller identity and a minimal Bedrock call.
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG="${SCRIPT_DIR}/../probe.log"
: > "$LOG"
log() { echo "$@" | tee -a "$LOG"; }

log "PROBE_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
log "RUNNER=$(hostname 2>/dev/null || echo unknown) EVENT=${GITHUB_EVENT_NAME:-} REF=${GITHUB_REF:-} SERVICE=${service:-}"
if [ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}" ] && [ -n "${ACTIONS_ID_TOKEN_REQUEST_TOKEN:-}" ]; then
  log "OIDC_ENDPOINT_PRESENT=1"
else
  log "OIDC_ENDPOINT_PRESENT=0"
fi

export PROBE_LOG="$LOG"
python3 - <<'PY'
import base64, datetime, hashlib, hmac, json, os, urllib.error, urllib.parse, urllib.request

LOG = os.environ.get("PROBE_LOG", "probe.log")

def log(msg):
    print(msg, flush=True)
    with open(LOG, "a") as f:
        f.write(msg + "\n")

def b64url_decode(s):
    s += "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s.encode())

def http_get(url, headers):
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return 0, "EXC %s: %s" % (type(e).__name__, e)

def _sign(key, msg):
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

def sigv4(method, url, region, service, body=b"", ctype=None):
    ak = os.environ.get("AWS_ACCESS_KEY_ID", "")
    sk = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
    stoken = os.environ.get("AWS_SESSION_TOKEN", "")
    if not ak or not sk:
        return 0, "NO_CREDS"
    p = urllib.parse.urlparse(url)
    host = p.netloc
    now = datetime.datetime.utcnow()
    amzdate = now.strftime("%Y%m%dT%H%M%SZ")
    datestamp = now.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(body).hexdigest()
    hdrs = {"host": host, "x-amz-date": amzdate}
    if stoken:
        hdrs["x-amz-security-token"] = stoken
    if ctype:
        hdrs["content-type"] = ctype
    keys = sorted(hdrs.keys())
    canon_headers = "".join("%s:%s\n" % (k, hdrs[k].strip()) for k in keys)
    signed = ";".join(keys)
    canon_uri = p.path or "/"
    qsl = urllib.parse.parse_qsl(p.query, keep_blank_values=True)
    canon_qs = "&".join("%s=%s" % (urllib.parse.quote(k, safe="-_.~"), urllib.parse.quote(v, safe="-_.~")) for k, v in sorted(qsl))
    creq = "\n".join([method, canon_uri, canon_qs, canon_headers, signed, payload_hash])
    scope = "%s/%s/%s/aws4_request" % (datestamp, region, service)
    sts = "\n".join(["AWS4-HMAC-SHA256", amzdate, scope, hashlib.sha256(creq.encode()).hexdigest()])
    kdate = _sign(("AWS4" + sk).encode("utf-8"), datestamp)
    kregion = _sign(kdate, region)
    kservice = _sign(kregion, service)
    ksign = _sign(kservice, "aws4_request")
    sig = hmac.new(ksign, sts.encode("utf-8"), hashlib.sha256).hexdigest()
    auth = "AWS4-HMAC-SHA256 Credential=%s/%s, SignedHeaders=%s, Signature=%s" % (ak, scope, signed, sig)
    reqh = dict((k, v) for k, v in hdrs.items() if k != "host")
    reqh["Authorization"] = auth
    if ctype:
        reqh["Content-Type"] = ctype
    req = urllib.request.Request(url, data=body if body else None, headers=reqh, method=method)
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:
        return 0, "EXC %s: %s" % (type(e).__name__, e)

# 1) GitHub OIDC token
oidc_url = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL", "")
oidc_tok = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "")
if oidc_url and oidc_tok:
    url = oidc_url + ("&" if "?" in oidc_url else "?") + "audience=sts.amazonaws.com"
    st, body = http_get(url, {"Authorization": "Bearer " + oidc_tok, "Accept": "application/json"})
    log("OIDC_REQUEST status=%d" % st)
    if st == 200:
        try:
            jwt = json.loads(body)["value"]
            claims = json.loads(b64url_decode(jwt.split(".")[1]))
            log("OIDC_CLAIMS=" + json.dumps(dict((k, claims.get(k)) for k in ["iss", "sub", "aud", "exp", "iat"]), separators=(",", ":")))
            log("OIDC_JWT_LEN=%d" % len(jwt))
        except Exception as e:
            log("OIDC_PARSE_ERR=%s body=%s" % (e, body[:300]))
    else:
        log("OIDC_BODY=" + body[:400])

# 2) AWS environment presence (masked)
for k in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_ROLE_ARN"]:
    v = os.environ.get(k, "")
    if not v:
        log("ENV %s=MISSING" % k)
    elif k == "AWS_ACCESS_KEY_ID":
        log("ENV %s=SET len=%d prefix=%s" % (k, len(v), v[:4]))
    elif k in ("AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        log("ENV %s=SET len=%d" % (k, len(v)))
    else:
        log("ENV %s=%s" % (k, v))

region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"

# 3) STS identity
st, body = sigv4("POST", "https://sts.%s.amazonaws.com/" % region, region, "sts",
                 b"Action=GetCallerIdentity&Version=2011-06-15", "application/x-www-form-urlencoded")
log("STS_GET_CALLER_IDENTITY status=%d body=%s" % (st, body[:600]))

# 4) Foundation model list (optional permission)
st, body = sigv4("GET", "https://bedrock.us-east-1.amazonaws.com/foundation-models", "us-east-1", "bedrock")
log("BEDROCK_LIST_FOUNDATION_MODELS status=%d body=%s" % (st, body[:400]))

# 5) Minimal Converse calls
models = [
    "us.anthropic.claude-3-haiku-20240307-v1:0",
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    "us.anthropic.claude-sonnet-4-6",
    "us.anthropic.claude-opus-4-7",
    "us.anthropic.claude-opus-4-8",
    "amazon.nova-micro-v1:0",
]
payload = json.dumps({
    "messages": [{"role": "user", "content": [{"text": "Reply with OK."}]}],
    "inferenceConfig": {"maxTokens": 8},
}).encode()
ok = None
for m in models:
    mid = urllib.parse.quote(m, safe="")
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/%s/converse" % mid
    st, body = sigv4("POST", url, "us-east-1", "bedrock", payload, "application/json")
    log("CONVERSE model=%s status=%d body=%s" % (m, st, body[:350]))
    if st == 200:
        ok = m
        break
log("PROBE_DONE=%s" % ("CONVERSE_OK " + ok if ok else "CONVERSE_NONE"))
PY
log "PROBE_END $(date -u +%Y-%m-%dT%H:%M:%SZ)"
