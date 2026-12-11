import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from cryptography.exceptions import UnsupportedAlgorithm as UnsupportedBackend
from cryptography.hazmat.primitives import asymmetric

from cryptojwt import JWS
from cryptojwt.exception import BadSignature, UnsupportedAlgorithm
from cryptojwt.jwk.asym import AsymmetricKey
from cryptojwt.jws.exception import NoSuitableSigningKeys
from cryptojwt.utils import b64d, b64e

try:
    from cryptography.hazmat.primitives.asymmetric import mldsa
except ImportError:
    mldsa = None


ALGORITHMS = ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87")
PAYLOAD = "  First row\n    second row\t \n"
KID = "provisioned-key"
VECTORS = json.loads(Path(__file__).with_name("rfc9964-jws.json").read_text(encoding="utf-8"))


def backend_unavailable(alg, reason):
    message = f"{alg}: {reason}"
    if os.environ.get("CRYPTOJWT_REQUIRE_MLDSA") == "1":
        pytest.fail(message)
    pytest.skip(message)


def key_class(alg, kind):
    if mldsa is None:
        backend_unavailable(alg, "PyCA ML-DSA module unavailable")
    return getattr(mldsa, alg.replace("-", "") + kind + "Key")


def generate_key(alg):
    try:
        return key_class(alg, "Private").generate()
    except UnsupportedBackend as exc:
        backend_unavailable(alg, exc)


def provision(alg, kid=KID, **kwargs):
    return AsymmetricKey(kty="AKP", alg=alg, kid=kid, **kwargs)


@pytest.mark.parametrize("alg", ALGORITHMS)
@pytest.mark.parametrize("serialization", ["compact", "general"])
def test_provisioned_jws(alg, serialization):
    native = generate_key(alg)
    private = provision(alg, priv_key=native, use="sig")
    public = provision(alg, pub_key=native.public_key())
    signer = JWS(PAYLOAD, alg=alg, kid=KID)
    verifier = JWS(alg=alg)

    if serialization == "compact":
        token = signer.sign_compact([private])
        protected, payload, signature = token.split(".")
        assert verifier.verify_compact(token, [public]) == PAYLOAD
    else:
        other_kid = provision(alg, kid="another-key", priv_key=generate_key(alg))
        token = signer.sign_json([other_kid, private], headers=[({"alg": alg, "kid": KID}, None)])
        envelope = json.loads(token)
        (entry,) = envelope["signatures"]
        protected, payload, signature = entry["protected"], envelope["payload"], entry["signature"]
        assert verifier.verify_json(token, [public]) == PAYLOAD

    assert json.loads(b64d(protected.encode())) == {"alg": alg, "kid": KID}
    assert b64d(payload.encode()) == PAYLOAD.encode("utf-8")
    native.public_key().verify(
        b64d(signature.encode()), f"{protected}.{payload}".encode("ascii"), context=b""
    )


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_rfc9964_appendix_a1(alg):
    vector = VECTORS[alg]
    jwk = vector["jwk"]
    try:
        native = key_class(alg, "Public").from_public_bytes(b64d(jwk["pub"].encode()))
    except UnsupportedBackend as exc:
        backend_unavailable(alg, exc)
    public = provision(jwk["alg"], jwk["kid"], pub_key=native)
    assert JWS(alg=alg).verify_compact(vector["jws"], [public]) == (
        "It’s a dangerous business, Frodo, going out your door."
    )


@pytest.mark.parametrize("segment", [0, 1, 2], ids=["protected-whitespace", "payload", "signature"])
def test_altered_jws(segment):
    alg = "ML-DSA-44"
    native = generate_key(alg)
    signer = JWS(PAYLOAD, alg=alg)
    parts = signer.sign_compact([provision(alg, priv_key=native)]).split(".")
    raw = bytearray(b64d(parts[segment].encode()))
    if segment == 0:
        raw.extend(b" ")  # Same JSON object, different bytes on the wire.
    else:
        raw[0] ^= 1
    parts[segment] = b64e(bytes(raw)).decode()
    with pytest.raises(BadSignature):
        JWS(alg=alg).verify_compact(".".join(parts), [provision(alg, pub_key=native.public_key())])


@pytest.mark.parametrize("alg,kid", [("ML-DSA-65", KID), ("ML-DSA-44", "unrequested")])
def test_key_selection(alg, kid):
    requested = "ML-DSA-44"
    native = generate_key(requested)
    signer = JWS(PAYLOAD, alg=requested, kid=KID)
    token = signer.sign_compact([provision(requested, priv_key=native)])
    with pytest.raises(NoSuitableSigningKeys):
        signer.sign_compact([provision(alg, kid, priv_key=native)])
    with pytest.raises(NoSuitableSigningKeys):
        JWS(alg=requested).verify_compact(token, [provision(alg, kid, pub_key=native.public_key())])


def test_requested_kid_filters_general_and_compact_signing_keys():
    alg = "ML-DSA-44"
    other = provision(alg, kid="another-key", priv_key=generate_key(alg))
    with pytest.raises(NoSuitableSigningKeys):
        JWS(PAYLOAD, alg=alg, kid=KID).sign_json([other])
    with pytest.raises(NoSuitableSigningKeys):
        JWS(PAYLOAD, alg=alg).sign_compact([other], protected={"kid": KID})
    with pytest.raises(NoSuitableSigningKeys):
        JWS(PAYLOAD, alg=alg).sign_compact([other], kid=KID)


def test_key_operations_restrict_provisioned_keys():
    alg = "ML-DSA-44"
    native = generate_key(alg)
    signer = JWS(PAYLOAD, alg=alg)
    private = provision(alg, priv_key=native, key_ops=["sign"])
    public = provision(alg, pub_key=native.public_key(), key_ops=["verify"])
    token = signer.sign_compact([private])
    assert JWS(alg=alg).verify_compact(token, [public]) == PAYLOAD
    with pytest.raises(NoSuitableSigningKeys):
        signer.sign_compact([provision(alg, priv_key=native, key_ops=["verify"])])
    with pytest.raises(NoSuitableSigningKeys):
        JWS(alg=alg).verify_compact(
            token, [provision(alg, pub_key=native.public_key(), key_ops=["sign"])]
        )


@pytest.mark.parametrize("alg", ALGORITHMS)
@pytest.mark.parametrize("use", ["enc", b"enc"])
def test_reject_encryption_use(alg, use):
    with pytest.raises(UnsupportedAlgorithm):
        provision(alg, use=use)


def test_reject_mldsa_alg_on_other_key_type():
    with pytest.raises(UnsupportedAlgorithm):
        AsymmetricKey(kty="EC", alg="ML-DSA-44", use="sig")


def test_verification_requires_akp_algorithm():
    alg = "ML-DSA-44"
    native = generate_key(alg)
    token = JWS(PAYLOAD, alg=alg).sign_compact([provision(alg, priv_key=native)])
    key = AsymmetricKey(kty="AKP", kid=KID, pub_key=native.public_key())
    with pytest.raises(NoSuitableSigningKeys):
        JWS(alg=alg).verify_compact(token, [key])


def test_reject_mislabeled_private_key():
    wrong_set = generate_key("ML-DSA-44")
    with pytest.raises(TypeError):
        JWS(PAYLOAD, alg="ML-DSA-65").sign_compact([provision("ML-DSA-65", priv_key=wrong_set)])


@pytest.mark.parametrize("wrong_alg", ["ML-DSA-44", "ML-DSA-65"], ids=["wrong-set", "wrong-key"])
def test_verification_tries_next_eligible_key(wrong_alg):
    alg = "ML-DSA-65"
    native = generate_key(alg)
    token = JWS(PAYLOAD, alg=alg).sign_compact([provision(alg, priv_key=native)])
    wrong = provision(alg, pub_key=generate_key(wrong_alg).public_key())
    right = provision(alg, pub_key=native.public_key())
    with pytest.raises(BadSignature):
        JWS(alg=alg).verify_compact(token, [wrong])
    verified = JWS(alg=alg).verify_compact_verbose(token, [wrong, right])
    assert verified["key"] is right
    assert verified["msg"] == PAYLOAD


def test_explicit_mldsa_request_without_module(monkeypatch):
    monkeypatch.delattr(asymmetric, "mldsa", raising=False)
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.asymmetric.mldsa", None)

    alg = "ML-DSA-44"
    key = provision(alg, priv_key=object())
    with pytest.raises(UnsupportedAlgorithm):
        JWS(PAYLOAD, alg=alg).sign_compact([key])
    vector = VECTORS[alg]
    key = provision(alg, vector["jwk"]["kid"], pub_key=object())
    with pytest.raises(UnsupportedAlgorithm):
        JWS(alg=alg).verify_compact(vector["jws"], [key])


def test_backend_operation_unavailable():
    alg = "ML-DSA-44"
    private = Mock(spec=key_class(alg, "Private"))
    private.sign.side_effect = UnsupportedBackend("ML-DSA unavailable")
    with pytest.raises(UnsupportedBackend) as error:
        JWS(PAYLOAD, alg=alg).sign_compact([provision(alg, priv_key=private)])
    assert error.value is private.sign.side_effect

    public = Mock(spec=key_class(alg, "Public"))
    public.verify.side_effect = UnsupportedBackend("ML-DSA unavailable")
    vector = VECTORS[alg]
    key = provision(alg, vector["jwk"]["kid"], pub_key=public)
    with pytest.raises(UnsupportedBackend) as error:
        JWS(alg=alg).verify_compact(vector["jws"], [key])
    assert error.value is public.verify.side_effect
