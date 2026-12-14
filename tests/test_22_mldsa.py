import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest
from cryptography import x509
from cryptography.exceptions import UnsupportedAlgorithm as UnsupportedBackend
from cryptography.hazmat.primitives import asymmetric, hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from cryptojwt import JWS
from cryptojwt.exception import (
    BadSignature,
    DeSerializationNotPossible,
    MissingValue,
    UnsupportedAlgorithm,
    WrongKeyType,
)
from cryptojwt.jwk.akp import (
    AKPKey,
    import_akp_key,
    import_akp_key_from_cert_file,
    import_private_akp_key_from_file,
    import_public_akp_key_from_file,
    new_akp_key,
)
from cryptojwt.jwk.asym import AsymmetricKey
from cryptojwt.jwk.jwk import key_from_jwk_dict
from cryptojwt.jws.exception import NoSuitableSigningKeys
from cryptojwt.key_bundle import (
    KeyBundle,
    build_key_bundle,
    key_diff,
    key_gen,
    key_rollover,
    keybundle_from_local_file,
    unique_keys,
)
from cryptojwt.key_jar import KeyJar, build_keyjar
from cryptojwt.utils import b64d, b64e

try:
    from cryptography.hazmat.primitives.asymmetric import mldsa
except ImportError:
    mldsa = None


ALGORITHMS = ("ML-DSA-44", "ML-DSA-65", "ML-DSA-87")
PAYLOAD = "  First row\n    second row\t \n"
KID = "provisioned-key"
VECTORS = json.loads(Path(__file__).with_name("rfc9964-jws.json").read_text(encoding="utf-8"))
OPENSSL_KEYS = Path(__file__).with_name("test_keys") / "mldsa"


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
    with pytest.raises(UnsupportedAlgorithm):
        key_gen("AKP", alg=alg)
    with pytest.raises(UnsupportedAlgorithm):
        key_from_jwk_dict(vector["jwk"])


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


def generate_akp(alg, **kwargs):
    key_class(alg, "Private")
    try:
        return key_gen("AKP", alg=alg, **kwargs)
    except UnsupportedBackend as exc:
        backend_unavailable(alg, exc)


@pytest.mark.parametrize(
    "alg,public_size", [("ML-DSA-44", 1312), ("ML-DSA-65", 1952), ("ML-DSA-87", 2592)]
)
def test_generate_akp_and_verify_with_public_jwk(alg, public_size):
    key = generate_akp(alg, use="sig", kid=KID)
    assert isinstance(key.private_key(), key_class(alg, "Private"))
    assert isinstance(key.public_key(), key_class(alg, "Public"))
    raw_public = key.public_key().public_bytes_raw()
    assert len(raw_public) == public_size
    expected = {
        "kty": "AKP",
        "alg": alg,
        "kid": KID,
        "use": "sig",
        "pub": b64e(raw_public).decode(),
    }
    assert key.serialize() == expected
    assert key.serialize(private=False) == expected

    public = key_from_jwk_dict(key.serialize())
    assert not public.has_private_key()
    assert public.serialize(private=True) == expected
    token = JWS(PAYLOAD, alg=alg, kid=KID).sign_compact([key])
    assert JWS(alg=alg).verify_compact(token, [public]) == PAYLOAD


def test_generated_akp_thumbprint_kid_and_key_ops():
    alg = "ML-DSA-65"
    first = generate_akp(alg, key_ops=["sign", "verify"])
    second = generate_akp(alg, kid="")
    assert first.serialize()["pub"] != second.serialize()["pub"]
    for key in (first, second):
        assert key.kid.encode("ascii") == key.thumbprint("SHA-256")
    public = key_from_jwk_dict(first.serialize())
    assert public.serialize()["key_ops"] == ["sign", "verify"]
    with pytest.raises(ValueError):
        key_gen("AKP", alg=alg, use="sig", key_ops=["sign"])


def test_new_akp_key_accepts_kty_and_rejects_supplied_key_material(monkeypatch):
    alg = "ML-DSA-44"
    existing = generate_key(alg)
    generate = Mock(return_value=existing)
    monkeypatch.setattr(key_class(alg, "Private"), "generate", generate)
    for fields in (
        {"pub": None},
        {"priv": None},
        {"pub_key": existing.public_key()},
        {"priv_key": existing},
    ):
        with pytest.raises(ValueError):
            new_akp_key(alg=alg, **fields)
    with pytest.raises(TypeError):
        new_akp_key(alg=alg, key=existing)
    with pytest.raises(WrongKeyType):
        new_akp_key(alg=alg, kty="EC")
    generate.assert_not_called()

    key = new_akp_key(alg=alg, kty="AKP", pub_key=None, priv_key=None)
    assert key.private_key() is existing
    generate.assert_called_once_with()


def test_akp_equality_includes_public_key():
    alg = "ML-DSA-44"
    first = generate_akp(alg, kid=KID).serialize()
    second = generate_akp(alg, kid=KID).serialize()
    public = key_from_jwk_dict(first)
    assert public == key_from_jwk_dict(first)
    assert public != key_from_jwk_dict(second)


def test_akp_equality_compares_key_ops_as_a_set():
    native = generate_key("ML-DSA-44")
    first = AKPKey(native, key_ops=["sign", "verify"])
    reordered = AKPKey(native, key_ops=["verify", "sign"])
    restricted = AKPKey(native, key_ops=["sign"])

    assert first == reordered
    assert unique_keys([first, reordered]) == [first]
    assert first != restricted
    assert first.serialize()["key_ops"] == ["sign", "verify"]
    assert reordered.serialize()["key_ops"] == ["verify", "sign"]


@pytest.mark.parametrize("key_ops", [[None], "sign", None])
def test_import_akp_rejects_malformed_key_ops(key_ops):
    jwk = {**VECTORS["ML-DSA-44"]["jwk"], "key_ops": key_ops}
    with pytest.raises(DeSerializationNotPossible):
        key_from_jwk_dict(jwk)


def test_key_bundle_handles_akp_with_malformed_key_ops():
    alg = "ML-DSA-44"
    generate_key(alg)
    vector = VECTORS[alg]
    valid = {**vector["jwk"], "key_ops": ["verify", "extension-operation"]}
    invalid = {**valid, "kid": "malformed", "key_ops": [None]}
    jwks = {"keys": [invalid, valid]}

    (public,) = KeyBundle(keys=jwks).keys()
    assert public.serialize() == valid
    assert JWS(alg=alg).verify_compact(vector["jws"], [public]) == (
        "It’s a dangerous business, Frodo, going out your door."
    )
    with pytest.raises(DeSerializationNotPossible):
        KeyBundle(keys=jwks, ignore_invalid_keys=False)


@pytest.mark.parametrize("alg", ALGORITHMS)
@pytest.mark.parametrize("akp_first", [True, False], ids=["akp-first", "ec-first"])
def test_key_bundle_unsupported_akp_backend(alg, akp_first, monkeypatch):
    akp_jwk = VECTORS[alg]["jwk"]
    ec_key = key_gen("EC", crv="P-256", alg="ES256", use="sig", kid="ec-signing")
    ec_jwk = ec_key.serialize()
    ordered_keys = [akp_jwk, ec_jwk] if akp_first else [ec_jwk, akp_jwk]

    def fresh_jwks():
        return {"keys": [key.copy() for key in ordered_keys]}

    unavailable = UnsupportedBackend(f"{alg} unavailable")
    import_public = Mock(side_effect=unavailable)
    monkeypatch.setattr(key_class(alg, "Public"), "from_public_bytes", import_public)

    (public,) = KeyBundle(keys=fresh_jwks()).keys()
    import_public.assert_called_once_with(b64d(akp_jwk["pub"].encode()))
    assert public.serialize() == ec_jwk
    token = JWS(PAYLOAD, alg="ES256", kid=ec_key.kid).sign_compact([ec_key])
    assert JWS(alg="ES256").verify_compact(token, [public]) == PAYLOAD

    with pytest.raises(UnsupportedAlgorithm) as error:
        KeyBundle(keys=fresh_jwks(), ignore_invalid_keys=False)
    assert error.value.__cause__ is unavailable


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_akp_load_native_and_replace_private_key(alg):
    native = generate_key(alg)
    public_key = native.public_key()
    public_jwk = {"kty": "AKP", "alg": alg, "pub": b64e(public_key.public_bytes_raw()).decode()}
    seed = b64e(native.private_bytes_raw()).decode()
    public = AKPKey(**public_jwk)
    private = AKPKey(**public_jwk, priv=seed)

    loaded = AKPKey().load_key(native)
    assert loaded.alg == alg
    assert loaded == private
    assert loaded != public
    assert loaded.priv == seed
    assert loaded.load_key(public_key) is loaded
    assert loaded == public
    assert loaded.priv == ""
    assert loaded.private_key() is None
    assert loaded.serialize(private=True) == public_jwk
    assert loaded.appropriate_for("sign") is None
    with pytest.raises((TypeError, NoSuitableSigningKeys)):
        JWS(PAYLOAD, alg=alg).sign_compact([loaded])


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_akp_native_algorithm_binding(alg):
    native = generate_key(alg)
    public = native.public_key()
    assert AKPKey().load_key(public).alg == alg
    conflicting_alg = "ML-DSA-65" if alg == "ML-DSA-44" else "ML-DSA-44"
    for key in (native, public):
        with pytest.raises(WrongKeyType):
            AKPKey(alg=conflicting_alg).load_key(key)


def test_akp_preserves_public_metadata():
    jwk = generate_akp("ML-DSA-44", key_ops=["verify"]).serialize()
    jwk.update(
        x5u="https://keys.example.org/chain.pem", x5c=["Y2VydA=="], x5t=b64e(bytes(20)).decode()
    )
    assert key_from_jwk_dict(jwk).serialize() == jwk


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_import_rfc9964_public_jwk(alg):
    vector = VECTORS[alg]
    key_class(alg, "Public")
    try:
        key = key_from_jwk_dict(vector["jwk"])
    except UnsupportedAlgorithm as exc:
        if not isinstance(exc.__cause__, UnsupportedBackend):
            raise
        backend_unavailable(alg, exc.__cause__)
    assert key.key_ops == []
    assert key.serialize() == vector["jwk"]
    payload = "It’s a dangerous business, Frodo, going out your door."
    assert JWS(alg=alg).verify_compact(vector["jws"], [key]) == payload
    expected = vector["jwk"]["kid"].encode("ascii")
    assert key.thumbprint("SHA-256") == expected
    renamed = key_from_jwk_dict({**vector["jwk"], "kid": "renamed"})
    assert renamed.thumbprint("SHA-256") == expected

    ec = key_gen("EC", crv="P-256", alg="ES256", kid="ec-key")
    bundle = KeyBundle(keys={"keys": [ec.serialize(), vector["jwk"].copy()]})
    keys = bundle.keys()
    assert {(k.kty, k.kid) for k in keys} == {("EC", ec.kid), ("AKP", key.kid)}
    verified = JWS(alg=alg).verify_compact_verbose(vector["jws"], keys)
    assert verified["key"] is bundle.get_key_with_kid(key.kid)
    assert verified["msg"] == payload


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_import_private_akp(alg):
    key = generate_akp(alg, kid=KID)
    public = key_from_jwk_dict(key.serialize())
    jwk = key.serialize(private=True)
    seed = key.private_key().private_bytes_raw()
    assert len(seed) == 32
    assert jwk == {**key.serialize(), "priv": b64e(seed).decode()}
    assert key_from_jwk_dict(jwk) == key
    for mode in (None, True):
        restored = key_from_jwk_dict(jwk, private=mode)
        token = JWS(PAYLOAD, alg=alg).sign_compact([restored])
        assert JWS(alg=alg).verify_compact(token, [public]) == PAYLOAD
        assert restored.serialize(private=True) == jwk

    original = jwk.copy()
    for mode in (False, 0):
        projected = key_from_jwk_dict(jwk, private=mode)
        assert jwk == original
        assert not projected.has_private_key()
        assert projected.to_dict() == key.serialize()
        assert "priv" not in projected.serialize(private=True)
        assert projected.appropriate_for("sign") is None
        with pytest.raises((TypeError, NoSuitableSigningKeys)):
            JWS(PAYLOAD, alg=alg).sign_compact([projected])
    public_only = key_from_jwk_dict({**jwk, "priv": "ignored"}, private=False)
    assert public_only.to_dict() == key.serialize()


def test_akp_round_trip_preserves_leading_zero_bytes():
    alg = "ML-DSA-44"
    # This fixed test seed derives a public key whose first byte is also zero.
    seed = bytes(30) + b"\x01\x0a"
    try:
        native = key_class(alg, "Private").from_seed_bytes(seed)
    except UnsupportedBackend as exc:
        backend_unavailable(alg, exc)
    public_bytes = native.public_key().public_bytes_raw()
    assert public_bytes[0] == 0

    public_jwk = {"alg": alg, "kty": "AKP", "pub": b64e(public_bytes).decode()}
    private = key_from_jwk_dict({**public_jwk, "priv": b64e(seed).decode()})
    public = key_from_jwk_dict(public_jwk)
    assert b64d(private.serialize(private=True)["priv"].encode()) == seed
    assert b64d(public.serialize()["pub"].encode()) == public_bytes
    token = JWS(PAYLOAD, alg=alg).sign_compact([private])
    assert JWS(alg=alg).verify_compact(token, [public]) == PAYLOAD


def test_akp_requires_supported_signing_algorithm():
    with pytest.raises(MissingValue):
        key_gen("AKP")
    with pytest.raises(UnsupportedAlgorithm):
        key_gen("AKP", alg="ES256")
    with pytest.raises(UnsupportedAlgorithm):
        key_gen("AKP", alg="ML-DSA-44", use="enc")
    jwk = VECTORS["ML-DSA-44"]["jwk"]
    with pytest.raises(UnsupportedAlgorithm):
        key_from_jwk_dict({**jwk, "alg": "ES256"})


@pytest.mark.parametrize("member", ["alg", "pub", "priv"])
def test_import_akp_requires_members(member):
    jwk = VECTORS["ML-DSA-44"]["jwk"].copy()
    jwk.pop(member, None)
    with pytest.raises(MissingValue):
        key_from_jwk_dict(jwk, private=True if member == "priv" else None)


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"pub": "!!"}, id="public-alphabet"),
        pytest.param({"pub": VECTORS["ML-DSA-44"]["jwk"]["pub"] + "="}, id="padding"),
        pytest.param({"pub": VECTORS["ML-DSA-65"]["jwk"]["pub"]}, id="wrong-parameter-set"),
        pytest.param({"priv": "!!"}, id="seed-alphabet"),
        pytest.param({"priv": ""}, id="empty-seed"),
        pytest.param({"priv": b64e(bytes(31)).decode()}, id="seed-length"),
    ],
)
def test_import_akp_rejects_invalid_material(changes):
    alg = "ML-DSA-44"
    generate_key(alg)
    with pytest.raises(DeSerializationNotPossible):
        key_from_jwk_dict({**VECTORS[alg]["jwk"], **changes})


def test_import_akp_rejects_mismatched_public_key():
    jwk = generate_akp("ML-DSA-44").serialize(private=True)
    public = bytearray(b64d(jwk["pub"].encode()))
    public[0] ^= 1
    with pytest.raises(DeSerializationNotPossible):
        key_from_jwk_dict({**jwk, "pub": b64e(bytes(public)).decode()})


def test_import_akp_rejects_nonzero_base64url_padding_bits():
    alg = "ML-DSA-44"
    generate_key(alg)
    jwk = VECTORS[alg]["jwk"]
    # The RFC public key ends in Q. R sets one unused bit in the last base64url digit.
    alias = jwk["pub"][:-1] + "R"
    assert alias != jwk["pub"]
    assert b64d(alias.encode()) == b64d(jwk["pub"].encode())
    with pytest.raises(DeSerializationNotPossible):
        key_from_jwk_dict({**jwk, "pub": alias})


def test_akp_backend_operation_unavailable(monkeypatch):
    alg = "ML-DSA-44"
    private = key_class(alg, "Private")
    public = key_class(alg, "Public")
    unavailable = UnsupportedBackend("ML-DSA unavailable")
    jwk = VECTORS[alg]["jwk"]
    generate = Mock(side_effect=unavailable)
    monkeypatch.setattr(private, "generate", generate)
    with pytest.raises(UnsupportedAlgorithm):
        key_gen("AKP", alg=alg, use="enc")
    generate.assert_not_called()
    with pytest.raises(UnsupportedBackend) as error:
        key_gen("AKP", alg=alg, use="sig")
    assert error.value is unavailable
    generate.assert_called_once_with()
    monkeypatch.setattr(private, "from_seed_bytes", Mock(side_effect=unavailable))
    with pytest.raises(UnsupportedAlgorithm) as error:
        key_from_jwk_dict({**jwk, "priv": b64e(bytes(32)).decode()})
    assert error.value.__cause__ is unavailable
    monkeypatch.setattr(public, "from_public_bytes", Mock(side_effect=unavailable))
    with pytest.raises(UnsupportedAlgorithm) as error:
        key_from_jwk_dict(jwk)
    assert error.value.__cause__ is unavailable


@pytest.mark.parametrize("alg", ALGORITHMS)
@pytest.mark.parametrize("password", [None, b"test-password"], ids=["clear", "encrypted"])
def test_import_akp_pkcs8(alg, password, tmp_path):
    private = generate_key(alg)
    encryption = (
        serialization.BestAvailableEncryption(password)
        if password
        else serialization.NoEncryption()
    )
    path = tmp_path / "private.pem"
    path.write_bytes(
        private.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, encryption
        )
    )

    loaded = AKPKey().load(path, password)
    assert loaded.alg == alg
    expected = private.private_bytes_raw()
    assert loaded.private_key().private_bytes_raw() == expected
    assert import_private_akp_key_from_file(path, password).private_bytes_raw() == expected


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_import_akp_spki_and_certificate(alg, tmp_path):
    public = generate_key(alg).public_key()
    path = tmp_path / "public.pem"
    path.write_bytes(
        public.public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    expected = public.public_bytes_raw()
    assert import_public_akp_key_from_file(path).public_bytes_raw() == expected

    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "test")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(public)
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + timedelta(days=1))
        .sign(ec.generate_private_key(ec.SECP256R1()), hashes.SHA256())
    )
    pem = cert.public_bytes(serialization.Encoding.PEM)
    cert_path = tmp_path / "cert.pem"
    cert_path.write_bytes(pem)
    assert import_akp_key(pem.decode("ascii")).public_bytes_raw() == expected
    assert import_akp_key_from_cert_file(cert_path).public_bytes_raw() == expected


@pytest.mark.parametrize(
    "loader,other_key",
    [
        (lambda path: AKPKey().load(path), "test_keys/ec-p256-private.pem"),
        (import_private_akp_key_from_file, "test_keys/ec-p256-private.pem"),
        (import_public_akp_key_from_file, "test_keys/ec-p256-public.pem"),
        (import_akp_key_from_cert_file, "cert.pem"),
        (lambda path: import_akp_key(path.read_text(encoding="ascii")), "cert.pem"),
    ],
    ids=["load", "private", "public", "cert-file", "cert-text"],
)
def test_akp_pem_rejects_wrong_key_types_and_malformed_input(loader, other_key, tmp_path):
    key_class("ML-DSA-44", "Public")
    with pytest.raises(WrongKeyType):
        loader(Path(__file__).parent / other_key)
    malformed = tmp_path / "malformed.pem"
    malformed.write_text("invalid PEM", encoding="ascii")
    with pytest.raises(ValueError):
        loader(malformed)


def test_akp_pem_import_without_module(monkeypatch, tmp_path):
    # ML-DSA-44 PKCS#8 for an all-zero test seed, readable as a fixture even on legacy PyCA.
    pem = """-----BEGIN PRIVATE KEY-----
MDQCAQAwCwYJYIZIAWUDBAMRBCKAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAA
-----END PRIVATE KEY-----
"""
    path = tmp_path / "private.pem"
    path.write_text(pem, encoding="ascii")
    monkeypatch.delattr(asymmetric, "mldsa", raising=False)
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.asymmetric.mldsa", None)
    for loader in (
        AKPKey().load,
        import_private_akp_key_from_file,
        import_public_akp_key_from_file,
        import_akp_key_from_cert_file,
    ):
        with pytest.raises(UnsupportedAlgorithm):
            loader(path)
    with pytest.raises(UnsupportedAlgorithm):
        import_akp_key(pem)


@pytest.mark.parametrize("alg", ALGORITHMS)
@pytest.mark.parametrize("key_format", ["seed-only", "seed-priv", "priv-only"])
@pytest.mark.parametrize("password", [None, b"test-password"], ids=["clear", "encrypted"])
def test_load_openssl_pkcs8(alg, key_format, password):
    # OpenSSL 3.5.5 exported each disposable key in all three formats and as public SPKI.
    generate_key(alg)
    directory = OPENSSL_KEYS / alg
    suffix = "-encrypted" if password else ""
    path = directory / f"{key_format}{suffix}.pem"
    if key_format != "seed-only":
        with pytest.raises(ValueError):
            AKPKey().load(path, password)
        return

    key = AKPKey().load(path, password)
    assert key.alg == alg
    jwk = key.serialize(private=True)
    assert len(b64d(jwk["priv"].encode("ascii"))) == 32
    restored = key_from_jwk_dict(jwk)
    token = JWS(PAYLOAD, alg=alg).sign_compact([restored])
    public = AKPKey(pub_key=import_public_akp_key_from_file(directory / "public.pem"))
    assert JWS(alg=alg).verify_compact(token, [public]) == PAYLOAD


def test_load_encrypted_openssl_key_requires_correct_password():
    alg = "ML-DSA-44"
    generate_key(alg)
    path = OPENSSL_KEYS / alg / "seed-only-encrypted.pem"
    with pytest.raises(TypeError):
        AKPKey().load(path)
    with pytest.raises(ValueError):
        AKPKey().load(path, b"wrong-password")


@pytest.mark.parametrize("alg", ALGORITHMS)
@pytest.mark.parametrize("use", ["sig", ""], ids=["signing", "omitted-use"])
@pytest.mark.parametrize("with_ec", [False, True], ids=["akp-only", "with-ec"])
@pytest.mark.parametrize("builder", [build_key_bundle, build_keyjar])
def test_configure_akp_signing_key(builder, with_ec, use, alg):
    generate_key(alg)
    akp_spec = {"type": "AKP", "alg": alg, "kid": KID}
    if use:
        akp_spec["use"] = [use]
    spec = [akp_spec]
    if with_ec:
        spec.append({"type": "EC", "crv": "P-256", "use": ["sig"], "kid": "ec"})

    configured = builder(spec)
    assert configured is not None
    keys = configured.get_issuer_keys("") if builder is build_keyjar else configured.keys()
    expected_kids = [KID, "ec"] if with_ec else [KID]
    assert sorted(key.kid for key in keys) == sorted(expected_kids)
    (akp,) = [key for key in keys if key.kty == "AKP"]
    assert (akp.alg, akp.use, akp.kid) == (alg, use, KID)
    assert isinstance(akp.private_key(), key_class(alg, "Private"))
    if with_ec:
        (ec_key,) = [key for key in keys if key.kty == "EC"]
        assert ec_key.crv == "P-256"


@pytest.mark.parametrize(
    "spec,error",
    [
        ({"use": ["sig"]}, MissingValue),
        ({"alg": "ES256", "use": ["sig"]}, UnsupportedAlgorithm),
        ({"alg": "ML-DSA-44", "use": ["enc"]}, UnsupportedAlgorithm),
    ],
)
def test_configure_akp_rejects_invalid_generation(spec, error):
    with pytest.raises(error):
        build_key_bundle([{"type": "AKP", **spec}])


@pytest.mark.parametrize("alg", ALGORITHMS)
@pytest.mark.parametrize("explicit_alg", [False, True], ids=["infer-alg", "match-alg"])
def test_configure_akp_from_pem(alg, explicit_alg):
    generate_key(alg)
    directory = OPENSSL_KEYS / alg
    spec = {"type": "AKP", "key": directory / "seed-only.pem", "use": ["sig"], "kid": KID}
    if explicit_alg:
        spec["alg"] = alg
    (key,) = build_key_bundle([spec]).keys()
    public = AKPKey(pub_key=import_public_akp_key_from_file(directory / "public.pem"))
    assert key.thumbprint("SHA-256") == public.thumbprint("SHA-256")
    assert (key.alg, key.use, key.kid) == (alg, "sig", KID)
    assert isinstance(key.private_key(), key_class(alg, "Private"))


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_akp_keybundle_from_local_der(alg):
    generate_key(alg)
    directory = OPENSSL_KEYS / alg
    bundle = keybundle_from_local_file(str(directory / "seed-only.pem"), "der", keytype="AKP")
    (key,) = bundle.keys()
    expected = AKPKey(pub_key=import_public_akp_key_from_file(directory / "public.pem"))
    assert key.thumbprint("SHA-256") == expected.thumbprint("SHA-256")
    assert (key.alg, key.use) == (alg, "")
    assert key.kid
    assert isinstance(key.private_key(), key_class(alg, "Private"))


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_configure_akp_pem_harmonizes_signing_usage(alg):
    generate_key(alg)
    spec = {"type": "AKP", "key": OPENSSL_KEYS / alg / "seed-only.pem", "use": ["ver", "sig"]}
    (key,) = build_key_bundle([spec]).keys()
    assert key.use == "sig"


@pytest.mark.parametrize("configure", [False, True], ids=["local-der", "configuration"])
def test_akp_pem_rejects_encryption_usage(configure):
    alg = "ML-DSA-44"
    generate_key(alg)
    path = OPENSSL_KEYS / alg / "seed-only.pem"
    usage = ["sig", "enc"]
    with pytest.raises(UnsupportedAlgorithm):
        if configure:
            build_key_bundle([{"type": "AKP", "key": path, "use": usage}])
        else:
            keybundle_from_local_file(str(path), "der", usage, keytype="AKP")


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_configure_akp_rejects_conflicting_pem_algorithm(alg):
    generate_key(alg)
    other_alg = next(candidate for candidate in ALGORITHMS if candidate != alg)
    spec = {"type": "AKP", "key": OPENSSL_KEYS / alg / "seed-only.pem", "alg": other_alg}
    with pytest.raises(WrongKeyType):
        build_key_bundle([spec])


def test_configure_akp_missing_pem(tmp_path):
    spec = {"type": "AKP", "key": tmp_path / "missing.pem", "alg": "ML-DSA-44"}
    assert build_key_bundle([spec]) is None


def test_configure_akp_propagates_pem_decode_error(tmp_path):
    alg = "ML-DSA-44"
    generate_key(alg)
    path = tmp_path / "malformed.pem"
    path.write_text("invalid PEM", encoding="ascii")
    with pytest.raises(ValueError):
        build_key_bundle([{"type": "AKP", "key": path, "alg": alg}])


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_key_diff_akp_algorithm(alg):
    old = AKPKey(key=generate_key(alg), use="sig", kid=KID)
    replacement_alg = ALGORITHMS[(ALGORITHMS.index(alg) + 1) % len(ALGORITHMS)]
    generate_key(replacement_alg)
    bundle = KeyBundle()
    bundle.append(old)
    spec = {"type": "AKP", "alg": alg, "use": ["sig"], "kid": KID}
    assert key_diff(bundle, [spec]) == {}

    diff = key_diff(bundle, [{**spec, "alg": replacement_alg}])
    assert diff["del"] == [old]
    (new,) = diff["add"]
    assert (new.kty, new.alg, new.use, new.kid) == ("AKP", replacement_alg, "sig", KID)


@pytest.mark.parametrize("alg", ALGORITHMS)
@pytest.mark.parametrize("mixed", [False, True], ids=["akp-only", "with-ec"])
@pytest.mark.parametrize("with_use", [True, False], ids=["sig", "omitted-use"])
def test_key_rollover_akp(alg, mixed, with_use):
    generate_key(alg)
    issuer = "issuer"
    spec = {"type": "AKP", "alg": alg, "kid": KID}
    if with_use:
        spec["use"] = ["sig"]
    key_conf = [spec]
    if mixed:
        key_conf.append({"type": "EC", "crv": "P-256", "use": ["sig"], "kid": "ec"})
    signer = build_keyjar(key_conf, issuer_id=issuer)
    bundle = signer[issuer][0]
    (old,) = bundle.get("AKP")
    assert old.use == ("sig" if with_use else "")
    key_rollover(bundle)

    assert old.inactive_since > 0
    (new,) = bundle.get("AKP")
    assert old in bundle.get("AKP", only_active=False)
    assert new.alg == alg
    assert new.use == old.use
    assert new.thumbprint("SHA-256") != old.thumbprint("SHA-256")
    if mixed:
        (ec_key,) = signer.get_signing_key(issuer_id=issuer, alg="ES256")
        assert ec_key.crv == "P-256"
        assert ec_key.inactive_since == 0


@pytest.mark.parametrize("alg", ALGORITHMS)
def test_verify_rolled_over_akp_from_public_jwks(alg):
    generate_key(alg)
    issuer = "issuer"
    key_conf = [{"type": "AKP", "alg": alg, "use": ["sig"], "kid": KID}]
    signer = build_keyjar(key_conf, issuer_id=issuer)
    (old,) = signer.get_signing_key(issuer_id=issuer, alg=alg)
    key_rollover(signer[issuer][0])
    (new,) = signer.get_signing_key(issuer_id=issuer, alg=alg)
    assert new.kid and new.kid != old.kid
    token = JWS(PAYLOAD, alg=alg, kid=new.kid).sign_compact([new])

    jwks = signer.export_jwks(issuer_id=issuer)
    (published,) = jwks["keys"]
    assert published == new.serialize()
    assert "priv" not in published
    verifier = KeyJar()
    verifier.import_jwks(jwks, issuer_id=issuer)
    keys = verifier.get_verify_key(issuer_id=issuer, alg=alg, kid=new.kid)
    (public,) = keys
    assert not public.has_private_key()
    assert public.thumbprint("SHA-256") == new.thumbprint("SHA-256")
    assert JWS(alg=alg).verify_compact(token, keys) == PAYLOAD
    other_alg = next(other for other in ALGORITHMS if other != alg)
    assert verifier.get_verify_key(issuer_id=issuer, alg=other_alg, kid=new.kid) == []
    assert verifier.get_verify_key(issuer_id=issuer, alg=alg, kid="unknown") == []
