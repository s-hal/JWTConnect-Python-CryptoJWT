"""RFC 9964 Algorithm Key Pair JWKs for ML-DSA."""

from functools import cached_property

from cryptography.exceptions import UnsupportedAlgorithm as UnsupportedBackend

from ..exception import (
    BadSyntax,
    DeSerializationNotPossible,
    MissingValue,
    SerializationNotPossible,
    UnsupportedAlgorithm,
    WrongKeyType,
)
from ..jws.mldsa import MLDSA_KEY_TYPES, get_mldsa_key_types, get_mldsa_module
from ..utils import b64d, b64e
from .asym import AsymmetricKey
from .x509 import (
    import_private_key_from_pem_file,
    import_public_key_from_cert_file,
    import_public_key_from_pem_data,
    import_public_key_from_pem_file,
)

_ABSENT = object()


def _decode_member(value, name):
    if not isinstance(value, str):
        raise DeSerializationNotPossible(f"AKP {name} must be a base64url string")
    try:
        encoded = value.encode("ascii")
        raw = b64d(encoded)
    except (BadSyntax, ValueError):
        raise DeSerializationNotPossible(f"Invalid base64url in AKP {name}") from None
    if b64e(raw) != encoded:
        raise DeSerializationNotPossible(f"AKP {name} must use unpadded canonical base64url")
    return raw


def _native_algorithm(key, alg="", *, private=None):
    """Match the native type, optionally requiring a public or private key."""
    for candidate in (alg,) if alg else MLDSA_KEY_TYPES:
        private_type, public_type = get_mldsa_key_types(candidate)
        if private is not False and isinstance(key, private_type):
            return candidate
        if private is not True and isinstance(key, public_type):
            return candidate
    raise WrongKeyType(f"Unexpected native key type for {alg or 'ML-DSA'}")


class AKPKey(AsymmetricKey):
    """An ML-DSA key, constructible from native keys or AKP JWK members."""

    required = ["alg", "kty", "pub"]
    public_members = AsymmetricKey.public_members + ["pub"]
    members = public_members + ["priv"]

    def __init__(
        self,
        key=None,
        *,
        kty=_ABSENT,
        alg="",
        pub=_ABSENT,
        priv=_ABSENT,
        pub_key=None,
        priv_key=None,
        **metadata,
    ):
        if kty is not _ABSENT and kty != "AKP":
            raise WrongKeyType("Expected kty=AKP")
        key_ops = metadata.get("key_ops", [])
        if not isinstance(key_ops, list) or not all(isinstance(op, str) for op in key_ops):
            raise DeSerializationNotPossible("AKP key_ops must be an array of strings")
        super().__init__(kty="AKP", alg=alg, **metadata)
        if self.use not in ("", "sig"):
            raise UnsupportedAlgorithm("AKP requires a signing key")
        self.pub = ""

        if pub is not _ABSENT or priv is not _ABSENT:
            if key is not None or priv_key is not None or pub_key is not None:
                raise ValueError("Supply either AKP JWK members or native keys")
            if pub is _ABSENT:
                raise MissingValue("AKP requires pub")
            self.pub = pub
            if priv is not _ABSENT:
                if priv == "":
                    raise DeSerializationNotPossible("AKP priv must encode a 32-byte seed")
                self.priv = priv
            self.deserialize()
        elif key is not None:
            if priv_key is not None or pub_key is not None:
                raise ValueError("Supply the native key once")
            self.load_key(key)
        elif priv_key is not None:
            alg = _native_algorithm(priv_key, alg, private=True)
            if pub_key is not None:
                _native_algorithm(pub_key, alg, private=False)
                if pub_key.public_bytes_raw() != priv_key.public_key().public_bytes_raw():
                    raise WrongKeyType("AKP public and private keys do not match")
            self.load_key(priv_key)
        elif pub_key is not None:
            _native_algorithm(pub_key, alg, private=False)
            self.load_key(pub_key)
        elif kty is not _ABSENT:
            raise MissingValue("AKP requires pub")
        elif alg:
            get_mldsa_key_types(alg)

    @cached_property
    def priv(self):
        """Encode the seed only when the private representation is requested."""
        if self.priv_key is None:
            return ""
        return b64e(self.priv_key.private_bytes_raw()).decode("ascii")

    def deserialize(self):
        """Validate the stored JWK members and replace the native key."""
        if not self.alg:
            raise MissingValue("AKP requires alg")
        private_type, public_type = get_mldsa_key_types(self.alg)
        pub = _decode_member(self.pub, "pub")
        if self.priv != "":
            seed = _decode_member(self.priv, "priv")
            if len(seed) != 32:
                raise DeSerializationNotPossible("AKP priv must encode a 32-byte seed")
            try:
                key = private_type.from_seed_bytes(seed)
            except UnsupportedBackend as exc:
                raise UnsupportedAlgorithm(str(exc)) from exc
            if key.public_key().public_bytes_raw() != pub:
                raise DeSerializationNotPossible("AKP pub does not match the private seed")
        else:
            try:
                key = public_type.from_public_bytes(pub)
            except UnsupportedBackend as exc:
                raise UnsupportedAlgorithm(str(exc)) from exc
            except ValueError as exc:
                raise DeSerializationNotPossible(f"Invalid public key for {self.alg}") from exc
        return self.load_key(key)

    @classmethod
    def from_jwk(cls, jwk):
        """Import the public or private form selected by the JWK loader."""
        for name in cls.required:
            if name not in jwk:
                raise MissingValue(f"AKP requires {name}")
        return cls(**{name: jwk[name] for name in cls.members if name in jwk})

    def load_key(self, key):
        """Bind a native ML-DSA key, deriving the algorithm when unspecified."""
        alg = _native_algorithm(key, self.alg)
        private_type, _ = get_mldsa_key_types(alg)
        private = key if isinstance(key, private_type) else None
        public = key if private is None else private.public_key()
        encoded = b64e(public.public_bytes_raw()).decode("ascii")
        self.alg, self.pub_key, self.priv_key, self.pub = alg, public, private, encoded
        self.__dict__.pop("priv", None)
        return self

    def load(self, filename, passphrase=None):
        """Load a private PKCS#8 PEM file. A passphrase is supplied as bytes."""
        return self.load_key(import_private_akp_key_from_file(filename, passphrase, alg=self.alg))

    def serialize(self, private=False):
        if self.pub_key is None:
            raise SerializationNotPossible("AKP has no public key")
        jwk = self.common()
        jwk["pub"] = b64e(self.pub_key.public_bytes_raw()).decode("ascii")
        for name in ("x5c", "x5t", "x5u"):
            value = getattr(self, name)
            if value:
                jwk[name] = value
        if private and self.priv_key is not None:
            jwk["priv"] = b64e(self.priv_key.private_bytes_raw()).decode("ascii")
        return jwk

    def appropriate_for(self, usage, **kwargs):
        if usage in ("encrypt", "decrypt"):
            return None
        if usage in ("sign", "verify") and self.key_ops and usage not in self.key_ops:
            return None
        return super().appropriate_for(usage, **kwargs)

    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        if self.pub_key is None or other.pub_key is None:
            return self is other
        return (
            self.alg == other.alg
            and self.kid == other.kid
            and self.use == other.use
            and set(self.key_ops) == set(other.key_ops)
            and self.has_private_key() == other.has_private_key()
            and self.pub_key.public_bytes_raw() == other.pub_key.public_bytes_raw()
        )

    __hash__ = AsymmetricKey.__hash__


def new_akp_key(alg="", kid="", **metadata):
    """Generate an ML-DSA key pair, using its thumbprint as the default kid."""
    if not alg:
        raise MissingValue("AKP generation requires alg")
    if metadata.pop("kty", "AKP") != "AKP":
        raise WrongKeyType("Expected kty=AKP")
    if (
        "pub" in metadata
        or "priv" in metadata
        or metadata.get("pub_key") is not None
        or metadata.get("priv_key") is not None
    ):
        raise ValueError("Supply only key metadata when generating an AKP")

    key = AKPKey(key=None, alg=alg, kid=kid, **metadata)
    private_type, _ = get_mldsa_key_types(alg)
    key.load_key(private_type.generate())
    if not kid:
        key.add_kid()
    return key


def import_private_akp_key_from_file(filename, passphrase=None, *, alg=""):
    """Read a native ML-DSA private key from a PEM file."""
    get_mldsa_module(alg)
    key = import_private_key_from_pem_file(filename, passphrase)
    _native_algorithm(key, alg, private=True)
    return key


def import_public_akp_key_from_file(filename, *, alg=""):
    """Read a native ML-DSA public key from a SubjectPublicKeyInfo PEM file."""
    get_mldsa_module(alg)
    key = import_public_key_from_pem_file(filename)
    _native_algorithm(key, alg, private=False)
    return key


def import_akp_key(pem_data, *, alg=""):
    """Extract the native ML-DSA public key from PEM certificate text."""
    get_mldsa_module(alg)
    if isinstance(pem_data, bytes):
        pem_data = pem_data.decode("ascii")
    key = import_public_key_from_pem_data(pem_data)
    _native_algorithm(key, alg, private=False)
    return key


def import_akp_key_from_cert_file(filename, *, alg=""):
    """Extract the native ML-DSA public key from a PEM certificate file."""
    get_mldsa_module(alg)
    key = import_public_key_from_cert_file(filename)
    _native_algorithm(key, alg, private=False)
    return key
