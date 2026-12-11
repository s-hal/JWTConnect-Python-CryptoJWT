from cryptography.exceptions import InvalidSignature

from ..exception import BadSignature, UnsupportedAlgorithm
from . import Signer

# Resolve these PyCA classes only when an ML-DSA operation is requested.
MLDSA_KEY_TYPES = {
    "ML-DSA-44": ("MLDSA44PrivateKey", "MLDSA44PublicKey"),
    "ML-DSA-65": ("MLDSA65PrivateKey", "MLDSA65PublicKey"),
    "ML-DSA-87": ("MLDSA87PrivateKey", "MLDSA87PublicKey"),
}


def get_mldsa_module(alg=""):
    """Require PyCA's optional ML-DSA module before an explicit ML-DSA operation."""
    try:
        from cryptography.hazmat.primitives.asymmetric import mldsa
    except ImportError as exc:
        raise UnsupportedAlgorithm(f"{alg or 'ML-DSA'} requires PyCA ML-DSA support") from exc
    return mldsa


def get_mldsa_key_types(alg):
    """Resolve the native private and public key classes for an AKP algorithm."""
    if not isinstance(alg, str) or alg not in MLDSA_KEY_TYPES:
        raise UnsupportedAlgorithm(f"Unsupported ML-DSA algorithm: {alg!r}")

    private_name, public_name = MLDSA_KEY_TYPES[alg]
    mldsa = get_mldsa_module(alg)
    try:
        return getattr(mldsa, private_name), getattr(mldsa, public_name)
    except AttributeError as exc:
        raise UnsupportedAlgorithm(f"{alg} requires PyCA ML-DSA support") from exc


class MLDSASigner(Signer):
    """Pure ML-DSA with the empty context required by RFC 9964 section 5."""

    def __init__(self, algorithm):
        self.algorithm = algorithm
        self.private_type, self.public_type = MLDSA_KEY_TYPES[algorithm]

    def _check_key(self, key, type_name):
        mldsa = get_mldsa_module(self.algorithm)
        if not isinstance(key, getattr(mldsa, type_name)):
            raise TypeError(f"{self.algorithm} requires {type_name}")

    def sign(self, msg, key):
        self._check_key(key, self.private_type)
        return key.sign(msg, b"")

    def verify(self, msg, sig, key):
        self._check_key(key, self.public_type)
        try:
            key.verify(sig, msg, b"")
        except InvalidSignature as exc:
            raise BadSignature(exc) from exc
        return True
