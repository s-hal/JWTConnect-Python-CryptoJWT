from cryptography.exceptions import InvalidSignature

from ..exception import BadSignature, UnsupportedAlgorithm
from . import Signer

# Resolve these PyCA classes only when an ML-DSA operation is requested.
MLDSA_KEY_TYPES = {
    "ML-DSA-44": ("MLDSA44PrivateKey", "MLDSA44PublicKey"),
    "ML-DSA-65": ("MLDSA65PrivateKey", "MLDSA65PublicKey"),
    "ML-DSA-87": ("MLDSA87PrivateKey", "MLDSA87PublicKey"),
}


class MLDSASigner(Signer):
    """Pure ML-DSA with the empty context required by RFC 9964 section 5."""

    def __init__(self, algorithm):
        self.algorithm = algorithm
        self.private_type, self.public_type = MLDSA_KEY_TYPES[algorithm]

    def _check_key(self, key, type_name):
        try:
            from cryptography.hazmat.primitives.asymmetric import mldsa
        except ImportError as exc:
            raise UnsupportedAlgorithm(f"{self.algorithm} requires PyCA ML-DSA support") from exc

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
