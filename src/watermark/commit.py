import hashlib
import base64
import os
from ..utils.io import save_json

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def commit_trigger_set(trigger_x, trigger_y, out_path: str):
    """
    Commitment per sample: c_i = SHA256( bytes(x_i) || y_i || r_i )
    Store: commitments + nonces (keep nonces private if you want).
    """
    commitments = []
    nonces = []

    for i in range(len(trigger_x)):
        # serialize tensor
        xi = trigger_x[i].cpu().numpy().tobytes()
        yi = int(trigger_y[i].item())
        r = os.urandom(16)
        payload = xi + yi.to_bytes(4, "little") + r
        c = _sha256_bytes(payload)
        commitments.append(c)
        nonces.append(base64.b64encode(r).decode("utf-8"))

    save_json({"commitments": commitments, "nonces_b64": nonces}, out_path)
    return commitments
