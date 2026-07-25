import json
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import serialization
from cryptography.exceptions import InvalidSignature
from pki.vehicle_cert import verify_certificate

class MessageSigner:
    def __init__(self, credentials):
        """
        MessageSigner handles signing of outbound messages and verification of inbound messages.
        - credentials: An instance of VehicleCredentials containing the vehicle's keys and certificate.
        """
        self.credentials = credentials

    def sign_message(self, payload):
        """
        Serializes and signs a message dictionary.
        Returns a dictionary containing the payload, signature (hex), and certificate (PEM).
        """
        # Serialize payload to canonical JSON (sorted keys) to ensure consistent hashing
        serialized_payload = json.dumps(payload, sort_keys=True).encode('utf-8')
        
        # Sign payload
        signature = self.credentials.private_key.sign(
            serialized_payload,
            ec.ECDSA(hashes.SHA256())
        )
        
        return {
            'payload': payload,
            'signature': signature.hex(),
            'certificate': self.credentials.get_certificate_pem().decode('utf-8')
        }

def verify_signed_message(signed_msg, ca_cert, ca_instance=None):
    """
    Verifies a signed message.
    1. Validates the signature matches the payload.
    2. Validates that the certificate is signed by the CA and is current.
    3. Validates that the certificate has not been revoked.
    
    - signed_msg: Dict containing 'payload', 'signature' (hex), and 'certificate' (PEM string)
    - ca_cert: CA x509.Certificate object
    - ca_instance: MockCA instance (optional, for checking revocation lists)
    
    Returns: Tuple (bool, str) representing (is_valid, reason)
    """
    try:
        # 1. Parse fields
        payload = signed_msg.get('payload')
        sig_hex = signed_msg.get('signature')
        cert_pem = signed_msg.get('certificate')
        
        if not payload or not sig_hex or not cert_pem:
            return False, "Missing message components (payload, signature, or certificate)"
            
        sig_bytes = bytes.fromhex(sig_hex)
        
        # 2. Load the sender certificate
        sender_cert = x509.load_pem_x509_certificate(cert_pem.encode('utf-8'))
        
        # 3. Check certificate revocation first
        if ca_instance is not None:
            if ca_instance.is_revoked(sender_cert.serial_number):
                return False, "Certificate is revoked"
                
        # 4. Verify certificate validity against CA
        if not verify_certificate(sender_cert, ca_cert):
            return False, "Certificate signature check or validity check failed"
            
        # 5. Verify the payload signature
        serialized_payload = json.dumps(payload, sort_keys=True).encode('utf-8')
        sender_public_key = sender_cert.public_key()
        
        sender_public_key.verify(
            sig_bytes,
            serialized_payload,
            ec.ECDSA(hashes.SHA256())
        )
        
        return True, "Success"
        
    except InvalidSignature:
        return False, "Invalid cryptographic signature on payload"
    except Exception as e:
        return False, f"Verification failed with exception: {str(e)}"
