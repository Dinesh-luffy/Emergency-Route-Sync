import os
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives import serialization
from cryptography.exceptions import InvalidSignature

class VehicleCredentials:
    def __init__(self, vehicle_id, role="vehicle"):
        """
        Manages the cryptographic identity of a vehicle or RSU.
        - vehicle_id: Unique string identifier for the entity (e.g., license plate or UUID)
        - role: "vehicle", "rsu", or "emergency_vehicle"
        """
        self.vehicle_id = vehicle_id
        self.role = role
        
        # Generate on-device ECDSA private key
        self.private_key = ec.generate_private_key(ec.SECP256R1())
        self.public_key = self.private_key.public_key()
        
        self.certificate = None

    def request_certificate(self, ca_instance):
        """Requests a signed certificate from the mock Root CA."""
        self.certificate = ca_instance.sign_certificate(
            client_public_key=self.public_key,
            common_name=self.vehicle_id,
            role=self.role
        )
        return self.certificate

    def get_certificate_pem(self):
        """Returns the X.509 certificate in PEM format."""
        if self.certificate is None:
            raise ValueError("No certificate assigned. Request certificate first.")
        return self.certificate.public_bytes(serialization.Encoding.PEM)

    def get_private_key_pem(self):
        """Returns the private key in PEM format (unencrypted)."""
        return self.private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption()
        )

    def get_public_key_pem(self):
        """Returns the public key in PEM format."""
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        )

def verify_certificate(certificate, ca_cert):
    """
    Verifies that a vehicle's certificate is signed by the Root CA
    and is currently valid.
    
    - certificate: x509.Certificate object to verify
    - ca_cert: x509.Certificate object of the Root CA
    
    Returns: bool (True if valid, False/raises exception otherwise)
    """
    try:
        # Check signature using CA's public key
        ca_public_key = ca_cert.public_key()
        ca_public_key.verify(
            certificate.signature,
            certificate.tbs_certificate_bytes,
            ec.ECDSA(certificate.signature_hash_algorithm)
        )
        
        # Check validity periods (current time is between not_valid_before and not_valid_after)
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc)
        if certificate.not_valid_before_utc > now:
            print("[VERIFY] Certificate is not valid yet.")
            return False
        if certificate.not_valid_after_utc < now:
            print("[VERIFY] Certificate has expired.")
            return False
            
        return True
    except InvalidSignature:
        print("[VERIFY] Invalid certificate signature.")
        return False
    except Exception as e:
        print(f"[VERIFY] Certificate verification error: {e}")
        return False
