import datetime
import uuid
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import serialization

class MockCA:
    def __init__(self, ca_name="Emergency Route Sync Root CA"):
        """
        Initializes a mock Root Certificate Authority using ECDSA (secp256r1/P-256)
        which is standard for high-performance V2X / IEEE 1609.2 communications.
        """
        self.ca_name = ca_name
        # Generate the CA private key
        self.private_key = ec.generate_private_key(ec.SECP256R1())
        self.public_key = self.private_key.public_key()
        
        # Build self-signed CA certificate
        self.cert = self._create_ca_cert()
        
        # Keep track of revoked certificates by serial number
        self.revoked_serials = set()

    def _create_ca_cert(self):
        """Generates a self-signed Root CA certificate."""
        subject = issuer = x509.Name([
            x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Tata InnoVent"),
            x509.NameAttribute(NameOID.COMMON_NAME, self.ca_name),
        ])
        
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(self.public_key)
            .serial_number(x509.random_serial_number())
            .not_valid_before(datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=1))
            .not_valid_after(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365))
            .add_extension(
                x509.BasicConstraints(ca=True, path_length=None), critical=True
            )
            .sign(self.private_key, hashes.SHA256())
        )
        return cert

    def sign_certificate(self, client_public_key, common_name, role="vehicle", validity_days=90):
        """
        Signs a client's public key (Vehicle or RSU) and issues an X.509 certificate.
        
        - client_public_key: EC public key
        - common_name: unique vehicle_id or rsu_id
        - role: "vehicle", "rsu", or "emergency_vehicle"
        """
        subject = x509.Name([
            x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Tata InnoVent"),
            x509.NameAttribute(NameOID.COMMON_NAME, common_name),
            x509.NameAttribute(NameOID.ORGANIZATIONAL_UNIT_NAME, role),
        ])
        
        # Build certificate
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(self.cert.subject)
            .public_key(client_public_key)
            .serial_number(x509.random_serial_number())
            .not_valid_before(datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1))
            .not_valid_after(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=validity_days))
            .add_extension(
                x509.BasicConstraints(ca=False, path_length=None), critical=True
            )
            .sign(self.private_key, hashes.SHA256())
        )
        return cert

    def revoke_certificate(self, serial_number):
        """Adds a certificate serial number to the revocation list."""
        self.revoked_serials.add(serial_number)
        print(f"[CA] Certificate with serial {serial_number} has been revoked.")

    def is_revoked(self, serial_number):
        """Checks if a certificate serial number is revoked."""
        return serial_number in self.revoked_serials

    def get_ca_cert_pem(self):
        """Returns CA Certificate in PEM bytes."""
        return self.cert.public_bytes(serialization.Encoding.PEM)

    def get_ca_public_key_pem(self):
        """Returns CA Public Key in PEM bytes."""
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        )
