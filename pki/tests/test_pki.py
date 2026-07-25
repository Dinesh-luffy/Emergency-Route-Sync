import pytest
from pki.ca import MockCA
from pki.vehicle_cert import VehicleCredentials, verify_certificate
from pki.message_signer import MessageSigner, verify_signed_message

def test_ca_creation():
    """Verify that a Certificate Authority can be instantiated with its own cert."""
    ca = MockCA()
    assert ca.cert is not None
    assert ca.private_key is not None
    assert ca.public_key is not None
    assert ca.ca_name == "Emergency Route Sync Root CA"

def test_vehicle_cert_issuance():
    """Verify that a vehicle can generate keys and get a certificate signed by the CA."""
    ca = MockCA()
    vehicle = VehicleCredentials("KA-01-ME-1234")
    
    # Prior to request, cert is None
    assert vehicle.certificate is None
    
    # Request and verify
    cert = vehicle.request_certificate(ca)
    assert cert is not None
    assert vehicle.certificate is not None
    
    # Verify signature against CA certificate
    is_valid = verify_certificate(vehicle.certificate, ca.cert)
    assert is_valid is True

def test_message_signing_and_verification():
    """Verify that a signed message is verified successfully."""
    ca = MockCA()
    vehicle = VehicleCredentials("KA-01-ME-1234")
    vehicle.request_certificate(ca)
    
    signer = MessageSigner(vehicle)
    
    payload = {
        "timestamp": 1720000000.0,
        "lat": 12.9716,
        "lon": 77.5946,
        "speed": 15.5
    }
    
    signed_msg = signer.sign_message(payload)
    
    # Verify signature
    is_valid, reason = verify_signed_message(signed_msg, ca.cert, ca)
    assert is_valid is True
    assert reason == "Success"

def test_tampered_payload_fails():
    """Verify that modifying the payload of a signed message causes verification to fail."""
    ca = MockCA()
    vehicle = VehicleCredentials("KA-01-ME-1234")
    vehicle.request_certificate(ca)
    
    signer = MessageSigner(vehicle)
    payload = {"speed": 10.0}
    signed_msg = signer.sign_message(payload)
    
    # Tamper with the speed
    signed_msg['payload']['speed'] = 50.0
    
    is_valid, reason = verify_signed_message(signed_msg, ca.cert, ca)
    assert is_valid is False
    assert "cryptographic signature" in reason or "Verification failed" in reason

def test_revoked_certificate_fails():
    """Verify that a message signed by a revoked certificate fails validation."""
    ca = MockCA()
    vehicle = VehicleCredentials("KA-01-ME-1234")
    vehicle.request_certificate(ca)
    
    signer = MessageSigner(vehicle)
    payload = {"speed": 12.0}
    signed_msg = signer.sign_message(payload)
    
    # Revoke certificate
    serial = vehicle.certificate.serial_number
    ca.revoke_certificate(serial)
    
    is_valid, reason = verify_signed_message(signed_msg, ca.cert, ca)
    assert is_valid is False
    assert "revoked" in reason

def test_unrecognized_ca_fails():
    """Verify that verification fails if the certificate was signed by a different CA."""
    ca_real = MockCA("Real CA")
    ca_imposter = MockCA("Imposter CA")
    
    vehicle = VehicleCredentials("KA-01-ME-1234")
    # Vehicle gets signed by Imposter CA
    vehicle.request_certificate(ca_imposter)
    
    signer = MessageSigner(vehicle)
    payload = {"speed": 22.0}
    signed_msg = signer.sign_message(payload)
    
    # Verify message against Real CA (should fail verification of the cert)
    is_valid, reason = verify_signed_message(signed_msg, ca_real.cert, ca_real)
    assert is_valid is False
    assert "failed" in reason or "signature" in reason
