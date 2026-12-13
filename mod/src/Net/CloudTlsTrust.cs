using System;
using System.Net.Security;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;

namespace SpireAdvisor.Net;

/// <summary>Optional administrator-provided public-key pin; otherwise use platform TLS trust.</summary>
internal static class CloudTlsTrust
{
    internal static bool IsValidPin(string pin) =>
        string.IsNullOrEmpty(pin) || (pin.Length == 64 && Array.TrueForAll(pin.ToCharArray(), Uri.IsHexDigit));

    internal static bool Validate(string pin, X509Certificate? certificate, SslPolicyErrors errors)
    {
        if (string.IsNullOrEmpty(pin))
            return errors == SslPolicyErrors.None;
        if (!IsValidPin(pin)) return false;
        // Pinning does not disable endpoint identity or expiry verification.
        if (certificate == null ||
            (errors & ~SslPolicyErrors.RemoteCertificateChainErrors) != SslPolicyErrors.None)
            return false;
        using var leaf = new X509Certificate2(certificate);
        DateTime now = DateTime.UtcNow;
        if (now < leaf.NotBefore.ToUniversalTime() || now > leaf.NotAfter.ToUniversalTime())
            return false;
        try
        {
            return CryptographicOperations.FixedTimeEquals(
                SHA256.HashData(leaf.PublicKey.ExportSubjectPublicKeyInfo()), Convert.FromHexString(pin));
        }
        catch (CryptographicException) { return false; }
    }
}
