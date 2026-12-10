# Direct IP / hostname connection

Select Cloud (IP / hostname), enter your server address, port (default 7091),
and the player token. By default the client uses the platform TLS trust store.
For a self-signed certificate, optionally enter its administrator-provided
SHA-256 public key (SPKI) fingerprint in the connection settings. This avoids
installing a certificate system-wide, while retaining hostname/IP and validity
checks. Obtain the fingerprint via a trusted administrative channel; never
accept an unverified fingerprint from a failed connection.

To derive the hexadecimal fingerprint from the server's public certificate:

```sh
openssl x509 -in fullchain.pem -pubkey -noout | openssl pkey -pubin -outform DER | openssl dgst -sha256
```

Use the 64 hexadecimal digits after the equals sign. For direct IP addresses,
the certificate needs the IP in its subject alternative name. Renewing with
the same public key retains the pin; rotating keys requires updating the pin.
Never distribute private keys or access tokens in a Mod package.

云端连接默认使用系统 TLS 证书验证。自签名证书可选填由管理员通过可信
渠道提供的公钥 SHA-256 指纹，无需安装系统证书；仍校验证书有效期与地址。
