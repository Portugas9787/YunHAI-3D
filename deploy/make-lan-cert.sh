#!/usr/bin/env bash
set -euo pipefail
umask 077
address=${1:?Usage: bash deploy/make-lan-cert.sh LAN_IP [output_directory]}
dir=${2:-${XDG_CONFIG_HOME:-$HOME/.config}/yunhai-3d/tls}
python3 -c 'import ipaddress,sys; a=ipaddress.IPv4Address(sys.argv[1]); assert a.is_private and not a.is_unspecified and not a.is_loopback and not a.is_link_local, "Use the LAN IPv4 address of your server"' "$address"
mkdir -p -- "$dir"
for file in ca.key ca.pem server.key server.pem yunhai-ca.cer; do [[ ! -e "$dir/$file" ]] || { echo "Already exists: $dir/$file" >&2; exit 1; }; done
stage=$(mktemp -d "$dir/.cert.XXXXXXXX")
trap 'rm -f -- "$stage"/{ca.key,ca.pem,ca.srl,server.key,server.csr,server.pem,extensions,yunhai-ca.cer}; rmdir -- "$stage"' EXIT
openssl req -x509 -newkey rsa:3072 -nodes -days 730 -sha256 -subj '/CN=YunHAI local guide CA' \
    -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' -addext 'keyUsage=critical,keyCertSign,cRLSign' \
    -keyout "$stage/ca.key" -out "$stage/ca.pem"
openssl req -new -newkey rsa:2048 -nodes -keyout "$stage/server.key" -out "$stage/server.csr" -subj "/CN=$address"
printf 'basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectAltName=IP:%s\n' "$address" > "$stage/extensions"
openssl x509 -req -in "$stage/server.csr" -CA "$stage/ca.pem" -CAkey "$stage/ca.key" -CAcreateserial \
    -days 365 -sha256 -extfile "$stage/extensions" -out "$stage/server.pem"
openssl verify -CAfile "$stage/ca.pem" -verify_ip "$address" "$stage/server.pem"
openssl x509 -in "$stage/ca.pem" -outform DER -out "$stage/yunhai-ca.cer"
for file in ca.key ca.pem server.key server.pem yunhai-ca.cer; do mv "$stage/$file" "$dir/$file"; done
echo "Phone trust certificate: $dir/yunhai-ca.cer"
