# Live findings demo

The completed offline viewer can run online using the same saved H100 measurements. It serves the four experiment tabs, all frozen cases, photographs, masks and aggregate downloads; it performs no live inference.

Serve the private bundle on its existing authorized machine. Keep photographs and case records outside Git. The stdlib server binds to localhost and requires HTTP Basic authentication for the page and every asset. It refuses directory listings, secret files and symlinks escaping the asset directory. Browser caching and indexing are disabled. Expose it through an HTTPS tunnel; do not expose the localhost origin through plaintext public HTTP.

Store a JSON file with `username` and a strong random `password` outside the web root, with file permissions 0600. Do not put passwords in commands, Git, URLs or shared logs.

```bash
python -m vlm_jspace.serve_demo /private/completed-demo \
  --auth-file /private/login.json --port 8130

cloudflared --no-autoupdate tunnel --url http://127.0.0.1:8130 --protocol http2
```

Run the server and tunnel under a persistent session on the hosting machine. The generated HTTPS URL survives closing the local laptop, provided the remote machine and tunnel keep running. A Quick Tunnel URL changes when a new tunnel is created and is intended for temporary demonstrations; a stable production address requires a named tunnel/domain. [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

Before publishing the link, verify that anonymous and incorrect-password GET/HEAD requests receive 401 for both HTML and assets; authenticated requests must load all four tabs, real photographs and aggregate downloads. Verify the copied bundle against its existing file SHA256 catalog. Keep the research files immutable, preserve the original warm GPU service, and retain at least 2 GiB of durable-disk reserve.
